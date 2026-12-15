"""Aggregate benchmark scores by seed and compute paired bootstrap intervals."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

run = Path(sys.argv[1]).resolve()
plan = json.loads((run / "plan.json").read_text())
root = Path(plan["checkout"])
scores = pd.read_csv(run / "paper_metrics_by_seed.csv").to_dict("records")

for family in ["spatial", "diffusion"]:
    folder = root / "tasks/unseen_surface" / family
    paths = sorted((folder / "trials").glob("*/metrics.csv"))
    frames = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows = (
        frames[frames.split.eq("test")]
        .groupby(["method", "input", "seed", "food", "run_id", "event_key"])[
            ["MAE", "RMSE", "PSNR", "SSIM", "LPIPS", "diversity"]
        ]
        .mean()
        .groupby(["method", "input", "seed", "food", "run_id"])
        .mean()
        .groupby(["method", "input", "seed", "food"])
        .mean()
        .groupby(["method", "input", "seed"])
        .mean()
        .reset_index()
    )
    rows.to_csv(folder / "metrics_by_seed.csv", index=False)
    for row in rows.to_dict("records"):
        for metric in ["MAE", "RMSE", "PSNR", "SSIM", "LPIPS", "diversity"]:
            scores.append(
                dict(
                    family=family,
                    setting=row["input"],
                    method=row["method"],
                    target="hidden_RGB",
                    window=3,
                    seed=row["seed"],
                    metric=metric,
                    value=row[metric],
                    recordings=23,
                    samples=244,
                )
            )
    downstream = []
    for path in sorted((folder / "trials").glob("*/task_predictions.csv")):
        raw = pd.read_csv(path)
        for sample in [-1, *sorted(raw["sample"].unique())]:
            frame = raw if sample == -1 else raw[raw["sample"].eq(sample)]
            frame = (
                frame[frame.split.eq("test")]
                .groupby(
                    [
                        "pair_id",
                        "food",
                        "run_id",
                        "event_key",
                        "food_id",
                        "visible_progress",
                        "state_eligible",
                        "group",
                        "generator_seed",
                    ],
                    dropna=False,
                )[["state_prediction", *[f"p{i}" for i in range(9)]]]
                .mean()
                .reset_index()
            )
            frame["weight"] = 1 / frame.groupby(["food", "run_id", "event_key"]).pair_id.transform(
                "size"
            )
            frame["weight"] /= frame.groupby(["food", "run_id"]).event_key.transform("nunique")
            frame["weight"] /= (
                frame.groupby("food").run_id.transform("nunique") * frame.food.nunique()
            )
            confusion = np.zeros((9, 9))
            np.add.at(
                confusion,
                (
                    frame.food_id.to_numpy(int),
                    frame[[f"p{i}" for i in range(9)]].to_numpy().argmax(1),
                ),
                frame.weight,
            )
            present = sorted(frame.food_id.unique())
            f1 = np.mean(
                2
                * confusion.diagonal()[present]
                / (confusion.sum(0)[present] + confusion.sum(1)[present])
            )
            state = frame[frame.state_eligible].copy()
            state["ae"] = abs(state.state_prediction - state.visible_progress)
            mae = (
                state.groupby(["food", "run_id", "event_key"])
                .ae.mean()
                .groupby(["food", "run_id"])
                .mean()
                .groupby("food")
                .mean()
                .mean()
            )
            downstream.append(
                dict(
                    method=frame.group.iloc[0],
                    scope="mean_probabilities" if sample == -1 else "individual_sample",
                    seed=int(frame.generator_seed.iloc[0]),
                    food_macro_f1=f1,
                    state_mae=mae,
                    food_pairs=len(frame),
                    state_pairs=len(state),
                    state_recordings=state.run_id.nunique(),
                )
            )
    downstream = pd.DataFrame(downstream).groupby(["method", "seed", "scope"]).mean().reset_index()
    downstream.to_csv(folder / "downstream_by_seed.csv", index=False)
    for row in downstream.to_dict("records"):
        for metric in ["food_macro_f1", "state_mae"]:
            scores.append(
                dict(
                    family=family + "_downstream",
                    setting=row["method"].split(":")[-1],
                    method=row["method"] + ":" + row["scope"],
                    target="food" if metric == "food_macro_f1" else "state",
                    window=3,
                    seed=row["seed"],
                    metric=metric,
                    value=row[metric],
                )
            )

transfer = pd.concat(
    [
        pd.read_csv(root / "tasks/unseen_surface" / family / "downstream_by_seed.csv")
        for family in ["spatial", "diffusion"]
    ],
    ignore_index=True,
)
reference = transfer[transfer.method.eq("real_target:V")].set_index("scope")
transfer["food_macro_f1_minus_real_percentage_points"] = [
    100 * (row.food_macro_f1 - reference.loc[row.scope, "food_macro_f1"])
    for row in transfer.itertuples()
]
transfer["state_mae_minus_real"] = [
    row.state_mae - reference.loc[row.scope, "state_mae"] for row in transfer.itertuples()
]
transfer.to_csv(run / "image_downstream_relative.csv", index=False)

alignment = root / "tasks/olfactory_alignment/reference"
paired, units = [], []
for experiment in ["frozen", "retrained"]:
    for target in ["food", "visible", "hidden"]:
        folder = alignment if experiment == "frozen" else alignment / "retraining" / target
        metrics = pd.read_csv(
            folder / ("shuffle_metrics.csv" if experiment == "frozen" else "test_metrics.csv")
        )
        if experiment == "frozen":
            metrics = metrics[(metrics.target == target) & (metrics["mode"] == "VAO")]
        for (condition, seed), part in metrics.groupby(["condition", "seed"]):
            for metric in ["accuracy", "macro_f1"] if target == "food" else ["mae", "rmse"]:
                scores.append(
                    dict(
                        family="alignment_" + experiment,
                        setting="VAO",
                        method=condition,
                        target=target,
                        window=3,
                        seed=seed,
                        metric=metric,
                        value=float(part[metric].mean()),
                    )
                )
        if target == "food":
            continue
        if experiment == "frozen":
            predictions = [
                (
                    path,
                    path.stem.split("_s", 1)[1].split("_")[0],
                    path.stem.split("_s", 1)[1].split("_", 1)[1].rsplit("_", 1)[0],
                )
                for path in (alignment / "shuffle_predictions").glob(target + "_VAO_*.csv")
            ]
        else:
            lock = json.loads((folder / "selection_lock.json").read_text())["jobs"]
            predictions = [
                (path, job["seed"], job["condition"])
                for job in lock
                for path in (folder / job["name"]).glob("test_*.csv")
            ]
        for path, seed, condition in predictions:
            frame = pd.read_csv(path, usecols=["food", "run_id", "view_id", "prediction", "target"])
            frame["ae"] = abs(frame.prediction - frame.target)
            records = (
                frame.groupby(["food", "run_id", "view_id"])
                .ae.mean()
                .groupby(["food", "run_id"])
                .mean()
                .reset_index()
            )
            units.append(
                records.assign(
                    experiment=experiment, task=target, condition=condition, seed=int(seed)
                )
            )
        print(f"Read all recording errors: {experiment}/{target}", flush=True)
record_errors = pd.concat(units, ignore_index=True)
record_errors.to_csv(run / "alignment_record_errors.csv", index=False)
for (experiment, target), part in record_errors.groupby(["experiment", "task"]):
    errors = part.groupby(["condition", "food", "run_id"]).ae.mean().unstack("condition")
    assert errors.notna().all().all()
    for condition in ["within_run", "cross_run_same_food"]:
        delta = (errors[condition] - errors.aligned).rename("difference").reset_index()
        random = np.random.default_rng(20261130)
        draws = []
        for _, food in delta.groupby("food"):
            values = food.difference.to_numpy()
            draws.append(values[random.integers(0, len(values), size=(5000, len(values)))].mean(1))
        lower, upper = np.quantile(np.stack(draws).mean(0), [0.025, 0.975])
        paired.append(
            dict(
                experiment=experiment,
                target=target,
                condition=condition,
                shuffled_minus_aligned=float(delta.groupby("food").difference.mean().mean()),
                lower95=float(lower),
                upper95=float(upper),
                recordings=len(delta),
                bootstrap_draws=5000,
            )
        )
pd.DataFrame(paired).to_csv(run / "alignment_paired_intervals.csv", index=False)

by_seed = pd.DataFrame(scores)
by_seed.to_csv(run / "paper_metrics_by_seed.csv", index=False)
summary = (
    by_seed.groupby(["family", "setting", "method", "target", "window", "metric"])
    .value.agg(["mean", "std", "count"])
    .reset_index()
)
summary.to_csv(run / "paper_metrics_summary.csv", index=False)
(run / "analysis_complete.json").write_text(
    json.dumps(
        dict(
            status="complete",
            scores_independently_recomputed=True,
            selected_metrics=len(by_seed),
            dataset_manifest_sha256=plan["dataset_manifest_sha256"],
        ),
        indent=2,
    )
)
print("Saved benchmark metrics and bootstrap intervals.", flush=True)
