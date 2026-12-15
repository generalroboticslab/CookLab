"""Recompute benchmark scores and training budgets from selected runs."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

run = Path(sys.argv[1]).resolve()
plan = json.loads((run / "plan.json").read_text())
root = Path(plan["checkout"])
scores, budgets = [], []
for family, group in plan["groups"].items():
    folder = Path(group["folder"])
    if family in ["spatial", "diffusion", "paired", "post_temperature"]:
        continue
    lock = json.loads(
        (
            folder
            / (family + "_lock.json" if family in ["ae", "olfactory"] else "selection_lock.json")
        ).read_text()
    )
    for job in lock["jobs"]:
        trial = folder / "trials" / job["name"]
        assert (
            hashlib.sha256((trial / "model.pt").read_bytes()).hexdigest()
            == job["checkpoint_sha256"]
        )
        frame = pd.read_csv(trial / "test_predictions.csv")
        recorded = json.loads((trial / "test.json").read_text())
        if job.get("target") == "food":
            confusion = np.zeros((9, 9))
            np.add.at(
                confusion,
                (frame.target.to_numpy(int), frame.prediction.to_numpy(int)),
                frame.weight,
            )
            metrics = dict(
                accuracy=float(np.trace(confusion) / confusion.sum()),
                macro_f1=float(
                    (2 * confusion.diagonal() / (confusion.sum(0) + confusion.sum(1))).mean()
                ),
            )
        else:
            if family in ["ae", "olfactory"]:
                errors = (
                    frame[[f"prediction_{channel}" for channel in range(1, 12)]].to_numpy()
                    - frame[[f"target_{channel}" for channel in range(1, 12)]].to_numpy()
                )
                frame["ae"], frame["se"] = abs(errors).mean(1), (errors**2).mean(1)
            else:
                frame["ae"], frame["se"] = (
                    abs(frame.prediction - frame.target),
                    (frame.prediction - frame.target) ** 2,
                )
            balanced = (
                frame.groupby(["food", "run_id", "view_id"])[["ae", "se"]]
                .mean()
                .groupby(["food", "run_id"])
                .mean()
                .groupby("food")
                .mean()
                .mean()
            )
            metrics = dict(mae=float(balanced.ae), rmse=float(np.sqrt(balanced.se)))
        for metric, value in metrics.items():
            assert abs(value - recorded[metric]) < 1e-6, (family, job["name"], metric)
            scores.append(
                dict(
                    family=family,
                    setting=job.get("mode", job.get("architecture")),
                    method=job.get("method", "predictor"),
                    target=job.get("target", "olfactory"),
                    window=job.get("window", 3),
                    seed=job["seed"],
                    metric=metric,
                    value=value,
                    recordings=int(frame.run_id.nunique()),
                    samples=len(frame),
                )
            )
        if "voltage_mae" in recorded:
            scores.append(
                dict(
                    family=family,
                    setting=job["mode"],
                    method=job["method"],
                    target="olfactory",
                    window=3,
                    seed=job["seed"],
                    metric="voltage_mae",
                    value=recorded["voltage_mae"],
                    recordings=int(frame.run_id.nunique()),
                    samples=len(frame),
                )
            )
        (trial / "test_verified.json").write_text(
            json.dumps(
                dict(
                    status="passed",
                    metrics_recomputed=True,
                    prediction_sha256=hashlib.sha256(
                        (trial / "test_predictions.csv").read_bytes()
                    ).hexdigest(),
                )
            )
        )
        print(f"Independently verified {family}/{job['name']}", flush=True)
    (folder / "verification.json").write_text(
        json.dumps(
            dict(
                status="passed",
                metrics_recomputed=True,
                selected_models=len(lock["jobs"]),
                validation_only_selection=True,
            )
        )
    )
    for path in group["specs"]:
        job = json.loads(Path(path).read_text())
        complete = json.loads((folder / "trials" / job["name"] / "complete.json").read_text())
        budgets.append(
            dict(
                family=family,
                name=job["name"],
                seed=job["seed"],
                maximum_epochs=200,
                last_epoch=complete["last_epoch"],
                best_epoch=complete.get("epoch", complete.get("best_epoch")),
            )
        )

primary = root / "tasks/perception/reference"
channel = root / "tasks/channel_ablation/reference"
reference = dict(
    source=str(primary),
    jobs=[
        job
        for job in json.loads((primary / "selection_lock.json").read_text())["jobs"]
        if job["mode"] == "O"
    ],
    source_verification_sha256=hashlib.sha256(
        (primary / "verification.json").read_bytes()
    ).hexdigest(),
)
(channel / "all_channel_reference.json").write_text(json.dumps(reference, indent=2))
subprocess.run([sys.executable, "-u", str(channel / "analyze.py")], check=True)
internal = root / "tasks/internal_temperature/reference"
jobs = json.loads((internal / "selection_lock.json").read_text())["jobs"]
pd.DataFrame(
    [
        dict(
            job,
            prediction_path=str(internal / "trials" / job["name"] / "test_predictions.csv"),
            validation_path=str(internal / "trials" / job["name"] / "validation_predictions.csv"),
        )
        for job in jobs
    ]
).to_csv(internal / "test_by_seed.csv", index=False)
subprocess.run([sys.executable, "-u", str(internal / "stats.py")], check=True)

records = torch.load(
    root / "tasks/surface_memory/history/dataset.pt", map_location="cpu", weights_only=False
)
for family in ["history", "recent", "residual"]:
    folder = root / "tasks/surface_memory" / family
    (folder / "sequences").mkdir(exist_ok=True)
    counts = []
    for record in records:
        record["frame"].to_csv(
            folder / "sequences" / (record["record"]["view_id"] + ".csv"), index=False
        )
        counts.append(
            dict(
                record["record"],
                visible=int(record["valid"][:, 0].sum()),
                hidden=int(record["valid"][:, 1].sum()),
            )
        )
    pd.DataFrame(counts).to_csv(folder / "cohort_counts.csv", index=False)
    subprocess.run([sys.executable, "-u", str(folder / "summarize.py")], check=True)
    print(f"Memory intervals and recording bootstrap complete: {family}", flush=True)
subprocess.run(
    [sys.executable, "-u", str(root / "tasks/olfactory_memory/window/summarize.py")], check=True
)
for family in ["history", "recent", "residual"]:
    frame = pd.read_csv(root / "tasks/surface_memory" / family / "metrics_by_seed.csv")
    for row in frame.to_dict("records"):
        for metric in ["MAE", "RMSE"]:
            scores.append(
                dict(
                    family="surface_memory_" + family,
                    setting=row["mode"],
                    method=row["scope"],
                    target=row["task"],
                    window=3,
                    seed=row["seed"],
                    metric=metric,
                    value=row[metric],
                    recordings=row["recordings"],
                    samples=row["windows"],
                )
            )
frame = pd.read_csv(root / "tasks/olfactory_memory/window/metrics_by_seed.csv")
for row in frame.to_dict("records"):
    for metric in ["mae", "rmse"]:
        scores.append(
            dict(
                family="olfactory_memory",
                setting=row["mode"],
                method=row["scope"] + ":" + str(row["bin"]),
                target=row["task"],
                window=row["window"],
                seed=row["seed"],
                metric=metric,
                value=row[metric],
            )
        )
frame = pd.read_csv(root / "tasks/post_flip_temperature/reference/metrics.csv")
for row in frame[frame.split.eq("test")].to_dict("records"):
    for metric in ["mae", "rmse"]:
        scores.append(
            dict(
                family="post_flip_temperature",
                setting=row["input"],
                method="persistence" if row["seed"] == -1 else "predictor",
                target="pan_temperature_C",
                window=3,
                seed=row["seed"],
                metric=metric,
                value=row[metric],
                recordings=row["recordings"],
                samples=row["pairs"],
            )
        )
for path in (root / "tasks/sensor_robustness/reference/evaluations").glob("*/complete.json"):
    record = json.loads(path.read_text())
    job = record["job"]
    for condition in record["metrics"]:
        for metric, value in condition.items():
            if metric == "condition":
                continue
            scores.append(
                dict(
                    family="sensor_robustness",
                    setting=job.get("method", job.get("mode")),
                    method=condition["condition"],
                    target=job["target"],
                    window=3,
                    seed=job["seed"],
                    metric=metric,
                    value=value,
                )
            )

pd.DataFrame(budgets).to_csv(run / "budget_review.csv", index=False)
pd.DataFrame(scores).to_csv(run / "paper_metrics_by_seed.csv", index=False)
subprocess.run([sys.executable, "-u", str(root / "tools/aggregate_results.py"), str(run)], check=True)
