"""Build annotated causal memory timelines and balanced sampling from sequence data."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--primary", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
formation = json.loads((args.source / "protocols/formation.json").read_text())
recipes = json.loads((args.source / "protocols/tasks.json").read_text())
normalization = recipes["surface_memory/history"]["normalization.json"]
primary = json.loads((root / "tasks/perception/reference/state_normalization.json").read_text())
records, histories = [], []
folder = root / "tasks/olfactory_memory/window"
(folder / "gas").mkdir(parents=True, exist_ok=True)
for entry in formation["records"]:
    if "history_window_indices" not in entry:
        continue
    archive = ZipFile(args.source / entry["archive"])
    frame = pd.read_csv(
        io.BytesIO(archive.read(entry["run_id"] + "/annotations/history_" + entry["view_id"] + ".csv")),
        float_precision="round_trip",
    )
    prefix = entry["run_id"] + "/" + entry["hub"]
    table = pd.read_csv(
        io.BytesIO(archive.read(prefix + "/sensors/readings.csv")), float_precision="round_trip"
    )
    clock = pd.read_csv(io.BytesIO(archive.read(prefix + "/sensors/clock.csv")), float_precision="round_trip")
    archive.close()
    encoded = np.load(args.primary / "native" / (entry["view_id"] + ".npz"))
    indices = np.asarray(entry["history_window_indices"])
    data = {key: encoded[key][indices] for key in ["rgb", "audio", "voc", "length"]}
    query = encoded["time"][indices]
    encoded.close()
    mask = np.arange(16)[None] < data["length"][:, None]
    mean = (data["voc"].astype("float64") * mask[:, :, None]).sum(1) / data["length"][:, None]
    scale = np.sqrt(
        ((data["voc"].astype("float64") - mean[:, None]) ** 2 * mask[:, :, None]).sum(1)
        / data["length"][:, None]
    )
    features = np.concatenate([data["rgb"].mean(1), data["audio"], mean, scale], 1).astype("float32")
    features = (
        (features[:, normalization["active"]].astype("float64") - np.asarray(normalization["mean"]))
        / np.asarray(normalization["scale"])
    ).astype("float32")
    known = frame.visibility_known.to_numpy(bool)
    context = np.stack(
        [
            np.r_[0, np.diff(frame.time)] / 60,
            (frame.time.to_numpy() - entry["history_entry_seconds"]) / 60,
            frame.visible_side.eq("A"),
            frame.visible_side.eq("B"),
            frame.visible_side.eq("global"),
            known,
        ],
        1,
    ).astype("float32")
    roles = np.zeros((len(frame), 2, 3), "float32")
    roles[:, 0, 0], roles[:, 1, 1] = 1, 1
    roles[:, 0, 2] = known & ~frame.visible_side.eq("B").to_numpy()
    roles[:, 1, 2] = known & frame.visible_side.eq("B").to_numpy()
    stages = np.zeros((len(frame), 2, 3), "float32")
    for side, name in enumerate(["A", "B"]):
        valid = np.isfinite(frame["stage_time_" + name].to_numpy())
        stages[valid, side, 0] = frame.loc[valid, "stage_" + name].to_numpy() / 6
        stages[valid, side, 1] = (
            frame.loc[valid, "time"].to_numpy() - frame.loc[valid, "stage_time_" + name].to_numpy()
        ) / 60
        stages[valid, side, 2] = 1
    target = frame[["visible_target", "hidden_target"]].to_numpy("float32")
    valid = np.isfinite(target)
    identity = {key: entry[key] for key in ["run_id", "view_id", "food", "split"]}
    record = dict(
        features=torch.from_numpy(features),
        context=torch.from_numpy(context),
        roles=torch.from_numpy(roles),
        stages=torch.from_numpy(stages),
        visible=torch.tensor(frame.visible_side.eq("B").to_numpy(), dtype=torch.long),
        target=torch.from_numpy(np.nan_to_num(target)),
        valid=torch.from_numpy(valid),
        confidence=torch.tensor(frame[["visible_confidence", "hidden_confidence"]].to_numpy("float32")),
        frame=frame,
        record=identity,
        weight=torch.zeros(len(frame), 2),
    )
    records.append(record)
    history = {key: record[key] for key in ["frame", "record", "roles", "target", "valid", "confidence"]}
    history.update(context=record["context"][:, [0, 2, 3, 4, 5]], visible_index=record["visible"])
    for name in ["visible", "hidden"]:
        stats = primary[name]
        arrays = {
            key: (data[key] - np.asarray(stats[key]["mean"])) / np.asarray(stats[key]["std"])
            for key in ["rgb", "voc"]
        }
        arrays["voc"][~mask] = 0
        arrays["audio"] = (
            data["audio"][:, stats["beats"]["active"]] - np.asarray(stats["beats"]["mean"])
        ) / np.asarray(stats["beats"]["std"])
        arrays = {key: torch.tensor(value, dtype=torch.float32) for key, value in arrays.items()}
        history[name] = dict(arrays, length=torch.from_numpy(data["length"]))
    times = clock.bag_seconds.to_numpy()[entry["valid_sensor_rows"]]
    gas = table[[f"sensor{i}_V" for i in range(1, 12)]].to_numpy()[entry["valid_sensor_rows"]]
    gas = (gas.astype("float32") - np.asarray(entry["voc_baseline"])).astype("float32")
    windows = np.array([3, 10, 20, 60])
    starts, ends = np.searchsorted(times, query[:, None] - windows), np.searchsorted(times, query)
    lengths = ends[:, None] - starts
    edges, last = starts.clip(max=len(times) - 1), (ends - 1).clip(min=0)
    gaps = np.r_[0, np.cumsum(np.diff(times) > 0.5)]
    complete = ((lengths >= windows * 3) & (lengths <= windows * 5 + 1)).all(1)
    complete &= (times[edges] - (query[:, None] - windows) <= 0.5).all(1)
    complete &= (query - times[last] <= 0.5) & (gaps[last] == gaps[edges[:, -1]])
    complete &= query - 60 >= entry["history_entry_seconds"]
    starts = np.maximum(starts, np.searchsorted(times, entry["history_entry_seconds"]))
    history["full_history"] = torch.from_numpy(complete)
    history["valid"] = record["valid"].clone()
    if entry["split"] != "train":
        history["valid"] &= history["full_history"][:, None]
    np.savez_compressed(
        folder / "gas" / (entry["view_id"] + ".npz"),
        gas=gas,
        times=times,
        starts=starts,
        ends=ends,
        query=query,
        complete=complete,
    )
    histories.append(history)
    print("Built annotated memory " + entry["view_id"], flush=True)

order = recipes["surface_memory/history"]["view_order"]
records.sort(key=lambda record: order.index(record["record"]["view_id"]))
histories.sort(key=lambda record: order.index(record["record"]["view_id"]))
for collection in [records, histories]:
    for column in [0, 1]:
        for split in ["train", "validation", "test"]:
            selected = [
                r for r in collection if r["record"]["split"] == split and r["valid"][:, column].any()
            ]
            counts = pd.DataFrame([r["record"] for r in selected])
            for record in selected:
                identity = record["record"]
                denominator = (
                    counts.food.nunique()
                    * counts[counts.food.eq(identity["food"])].run_id.nunique()
                    * counts.run_id.eq(identity["run_id"]).sum()
                    * int(record["valid"][:, column].sum())
                )
                if "weight" not in record:
                    record["weight"] = torch.zeros_like(record["target"])
                record["weight"][:, column] = record["valid"][:, column] / denominator
folder = root / "tasks/surface_memory/history"
torch.save(records, folder / "dataset.pt")
value = dict(
    recipes["surface_memory/history"]["recipe"],
    data_sha256=hashlib.sha256((folder / "dataset.pt").read_bytes()).hexdigest(),
)
(folder / "protocol.json").write_text(json.dumps(value, indent=2) + "\n")
(folder / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
folder = root / "tasks/olfactory_memory/window"
torch.save(histories, folder / "dataset.pt")
value = dict(recipes["temporal/olfactory_history"]["recipe"], normalization=primary)
(folder / "protocol.json").write_text(json.dumps(value, indent=2) + "\n")
for column, target in enumerate(["visible", "hidden"]):
    train = [r for r in histories if r["record"]["split"] == "train" and r["valid"][:, column].any()]
    frames = [r["frame"].loc[r["valid"][:, column].numpy(), ["food", "run_id", "view_id"]] for r in train]
    frame = pd.concat(frames, ignore_index=True)
    weights = torch.tensor(
        (
            1
            / frame.view_id.map(frame.groupby("view_id").size())
            / frame.run_id.map(frame.groupby("run_id").view_id.nunique())
            / frame.food.map(frame.groupby("food").run_id.nunique())
        ).to_numpy(),
        dtype=torch.float32,
    )
    weights /= weights.sum()
    endpoints = torch.cat(
        [
            torch.stack(
                [
                    torch.full_like(r["valid"][:, column].nonzero()[:, 0], i),
                    r["valid"][:, column].nonzero()[:, 0],
                ],
                1,
            )
            for i, r in enumerate(train)
        ]
    )
    for seed in [0, 1, 2]:
        draws = torch.multinomial(
            weights, 200 * 16384, replacement=True, generator=torch.Generator().manual_seed(seed)
        ).reshape(200, 16384)
        torch.save(
            dict(endpoints=endpoints, weights=weights, draws=draws), folder / f"sampling_{target}_s{seed}.pt"
        )
        print(f"Generated new sampling {target}/{seed}", flush=True)

value["dataset_sha256"] = hashlib.sha256((folder / "dataset.pt").read_bytes()).hexdigest()
value["sampling_hashes"] = {
    path.stem.removeprefix("sampling_"): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in folder.glob("sampling_*.pt")
}
(folder / "protocol.json").write_text(json.dumps(value, indent=2) + "\n")
