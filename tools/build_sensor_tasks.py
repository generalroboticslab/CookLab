"""Derive sensor, temporal and temperature task inputs from sequence observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--primary", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
formation = json.loads((args.source / "protocols/formation.json").read_text())
protocol = json.loads((args.source / "protocols/tasks.json").read_text())
folders = {
    "temporal/duration": "temporal_context/observation_duration",
    "temporal/delay": "temporal_context/input_delay",
    "signal_targets/olfactory": "olfactory_reconstruction/reference",
    "signal_targets/internal_temperature": "internal_temperature/reference",
}
for group, folder in folders.items():
    folder = root / "tasks" / folder
    (folder / "data").mkdir(parents=True, exist_ok=True)
    for name, value in protocol[group].items():
        if name.endswith("normalization.json"):
            (folder / name).write_text(json.dumps(value, indent=2) + "\n")
(root / "tasks/perception/environmental_controls/environment").mkdir(parents=True, exist_ok=True)
primary = {
    task: json.loads((root / f"tasks/perception/reference/{task}_protocol.json").read_text())
    for task in ["food", "state"]
}


def build_view(entry):
    """Join measured rows and rebuilt encodings to each task's published sample keys."""
    view = entry["view_id"]
    archive = ZipFile(args.source / entry["archive"])
    prefix = entry["run_id"] + "/" + entry["hub"]
    table = pd.read_csv(
        io.BytesIO(archive.read(prefix + "/sensors/readings.csv")), float_precision="round_trip"
    )
    clock = pd.read_csv(io.BytesIO(archive.read(prefix + "/sensors/clock.csv")), float_precision="round_trip")
    rows = np.asarray(entry["valid_sensor_rows"])
    times = clock.bag_seconds.to_numpy()[rows]
    gas = table[[f"sensor{i}_V" for i in range(1, 12)]].apply(pd.to_numeric, errors="coerce").to_numpy()[rows]
    baseline = np.stack(
        [gas[(times >= second) & (times < second + 1)].mean(0) for second in range(2, 7)]
    ).mean(0)
    encoded = np.load(args.primary / "native" / (view + ".npz"))
    features = dict(encoded)
    encoded.close()
    result = {}
    for group, folder in folders.items():
        selected = [r for r in protocol[group]["records"] if r["view_id"] == view]
        if not selected:
            continue
        record = dict(selected[0])
        frame = pd.read_csv(io.BytesIO(archive.read(record["annotations"])), float_precision="round_trip")
        if frame.empty:
            continue
        indices = np.asarray(record["window_indices"])
        query = frame.time.to_numpy()
        arrays = dict(time=query)
        if group.endswith(("duration", "delay")):
            arrays.update(target=frame[["visible", "hidden"]].to_numpy("float32"))
        if group.endswith("duration"):
            windows = np.array([1, 3, 5, 10, 20])
            starts = np.searchsorted(times, features["time"][indices, None] - windows)
            ends = np.searchsorted(times, features["time"][indices])
            centers = features["frame_time"]
            wanted = features["time"][indices, None] - np.arange(20, 0, -1) + 0.5
            # The source observation grid can have a fixed subsecond origin offset.
            wanted += centers[0] - (features["time"][0] - 2.5)
            slots = abs(centers[None, None] - wanted[:, :, None]).argmin(2)
            assert np.max(abs(centers[slots] - wanted)) < 1e-6
            arrays.update(
                confidence=frame[["visible_confidence", "hidden_confidence"]].to_numpy("float32"),
                rgb=features["frame_rgb"][slots],
                gas=(gas.astype("float32") - np.asarray(entry["voc_baseline"])).astype("float32"),
                gas_time=times,
                starts=starts,
                ends=ends,
                audio_end=np.floor(
                    (features["time"][indices] - entry["audio_origin_seconds"]) * 48000
                ).astype("int64"),
            )
        elif group.endswith("delay"):
            wanted = features["time"][indices, None] - np.array([0, 2, 5, 10, 30, 60])
            slots = abs(features["time"][None, None] - wanted[:, :, None]).argmin(2)
            assert np.max(abs(features["time"][slots] - wanted)) < 1e-6
            arrays.update(
                indices=slots,
                near=np.zeros((len(frame), 2), bool),
                voc=features["voc"][slots],
                length=features["length"][slots],
            )
            path = root / "data/derived" / (view + "_full_features.npz")
            np.savez_compressed(path, rgb=features["rgb"], beats=features["audio"])
            record.update(
                rgb_path=str(path.resolve()),
                features_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_features=str(path.resolve()),
                source_features_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        elif group.endswith("olfactory"):
            starts = np.searchsorted(times, features["time"][indices] - 1)
            ends = np.searchsorted(times, features["time"][indices])
            cumulative = np.vstack([np.zeros((1, 11)), np.cumsum(gas - baseline, 0)])
            arrays.update(
                rgb=features["rgb"][indices],
                audio=features["audio"][indices],
                target=((cumulative[ends] - cumulative[starts]) / (ends - starts)[:, None]).astype("float32"),
            )
        else:
            probes = pd.read_csv(
                io.BytesIO(archive.read(entry["run_id"] + "/annotations/probes.csv")),
                float_precision="round_trip",
            )
            values = []
            for probe in [1, 2]:
                selected = probes[probes.topic.eq(f"/meatmeet/probe_{probe}/temperature")]
                measured = (selected.log_ns.to_numpy("int64") - int(entry["origin_ns"])) / 1e9
                values.append(np.interp(query, measured, selected.temperature_C.to_numpy()))
            values = np.column_stack(values).astype(record["probe_interpolation_dtype"])
            arrays.update(
                rgb=features["rgb"][indices],
                audio=features["audio"][indices],
                sensor=features["voc"][indices],
                length=features["length"][indices],
                target=values.mean(1, keepdims=True).astype("float32"),
                probe_targets=values,
            )
        path = root / "tasks" / folder / "data" / (view + ".npz")
        np.savez_compressed(path, **arrays)
        record.update(
            schema=entry["schema"],
            cache_path=str(path.resolve()),
            cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        if group.endswith("olfactory"):
            record.update(path=str(path.resolve()), sha256=record["cache_sha256"])
        if group.endswith("delay"):
            record.update(history_path=str(path.resolve()), history_sha256=record["cache_sha256"])
        result[group] = record
    # Environment is measured on the same native rows as the primary VOC input.
    targets = pd.read_csv(args.source / entry["targets"], float_precision="round_trip")
    starts, ends = targets.sensor_start.to_numpy(int), targets.sensor_stop.to_numpy(int)
    slots = (starts[:, None] + np.arange(16)).clip(max=len(rows) - 1)
    values = table[["temperature_C", "humidity_percent"]].to_numpy()[rows][slots].astype("float32")
    values[np.arange(16)[None] >= (ends - starts)[:, None]] = 0
    path = root / "tasks/perception/environmental_controls/environment" / (view + ".npz")
    np.savez_compressed(path, environment=values, time=targets.time.to_numpy(), length=ends - starts)
    result["environment"] = dict(
        environment_path=str(path.resolve()), environment_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    archive.close()
    print("Built sensor tasks " + view, flush=True)
    return view, result


pool = ThreadPoolExecutor(max_workers=8)
records = dict(pool.map(build_view, formation["records"]))
pool.shutdown()
for group, folder in folders.items():
    value = dict(
        protocol[group]["recipe"],
        foods=formation["foods"],
        records=[
            records[entry["view_id"]][group]
            for entry in formation["records"]
            if group in records[entry["view_id"]]
        ],
    )
    (root / "tasks" / folder / "protocol.json").write_text(json.dumps(value, indent=2) + "\n")
for task, value in primary.items():
    for record in value["records"]:
        record.update(records[record["view_id"]]["environment"])
    folder = root / "tasks/perception/environmental_controls"
    (folder / (task + "_protocol.json")).write_text(json.dumps(value, indent=2) + "\n")
    (folder / (task + "_normalization.json")).write_text(
        json.dumps(protocol["controls/environment"][task + "_normalization.json"], indent=2) + "\n"
    )
print("Sensor tasks and published cohorts rebuilt", flush=True)

# Fit the fixed-dimensional olfactory PCA baseline using training targets only.
folder = root / "tasks/olfactory_reconstruction/reference"
normalization = json.loads((folder / "normalization.json").read_text())
protocol = json.loads((folder / "protocol.json").read_text())
frame = pd.DataFrame([r for r in protocol["records"] if r["split"] == "train"])
covariance = np.zeros((11, 11))
for record in frame.to_dict("records"):
    archive = np.load(record["path"])
    values = (archive["target"] - np.asarray(normalization["target"]["mean"])) / np.asarray(
        normalization["target"]["std"]
    )
    weight = (
        1
        / frame.food.nunique()
        / frame[frame.food.eq(record["food"])].run_id.nunique()
        / frame.run_id.eq(record["run_id"]).sum()
    )
    covariance += weight * (values.T @ values) / len(values)
    archive.close()
eigenvalues, eigenvectors = np.linalg.eigh(covariance)
np.savez_compressed(
    folder / "pca.npz",
    components=eigenvectors[:, np.argsort(eigenvalues)[::-1][:8]],
    eigenvalues=np.sort(eigenvalues)[::-1],
    latent_dimension=8,
)
