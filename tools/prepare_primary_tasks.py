"""Adapt regenerated primary features and complete paired test cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--primary", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]

primary = args.primary.resolve()
assets = root / "data/derived"
formation = json.loads((args.source / "protocols/formation.json").read_text())
identities = {r["view_id"]: r for r in formation["records"]}
output = assets / "primary"
output.mkdir(exist_ok=True)
manifest = json.loads((primary / "manifest.json").read_text())
manifest["records"].sort(key=lambda record: list(identities).index(record["view_id"]))
stats = json.loads((primary / "normalization.json").read_text())
protocols = {
    task: dict(
        foods=manifest["foods"],
        targets=["food"] if task == "food" else ["visible", "hidden"],
        records=[],
    )
    for task in ["food", "state"]
}
for i, entry in enumerate(manifest["records"]):
    archive = np.load(primary / entry["path"])
    values = dict(archive)
    archive.close()
    feature = output / (entry["view_id"] + "_features.npz")
    np.savez_compressed(feature, rgb=values["rgb"], beats=values["audio"])
    schema = "dual" if np.isfinite(values["hidden"]).any() else "single"
    for task in protocols:
        target = (
            values["food"] if task == "food" else np.column_stack([values[k] for k in ["visible", "hidden"]])
        )
        confidence = (
            np.ones(len(target), np.float32)
            if task == "food"
            else np.column_stack([values[k + "_confidence"] for k in ["visible", "hidden"]])
        )
        path = output / (entry["view_id"] + "_" + task + ".npz")
        np.savez_compressed(
            path,
            time=values["time"],
            voc=values["voc"],
            length=values["length"],
            target=target,
            confidence=confidence,
        )
        protocols[task]["records"].append(
            {key: entry[key] for key in ["run_id", "view_id", "food", "split"]}
            | dict(
                schema=schema,
                hub=int(identities[entry["view_id"]]["hub"][-1]) + 1,
                origin_ns=identities[entry["view_id"]]["origin_ns"],
                supervision_start_seconds=identities[entry["view_id"]]["entry_seconds"],
                cache_path=str(path.resolve()),
                cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rgb_path=str(feature.resolve()),
                features_sha256=hashlib.sha256(feature.read_bytes()).hexdigest(),
                rgb_indices=list(range(len(target))),
            )
        )
    if i % 100 == 0:
        print("Materialized primary task views", i, flush=True)
for task, protocol in protocols.items():
    for location in [
        "tasks/perception/reference",
        "tasks/channel_ablation/reference",
        "tasks/olfactory_alignment/reference",
    ]:
        folder = root / location
        (folder / (task + "_protocol.json")).write_text(json.dumps(protocol, indent=2) + "\n")
        norm = (
            {"food": stats["food"]} if task == "food" else {key: stats[key] for key in ["visible", "hidden"]}
        )
        (folder / (task + "_normalization.json")).write_text(json.dumps(norm, indent=2) + "\n")
print("Primary and channel inputs ready", flush=True)

robust = root / "tasks/sensor_robustness/reference"
(robust / "paired").mkdir(parents=True, exist_ok=True)
(robust / "features").mkdir(exist_ok=True)
paired = []
for task, protocol in protocols.items():
    (robust / (task + "_protocol.json")).write_text(json.dumps(protocol, indent=2) + "\n")
    shutil.copyfile(
        root / "tasks/perception/reference" / (task + "_normalization.json"),
        robust / (task + "_normalization.json"),
    )
    runs = {}
    for record in protocol["records"]:
        runs.setdefault(record["run_id"], []).append(record)
    for run, views in runs.items():
        if len(views) != 2:
            continue
        views = sorted(views, key=lambda r: r["hub"])
        raw = [np.load(r["cache_path"]) for r in views]
        features = [np.load(r["rgb_path"]) for r in views]
        stamps = [np.rint(raw[i]["time"] * 1e9).astype("int64") + views[i]["origin_ns"] for i in range(2)]
        common, first, second = np.intersect1d(*stamps, return_indices=True)
        if not len(common):
            for archive in raw + features:
                archive.close()
            continue
        rows = [first, second]
        np.testing.assert_array_equal(raw[0]["target"][first], raw[1]["target"][second])
        arrays = {key: np.stack([raw[i][key][rows[i]] for i in range(2)], 1) for key in ["voc", "length"]}
        arrays.update(
            rgb=np.stack([features[i]["rgb"][rows[i]] for i in range(2)], 1),
            audio=np.stack([features[i]["beats"][rows[i]] for i in range(2)], 1),
            time=raw[0]["time"][first],
            absolute_time_ns=common,
            target=raw[0]["target"][first],
            confidence=raw[0]["confidence"][first],
        )
        path = robust / "paired" / (task + "_" + run + ".npz")
        np.savez_compressed(path, **arrays)
        paired.append(
            dict(
                task=task,
                run_id=run,
                view_id=run + "_paired",
                food=views[0]["food"],
                split=views[0]["split"],
                path=str(path.resolve()),
                views=views,
                paired_rows=[first.tolist(), second.tolist()],
            )
        )
        for archive in raw + features:
            archive.close()
    print("Paired " + task + " inputs rebuilt", flush=True)
(robust / "paired_protocol.json").write_text(json.dumps(dict(records=paired), indent=2) + "\n")
