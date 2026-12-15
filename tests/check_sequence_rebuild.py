"""Check a complete observation-only release and its regenerated native/primary features."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--primary", type=Path, required=True)
args = parser.parse_args()
assert not (args.source / "task_inputs").exists()
formation = json.loads((args.source / "protocols/formation.json").read_text())
manifest = json.loads((args.primary / "manifest.json").read_text())
assert len(formation["records"]) == len(manifest["records"]) == 578
assert [r["view_id"] for r in formation["records"]] == [r["view_id"] for r in manifest["records"]]
assert {r["view_id"] for r in formation["records"]} == {r["view_id"] for r in manifest["records"]}
assert len({r["run_id"] for r in formation["records"]}) == 290
tasks = json.loads((args.source / "protocols/tasks.json").read_text())
test_runs = {record["run_id"] for record in formation["records"] if record["split"] == "test"}
for group in ["temporal/duration", "temporal/delay"]:
    assert {record["run_id"] for record in tasks[group]["records"] if record["split"] == "test"} == test_runs
for name in ["formation.json", "tasks.json", "pairs.json"]:
    pending = [json.loads((args.source / "protocols" / name).read_text())]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            assert "asset" not in value and "source_filename" not in value
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str):
            assert not value.startswith(("/home/", "/archive/"))

counts = Counter()
for run in sorted({r["run_id"] for r in formation["records"]}):
    archive = ZipFile(args.source / "sequences" / (run + ".zip"))
    names = archive.namelist()
    assert len(names) == len(set(names)), run + ": duplicate archive members"
    assert all(
        Path(name).suffix.lower() in [".png", ".jpg", ".jpeg", ".tiff", ".wav", ".csv", ".json"]
        for name in names
    )
    assert all(name.startswith(run + "/") and ".." not in Path(name).parts for name in names)
    archive.close()
    counts["sequences"] += 1
    if counts["sequences"] % 50 == 0:
        print("Checked observation archive layout", counts["sequences"], "/290", flush=True)
for entry in formation["records"]:
    selected = pd.read_csv(args.source / entry["targets"], float_precision="round_trip")
    data = np.load(args.primary / "views" / (entry["view_id"] + ".npz"))
    native = np.load(args.primary / "native" / (entry["view_id"] + ".npz"))
    indices = selected.window_index.to_numpy(int)
    assert entry["schema"] == ("dual" if np.isfinite(data["hidden"]).any() else "single")
    for key in ["time", "food", "visible", "hidden", "visible_confidence", "hidden_confidence"]:
        expected = selected[key].to_numpy(dtype=data[key].dtype)
        np.testing.assert_array_equal(data[key], expected, err_msg=entry["view_id"] + "/" + key)
    for key in ["voc", "length", "rgb", "audio"]:
        np.testing.assert_array_equal(data[key], native[key][indices])
    assert np.isfinite(native["rgb"]).all() and np.isfinite(native["audio"]).all()
    assert native["frame_rgb"].shape[1] == 384 and native["audio"].shape[1] == 768
    assert (np.diff(native["time"]) > 0).all()
    counts["primary_windows"] += len(data["time"])
    counts["native_windows"] += len(native["time"])
    data.close()
    native.close()
    counts["views"] += 1
    if counts["views"] % 50 == 0:
        print("Checked exact supervision and feature selection", counts["views"], "/578", flush=True)
pairs = json.loads((args.source / "protocols/pairs.json").read_text())["records"]
assert len(pairs) == 1000 and len({r["pair_id"] for r in pairs}) == 1000
assert sum(r["temperature_eligible"] for r in pairs) == 977
for pair in pairs:
    assert len(pair["input_rgb"]) == 3
    assert all(pair["input_start"] <= r["source_s"] <= pair["input_end"] for r in pair["input_rgb"])
    assert pair["target_rgb"]["source_s"] > pair["input_end"]
frame = pd.DataFrame(pairs)
assert frame.groupby("run_id").split.nunique().eq(1).all()
assert len(frame[frame.split.eq("test")]) == 244
assert counts["primary_windows"] == 143203 and counts["native_windows"] == 180151
print(json.dumps(dict(status="passed", **counts)), flush=True)
