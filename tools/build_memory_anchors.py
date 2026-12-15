"""Generate causal recent/residual anchors using a freshly trained reset teacher."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
root = Path(__file__).resolve().parents[1]
folder = root / "tasks/surface_memory/history"
protocol = json.loads((folder / "protocol.json").read_text())
spec = importlib.util.spec_from_file_location("fresh_memory_teacher", folder / "model.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.set_num_threads(2)
torch.set_grad_enabled(False)
teacher = module.HistoryModel("reset", protocol["feature_width"], protocol["hidden_width"]).eval()
teacher.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
records = torch.load(folder / "dataset.pt", map_location="cpu", weights_only=False)
for number, record in enumerate(records):
    time = record["frame"].time.to_numpy()
    known = record["context"][:, 5].numpy().astype(bool)
    prediction = teacher(
        record["features"][None], record["context"][None], record["roles"][None], record["stages"][None]
    )[0]
    banks = {mode: torch.zeros(len(time), 2, 390) for mode in ["pred", "gt"]}
    for side in range(2):
        visible = record["roles"][:, side, 2].numpy().astype(bool)
        candidates = np.flatnonzero(visible & known)
        boundary = np.where(visible, time, record["frame"].stage_cutoff.to_numpy())
        last = np.searchsorted(time[candidates], boundary, side="right") - 1
        available = last >= 0
        target, source = np.flatnonzero(available), candidates[last[available]]
        assert (time[source] <= boundary[target]).all()
        assert visible[source].all() and known[source].all()
        keys = np.where(visible, np.arange(len(time)) + 100000, record["frame"].episode.to_numpy())
        segment = np.cumsum(np.r_[True, keys[1:] != keys[:-1]])
        for mode, bank in banks.items():
            bank[:, side, 389] = torch.tensor(segment)
            bank[target, side, 3:387] = record["features"][source, :384]
            bank[target, side, 387] = torch.tensor((time[target] - time[source]) / 60, dtype=torch.float32)
            bank[target, side, 388] = 1
            if mode == "gt":
                bank[:, side, :3] = record["stages"][:, side]
            else:
                bank[target, side, 0] = prediction[source, side] / 6
                bank[target, side, 1] = bank[target, side, 387]
                bank[target, side, 2] = 1
        assert all(torch.isfinite(bank).all() for bank in banks.values())
    for mode, bank in banks.items():
        record["stages_" + mode] = bank
    if number % 50 == 0:
        print(f"Fresh teacher anchors {number}/{len(records)}", flush=True)
for family in ["recent", "residual"]:
    folder = root / "tasks/surface_memory" / family
    path = folder / f"dataset_s{args.seed}.pt"
    torch.save(records, path)
    provenance = dict(
        seed=args.seed,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        checkpoint=str(args.checkpoint.resolve()),
        causal_anchor_checks_passed=True,
    )
    (folder / f"teacher_s{args.seed}.json").write_text(json.dumps(provenance, indent=2) + "\n")
    value = dict(
        protocol,
        modes=[family + "_pred", family + "_gt"],
        seeds=[int(p.stem.split("_s")[1]) for p in sorted(folder.glob("dataset_s*.pt"))],
        data_sha256={
            p.stem.split("_s")[1]: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.glob("dataset_s*.pt"))
        },
    )
    (folder / "protocol.json").write_text(json.dumps(value, indent=2) + "\n")
    (folder / "verification.json").write_text(
        json.dumps(
            dict(status="passed", causal_anchor_checks=True, pretrained_CookLab_teacher_download=False)
        )
        + "\n"
    )
(args.output / "result.json").write_text(
    json.dumps(
        dict(
            status="passed",
            seed=args.seed,
            views=len(records),
            teacher_checkpoint_sha256=provenance["checkpoint_sha256"],
        ),
        indent=2,
    )
    + "\n"
)
print("Fresh teacher anchors generated; no historical predictions loaded", flush=True)
