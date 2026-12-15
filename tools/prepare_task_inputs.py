"""Build every task input locally from the complete observation-only sequence release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--source", type=Path, required=True, help="CookLab Dataset root containing sequences/ and protocols/."
)
parser.add_argument("--primary", type=Path, required=True, help="Feature bundle built with --complete.")
parser.add_argument(
    "--assets", type=Path, required=True, help="Pinned image backbones from download_task_assets.py."
)
args = parser.parse_args()
args.source, args.primary, args.assets = args.source.resolve(), args.primary.resolve(), args.assets.resolve()
root = Path(__file__).resolve().parents[1]
assert (args.primary / "native").is_dir(), "Build features with --complete first."
assert not (args.source / "task_inputs").exists(), "Use the observation-only release."
assert torch.cuda.is_available(), "Task encoder preparation requires CUDA."
(root / "data/derived").mkdir(parents=True, exist_ok=False)
logs = root / "data/derived/logs"
logs.mkdir()
command = [
    sys.executable,
    "-u",
    str(root / "tools/prepare_primary_tasks.py"),
    "--source",
    str(args.source),
    "--primary",
    str(args.primary),
]
subprocess.run(command, cwd=root, check=True)
# Measured-input preparation and annotated memory construction write distinct task folders.
pending = [
    (
        name,
        [
            sys.executable,
            "-u",
            str(root / "tools" / name),
            "--source",
            str(args.source),
            "--primary",
            str(args.primary),
        ],
    )
    for name in ["build_sensor_tasks.py", "build_memory_tasks.py"]
]
running = []
for name, command in pending:
    log = (logs / (name + ".log")).open("w")
    process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    running.append((name, process, log))
while any(process.poll() is None for _, process, _ in running):
    print({name: process.poll() for name, process, _ in running}, flush=True)
    time.sleep(15)
for name, process, log in running:
    log.close()
    assert process.returncode == 0, name + "; inspect " + log.name
pending = [
    (
        "images",
        [
            sys.executable,
            "-u",
            str(root / "tools/build_image_tasks.py"),
            "--source",
            str(args.source),
            "--assets",
            str(args.assets),
        ],
    )
]
for kind in ["clip", "dinov3", "mel", "robustness"]:
    for shard in range(8):
        pending.append(
            (
                kind + "_" + str(shard),
                [
                    sys.executable,
                    "-u",
                    str(root / "tools/build_architecture_features.py"),
                    "--source",
                    str(args.source),
                    "--assets",
                    str(root / "data/encoders"),
                    "--kind",
                    kind,
                    "--shard",
                    str(shard),
                ],
            )
        )
for shard in range(8):
    pending.append(
        (
            "duration_" + str(shard),
            [
                sys.executable,
                "-u",
                str(root / "tools/build_duration_features.py"),
                "--source",
                str(args.source),
                "--assets",
                str(root / "data/encoders"),
                "--shard",
                str(shard),
            ],
        )
    )
active, results = {}, []
while pending or active:
    for gpu in range(torch.cuda.device_count()):
        if gpu in active or not pending:
            continue
        name, command = pending.pop(0)
        log = (logs / (name + ".log")).open("w")
        process = subprocess.Popen(
            command,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"
            ),
        )
        active[gpu] = name, process, log
        print(f"Started reconstruction {name} on GPU {gpu}", flush=True)
    for gpu, (name, process, log) in list(active.items()):
        if process.poll() is None:
            continue
        log.close()
        results.append(dict(name=name, exit_code=process.returncode))
        del active[gpu]
        print(f"Finished reconstruction {name}, exit={process.returncode}", flush=True)
    print(
        f"Reconstruction finished {len(results)}; running {len(active)}; pending {len(pending)}", flush=True
    )
    (root / "data/derived/preparation.json").write_text(json.dumps(results, indent=2) + "\n")
    if active:
        time.sleep(15)
assert all(result["exit_code"] == 0 for result in results), "Inspect derived/logs for failed reconstruction."
protocol = json.loads((args.source / "protocols/tasks.json").read_text())["controls/unimodal"]
for task in ["food", "state"]:
    value = json.loads((root / f"tasks/perception/reference/{task}_protocol.json").read_text())
    for record in value["records"]:
        record["feature_sources"] = {}
        for kind in ["clip", "dinov3", "mel"]:
            path = (
                root
                / "tasks/unimodal_comparison/reference/features"
                / kind
                / (record["view_id"] + (".npy" if kind == "mel" else ".npz"))
            )
            record["feature_sources"][kind] = dict(
                path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
    folder = root / "tasks/unimodal_comparison/reference"
    (folder / (task + "_protocol.json")).write_text(json.dumps(value, indent=2) + "\n")
    (folder / (task + "_normalization.json")).write_text(
        json.dumps(protocol[task + "_normalization.json"], indent=2) + "\n"
    )
print(
    "All task inputs rebuilt from observations. Recent/residual anchors require a newly trained reset teacher.",
    flush=True,
)
