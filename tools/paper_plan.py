"""Freeze full paper fits and their dependencies using freshly rebuilt public inputs."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prepared", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
preparation = json.loads((args.prepared / "data/derived/preparation.json").read_text())
assert preparation and all(job["exit_code"] == 0 for job in preparation)
assert not (args.source / "task_inputs").exists()
root = Path(__file__).resolve().parents[1]
run = args.output.resolve()
checkout = run / "checkout"
run.mkdir(parents=True, exist_ok=False)
jobs, groups = [], {}
ignore = shutil.ignore_patterns(
    "trials",
    "selected",
    "logs",
    "jobs",
    "outputs",
    "__pycache__",
    "*.pid",
    "selection_lock.json",
    "verification.json",
    "status.json",
    "queue_status.json",
    "dataset_s*.pt",
    "teacher_s*.json",
)
for name in ["tasks", "data"]:
    shutil.copytree(args.prepared / name, checkout / name, copy_function=os.link, ignore=ignore)
# Replace code by copies before any edits: immutable arrays and public assets alone share inodes.
for relative in ["tools", "tasks", "models"]:
    for path in (root / relative).rglob("*.py"):
        target = checkout / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        shutil.copy2(path, target)
for path in (root / "tools").glob("*.json"):
    shutil.copy2(path, checkout / "tools" / path.name)
for path in checkout.rglob("*.json"):
    content = path.read_text().replace(str(args.prepared.resolve()), str(checkout))
    path.unlink()
    path.write_text(content)
assets = args.prepared.resolve() / "data/task_backbones"
for relative, target in [
    ("spatial/models/vae", assets / "vae"),
    ("spatial/models/torch", assets / "torch"),
    ("diffusion/models/sd15", assets / "sd15"),
    ("spatial/spatial_latents.pt", checkout / "tasks/unseen_surface/training/spatial_latents.pt"),
]:
    link = checkout / "tasks/unseen_surface" / relative
    link.parent.mkdir(parents=True, exist_ok=True)
    assert not link.exists(), link
    link.symlink_to(target)
(checkout / "tasks/unseen_surface/diffusion/assets.json").write_text(
    (assets / "manifest.json").read_text()
)
(checkout / "tasks/sensor_robustness/reference/evaluations").mkdir(exist_ok=True)
for family in ["surface_memory/history", "olfactory_memory/window"]:
    folder = checkout / "tasks" / family
    protocol = json.loads((folder / "protocol.json").read_text())
    digest = protocol["data_sha256" if family.startswith("surface") else "dataset_sha256"]
    assert hashlib.sha256((folder / "dataset.pt").read_bytes()).hexdigest() == digest
    verification = dict(
        status="passed",
        source="public sequence rebuild acceptance",
        code_hashes={
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ["model.py", "train.py"]
        },
    )
    (folder / "verification.json").write_text(json.dumps(verification, indent=2))


def add_job(name, command, dependencies=()):
    """Declare a durable node with explicit prerequisites and its native command."""
    assert name not in {job["name"] for job in jobs}
    jobs.append(
        dict(
            name=name,
            command=[sys.executable, "-u", *map(str, command)],
            dependencies=list(dependencies),
        )
    )
    return name


def add_grid(family, folder, axes, dependencies=()):
    """Declare both rates and all three seeds, then a locked selection/evaluation node."""
    folder = checkout / "tasks" / folder
    (folder / "jobs").mkdir(exist_ok=True)
    (folder / "trials").mkdir(exist_ok=True)
    specs, nodes = [], []
    for values in itertools.product(*axes.values(), [0.001, 0.0003], range(3)):
        spec = dict(
            zip(axes, values[:-2]), rate=values[-2], seed=values[-1], epochs=200, stage="train"
        )
        if family in ["spatial", "diffusion", "post_temperature"]:
            spec["lr"] = spec.pop("rate") * (0.1 if family == "diffusion" else 1)
        spec["name"] = "_".join(str(value) for value in values)
        if family == "ae":
            spec["teacher"] = None
        if family == "olfactory":
            spec["teacher"] = "selected_ae" if spec["method"] in ["latent", "fine"] else None
        path = folder / "jobs" / (spec["name"] + ".json")
        path.write_text(json.dumps(spec, indent=2) + "\n")
        specs.append(str(path))
        node = family + "_" + spec["name"]
        nodes.append(
            add_job(node, [checkout / "tools/paper_worker.py", "fit", family, path], dependencies)
        )
    groups[family] = dict(folder=str(folder), specs=specs)
    return add_job(
        family + "_selected", [checkout / "tools/paper_worker.py", "select", family, run], nodes
    )


primary = add_grid(
    "primary",
    "perception/reference",
    dict(mode=["V", "A", "O", "VA", "VO", "AO", "VAO"], target=["food", "visible", "hidden"]),
)
add_grid(
    "environment",
    "perception/environmental_controls",
    dict(mode=["E", "B", "VAE", "VAB"], target=["food", "visible", "hidden"]),
)
add_grid(
    "channel",
    "channel_ablation/reference",
    dict(
        mode=[f"{kind}{channel:02d}" for kind in ["LOCO", "ONLY"] for channel in range(1, 12)],
        target=["food", "visible", "hidden"],
    ),
)
add_grid(
    "architecture",
    "unimodal_comparison/reference",
    dict(
        architecture=[
            "clip",
            "dinov2",
            "dinov3",
            "mel",
            "beats",
            "ast",
            "voc_cnn",
            "voc_gru",
            "voc_transformer",
            "voc_tcn",
            "voc_lstm",
        ],
        target=["food", "visible", "hidden"],
    ),
)
add_grid(
    "duration",
    "temporal_context/observation_duration",
    dict(mode=["V", "A", "O"], window=[1, 3, 5, 10, 20], target=["visible", "hidden"]),
)
add_grid(
    "internal_temperature",
    "internal_temperature/reference",
    dict(mode=["V", "A", "O", "VA", "VO", "AO", "VAO"], window=[3], target=["probe_mean"]),
)
add_grid(
    "paired",
    "sensor_robustness/reference",
    dict(method=["unit1", "unit2", "joint"], target=["food", "visible", "hidden"]),
)
ae = add_grid("ae", "olfactory_reconstruction/reference", dict(method=["ae"], mode=["G"]))
add_grid(
    "olfactory",
    "olfactory_reconstruction/reference",
    dict(method=["direct", "pca", "latent", "fine", "masked", "diffusion"], mode=["V", "A", "VA"]),
    [ae],
)
history = []
for mode, seed in itertools.product(["reset", "shared", "surface", "surface_gt"], range(3)):
    history.append(
        add_job(
            f"history_{mode}_s{seed}",
            [checkout / "tasks/surface_memory/history/train.py", mode, seed],
        )
    )
anchors = []
for seed in range(3):
    anchors.append(
        add_job(
            f"anchors_s{seed}",
            [checkout / "tools/paper_worker.py", "anchors", str(seed), run],
            [f"history_reset_s{seed}", *anchors[-1:]],
        )
    )
for family, kind, seed in itertools.product(["recent", "residual"], ["pred", "gt"], range(3)):
    add_job(
        f"{family}_{kind}_s{seed}",
        [checkout / f"tasks/surface_memory/{family}/train.py", f"{family}_{kind}", seed],
        anchors,
    )
for mode, window, target, seed in itertools.product(
    ["reset", "shared", "surface"], [0, 3, 10, 20, 60], ["visible", "hidden"], range(3)
):
    add_job(
        f"olfactory_memory_{mode}_{window}_{target}_s{seed}",
        [checkout / "tasks/olfactory_memory/window/train.py", mode, window, target, seed],
    )
add_grid(
    "post_temperature", "post_flip_temperature/reference", dict(input=["V", "AO", "VAO", "VAOT"])
)
gate = add_job(
    "image_representation",
    [checkout / "tools/paper_worker.py", "representation", "images", run],
    [primary],
)
add_grid(
    "spatial",
    "unseen_surface/spatial",
    dict(method=["spatial_unet"], input=["V", "AO", "VAO"]),
    [gate],
)
add_grid(
    "diffusion",
    "unseen_surface/diffusion",
    dict(method=["sd15_lora"], input=["V", "AO", "VAO"]),
    [gate],
)
for control in ["baselines", "shuffle", "stages", "delay", "robustness"]:
    add_job(
        "control_" + control,
        [checkout / "tools/paper_worker.py", "control", control, run],
        [primary],
    )
for target in ["food", "visible", "hidden"]:
    add_job(
        "alignment_retrain_" + target,
        [checkout / "tasks/olfactory_alignment/reference/retrain.py", target],
    )
add_job(
    "paper_analysis", [checkout / "tools/paper_analysis.py", run], [job["name"] for job in jobs]
)
manifest = json.loads((args.source / "manifest.json").read_text())
plan = dict(
    checkout=str(checkout),
    dataset=str(args.source.resolve()),
    dataset_manifest=manifest,
    dataset_manifest_sha256=hashlib.sha256(
        (args.source / "manifest.json").read_bytes()
    ).hexdigest(),
    assets=str(args.prepared.resolve() / "data/task_backbones"),
    allowed_physical_gpus=list(range(5)),
    seeds=[0, 1, 2],
    maximum_epochs=200,
    primary_draws_per_round=16384,
    groups=groups,
    jobs=jobs,
    scope="All main-paper and appendix experiments; full budgets; validation-only selection",
)
assert all(set(job["dependencies"]) <= {row["name"] for row in jobs} for job in jobs)
(run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
print(json.dumps(dict(jobs=len(jobs), groups=len(groups), checkout=str(checkout))), flush=True)
