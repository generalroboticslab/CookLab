"""Full-cohort paper controls, codec validation and post-flip temperature scoring."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

action, family, argument = sys.argv[1:]
run = Path(argument)
root = Path(__file__).resolve().parents[1]
plan = json.loads((run / "plan.json").read_text())
torch.set_num_threads(2)
torch.set_grad_enabled(False)
primary = root / "tasks/perception/reference"
if action != "temperature":
    selected = json.loads((primary / "selection_lock.json").read_text())["jobs"]

if action == "representation":
    os.environ["TORCH_HOME"] = str(Path(plan["assets"]) / "torch")
    import lpips
    from diffusers import AutoencoderKL
    from torch.nn import functional as F

    folder = root / "tasks/unseen_surface"
    probes = [
        job for job in selected if job["mode"] == "V" and job["target"] in ["food", "visible"]
    ]
    assert len(probes) == 6
    (folder / "downstream/protocol.json").write_text(json.dumps(dict(probe_jobs=probes), indent=2))
    shutil.copy2(folder / "training/cohort.csv", folder / "downstream/cohort.csv")
    contract = json.loads((root / "tools/encoders.json").read_text())
    assets = root / "data/encoders"
    (assets / "dinov2_provenance.json").write_text(
        json.dumps(
            dict(
                source_directory=str(assets / "dinov2"),
                checkpoint=str(assets / "dinov2_vits14_pretrain.pth"),
                checkpoint_sha256=contract["weights"]["dinov2"]["sha256"],
            )
        )
    )
    sys.path.insert(0, str(folder / "spatial"))
    from evaluator import FrozenProbe, image_metrics

    data = torch.load(folder / "training/dataset.pt", map_location="cpu", weights_only=False)
    latents = torch.load(
        folder / "training/spatial_latents.pt", map_location="cuda", weights_only=True
    )
    vae = (
        AutoencoderKL.from_pretrained(Path(plan["assets"]) / "vae", local_files_only=True)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    perceptual = lpips.LPIPS(net="alex").cuda().eval().requires_grad_(False)
    probe = FrozenProbe().cuda()
    cohort = pd.read_csv(folder / "training/cohort.csv").set_index("pair_id")
    rows = []
    indices = [i for i, split in enumerate(data["split"]) if split == "validation"]
    assert latents["target"].shape == (len(data["split"]), 4, 32, 32)
    for start in range(0, len(indices), 8):
        ids = indices[start : start + 8]
        decoded = (
            F.interpolate(
                vae.decode(latents["target"][ids] * latents["scale"] + latents["mean"]).sample,
                size=(128, 128),
                mode="bicubic",
                align_corners=False,
            )
            / 2
            + 0.5
        ).clamp(0, 1)
        reference = data["target_rgb"][ids].cuda().float() / 255
        metrics = (
            image_metrics(decoded, reference, data["mask"][ids].cuda(), perceptual).cpu().numpy()
        )
        outputs = probe((decoded * 255).round().byte().cpu().numpy())
        for local, index in enumerate(ids):
            record = cohort.loc[data["records"][index]["pair_id"]].to_dict()
            rows.append(
                dict(
                    record,
                    pair_id=data["records"][index]["pair_id"],
                    MAE=float(metrics[local, 0]),
                    SSIM=float(metrics[local, 3]),
                    LPIPS=float(metrics[local, 4]),
                    predicted_food=int(outputs["food"][local].argmax()),
                    predicted_state=float(outputs["visible"][local]),
                )
            )
        print(
            f"Validation codec reconstruction {min(start + 8, len(indices))}/{len(indices)}",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    assert np.isfinite(frame[["MAE", "SSIM", "LPIPS", "predicted_state"]].to_numpy()).all()
    frame.to_csv(folder / "spatial/vae_validation_pairs.csv", index=False)
    gate = dict(
        passed=True,
        validation_pairs=len(frame),
        test_used=False,
        criterion="finite validation reconstruction, correct latent shape and pinned public codec",
        historical_private_codec_comparison=False,
        dataset_sha256=hashlib.sha256((folder / "training/dataset.pt").read_bytes()).hexdigest(),
        validation_metrics=frame[["MAE", "SSIM", "LPIPS"]].mean().to_dict(),
    )
    (folder / "spatial/representation_gate.json").write_text(json.dumps(gate, indent=2))
    # Reference image and downstream scores use the same fresh three-seed visual probes.
    for method in ["real_target", "copy_visible", "vae_reference"]:
        spec = dict(name=method, method=method, input="V", seed=0)
        path = folder / "spatial" / (method + ".json")
        path.write_text(json.dumps(spec))
        subprocess.run(
            [sys.executable, "-u", str(folder / "spatial/evaluate.py"), str(path)], check=True
        )
elif action == "temperature":
    folder = root / "tasks/post_flip_temperature/reference"
    data = torch.load(folder / "dataset.pt", map_location="cuda", weights_only=False)
    frame = pd.DataFrame(data["records"])
    jobs = json.loads((folder / "selection_lock.json").read_text())["jobs"]
    scores = []
    for job in jobs:
        columns = {
            "V": ["rgb"],
            "AO": ["audio", "gas"],
            "VAO": ["rgb", "audio", "gas"],
            "VAOT": ["rgb", "audio", "gas", "thermal"],
        }[job["input"]]
        values = torch.cat([data[key] for key in columns], 1)
        checkpoint = folder / "trials" / job["name"] / "best.pt"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == job["checkpoint_sha256"]
        saved = torch.load(checkpoint, map_location="cuda", weights_only=False)
        model = (
            torch.nn.Sequential(
                torch.nn.Linear(values.shape[1], 128),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(128, 1),
            )
            .cuda()
            .eval()
        )
        model.load_state_dict(saved["state"])
        for split in ["validation", "test"]:
            mask = frame.split.eq(split).to_numpy()
            prediction = model(values[torch.tensor(mask, device="cuda")]).flatten()
            result = frame[mask].copy()
            result["prediction"] = (
                prediction.cpu().numpy() * data["target_scale"] + data["target_mean"]
            )
            result["ae"] = abs(result.prediction - result.target_C)
            result["se"] = (result.prediction - result.target_C) ** 2
            balanced = (
                result.groupby(["food", "run_id", "event_key"])[["ae", "se"]]
                .mean()
                .groupby(["food", "run_id"])
                .mean()
                .groupby("food")
                .mean()
                .mean()
            )
            result.to_csv(checkpoint.parent / (split + "_predictions.csv"), index=False)
            scores.append(
                dict(
                    name=job["name"],
                    input=job["input"],
                    seed=job["seed"],
                    split=split,
                    mae=float(balanced.ae),
                    rmse=float(np.sqrt(balanced.se)),
                    pairs=len(result),
                    recordings=result.run_id.nunique(),
                )
            )
            print(scores[-1], flush=True)
    for split in ["validation", "test"]:
        result = frame[frame.split.eq(split)].copy()
        result["ae"] = abs(result.visible_C - result.target_C)
        result["se"] = (result.visible_C - result.target_C) ** 2
        balanced = (
            result.groupby(["food", "run_id", "event_key"])[["ae", "se"]]
            .mean()
            .groupby(["food", "run_id"])
            .mean()
            .groupby("food")
            .mean()
            .mean()
        )
        scores.append(
            dict(
                name="persistence",
                input="T",
                seed=-1,
                split=split,
                mae=float(balanced.ae),
                rmse=float(np.sqrt(balanced.se)),
                pairs=len(result),
                recordings=result.run_id.nunique(),
            )
        )
    pd.DataFrame(scores).to_csv(folder / "metrics.csv", index=False)
elif family in ["baselines", "shuffle", "stages"]:
    path = root / (
        "tasks/stage_contributions/analysis/analyze.py"
        if family == "stages"
        else f"tasks/olfactory_alignment/reference/{family}.py"
    )
    subprocess.run([sys.executable, "-u", str(path)], check=True)
elif family == "delay":
    folder = root / "tasks/temporal_context/input_delay"
    protocol = json.loads((folder / "protocol.json").read_text())
    jobs = []
    for job in selected:
        if job["target"] == "food":
            continue
        checkpoint = primary / "trials" / job["name"] / "model.pt"
        item = dict(job, checkpoint=str(checkpoint))
        for split in ["validation", "test"]:
            path = checkpoint.parent / (split + "_predictions.csv")
            item[split + "_predictions"] = str(path)
            item[split + "_prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        jobs.append(item)
    protocol.update(
        jobs=jobs,
        normalization_path=str(primary / "state_normalization.json"),
        normalization_sha256=hashlib.sha256(
            (primary / "state_normalization.json").read_bytes()
        ).hexdigest(),
    )
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2))
    for number in range(len(jobs)):
        subprocess.run([sys.executable, "-u", str(folder / "evaluate.py"), str(number)], check=True)
elif family == "robustness":
    folder = root / "tasks/sensor_robustness/reference"
    (folder / "evaluations").mkdir(exist_ok=True)
    for job in selected:
        job = dict(job, study="fixed")
        path = folder / "jobs" / (job["name"] + "_fixed.json")
        path.write_text(json.dumps(job))
        subprocess.run([sys.executable, "-u", str(folder / "evaluate.py"), str(path)], check=True)
else:
    raise ValueError((action, family))
