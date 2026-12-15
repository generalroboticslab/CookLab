"""Rebuild flip image supervision, frozen features, VAE latents and surface temperatures."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F
from diffusers import AutoencoderKL

from frozen_encoders import load_encoders

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--assets", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
protocol = json.loads((args.source / "protocols/pairs.json").read_text())
torch.set_num_threads(2)
torch.set_grad_enabled(False)
visual, acoustic = load_encoders(root / "data/encoders", "cuda")
folder = root / "tasks/unseen_surface/training"
folder.mkdir(parents=True, exist_ok=True)
(folder.parent / "downstream").mkdir(exist_ok=True)
arrays = {key: [] for key in ["input_rgb", "target_rgb", "mask", "pan_mask", "rgb", "audio", "gas"]}
records, temperatures, cohort = [], [], []


def read_pair(pair):
    """Read observed frames and measurements plus published region annotations."""
    archive = ZipFile(args.source / "sequences" / (pair["run_id"] + ".zip"))
    images = [
        Image.open(io.BytesIO(archive.read(frame["path"]))).convert("RGB") for frame in pair["input_rgb"]
    ]
    target = Image.open(io.BytesIO(archive.read(pair["target_rgb"]["path"]))).convert("RGB")
    observations = dict(
        pixels=np.stack([np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC)) for image in images]),
        input_rgb=np.asarray(images[-1].crop(pair["crop"]).resize((128, 128), Image.Resampling.BICUBIC))
        .transpose(2, 0, 1)
        .copy(),
        target_rgb=np.asarray(target.crop(pair["crop"]).resize((128, 128), Image.Resampling.BICUBIC))
        .transpose(2, 0, 1)
        .copy(),
        mask=np.asarray(Image.open(io.BytesIO(archive.read(pair["food_mask"])))) > 0,
        pan_mask=np.asarray(Image.open(io.BytesIO(archive.read(pair["pan_mask"])))) > 0,
    )
    observations["waveform"], rate = sf.read(io.BytesIO(archive.read(pair["audio"])), dtype="float32")
    assert rate == 48000 and observations["waveform"].shape == (144000,)
    table = pd.read_csv(io.BytesIO(archive.read(pair["sensors"])), float_precision="round_trip")
    gas = table[[f"sensor{i}_V" for i in range(1, 12)]].to_numpy() - np.asarray(pair["gas_baseline_volts"])
    observations["gas"] = np.concatenate([gas.mean(0), gas.std(0)]).astype("float32")
    measurement = {}
    if pair["temperature_eligible"]:
        for role in ["input_thermal", "target_thermal"]:
            values = np.asarray(Image.open(io.BytesIO(archive.read(pair[role]["path"]))))
            mask = np.asarray(Image.open(io.BytesIO(archive.read(pair[role]["mask"])))) > 0
            assert values.shape == mask.shape and np.isfinite(values).all()
            measurement[role] = float(values[mask].mean())
        assert (
            pair["input_start"]
            <= pair["input_thermal"]["source_s"]
            < pair["input_end"]
            < pair["target_thermal"]["source_s"]
        )
    archive.close()
    return observations, measurement


for start in range(0, len(protocol["records"]), 16):
    pairs = protocol["records"][start : start + 16]
    observations = [read_pair(pair) for pair in pairs]
    batch = (
        torch.tensor(np.concatenate([value["pixels"] for value, _ in observations]), device="cuda")
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    rgb = (
        visual(
            (batch - batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
            / batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        .reshape(len(pairs), 1152)
        .cpu()
    )
    waveform = torch.tensor(np.stack([value["waveform"] for value, _ in observations]), device="cuda")
    audio = acoustic.extract_features(torchaudio.functional.resample(waveform, 48000, 16000))[0].mean(1).cpu()
    for local, (pair, (value, measurement)) in enumerate(zip(pairs, observations)):
        for key in ["input_rgb", "target_rgb", "mask", "pan_mask", "gas"]:
            arrays[key].append(torch.from_numpy(value[key]))
        arrays["rgb"].append(rgb[local])
        arrays["audio"].append(audio[local])
        records.append(
            {
                key: pair[key]
                for key in [
                    "pair_id",
                    "event_key",
                    "run_id",
                    "food",
                    "split",
                    "hub",
                    "input_end",
                    "target_horizon_seconds",
                    "crop",
                ]
            }
        )
        if pair["split"] != "train":
            cohort.append(dict(pair["downstream"], pair_id=pair["pair_id"]))
        if measurement:
            temperatures.append(
                dict(
                    pair_index=start + local,
                    **{
                        key: pair[key]
                        for key in ["pair_id", "event_key", "run_id", "food", "split", "hub", "input_end"]
                    },
                    target_C=measurement["target_thermal"],
                    visible_C=measurement["input_thermal"],
                    target_time=pair["target_thermal"]["source_s"],
                    input_thermal_time=pair["input_thermal"]["source_s"],
                )
            )
    print(
        f'Rebuilt image measurements and encodings {min(start+16,len(protocol["records"]))}/{len(protocol["records"])}',
        flush=True,
    )
del visual, acoustic
torch.cuda.empty_cache()
arrays = {key: torch.stack(value) for key, value in arrays.items()}
for key in ["rgb", "audio", "gas"]:
    stats = protocol["image_normalization"][key]
    arrays[key] = (arrays[key] - torch.tensor(stats["mean"])) / torch.tensor(stats["scale"])
frame = pd.DataFrame(records)
frame["weight"] = 0.0
for split, part in frame.groupby("split"):
    for index, record in part.iterrows():
        food = part[part.food.eq(record.food)]
        run = food[food.run_id.eq(record.run_id)]
        event = run[run.event_key.eq(record.event_key)]
        frame.loc[index, "weight"] = len(part) / (
            part.food.nunique() * food.run_id.nunique() * run.event_key.nunique() * len(event)
        )
arrays.update(
    records=frame.to_dict("records"),
    split=frame.split.tolist(),
    weight=torch.tensor(frame.weight.to_numpy(), dtype=torch.float32),
)
pan = dict(arrays, mask=arrays["pan_mask"])
pan.pop("pan_mask")
torch.save(pan, folder / "dataset.pt")
torch.save(arrays, folder / "food_dataset.pt")
pd.DataFrame(cohort).to_csv(folder / "cohort.csv", index=False)
vae = (
    AutoencoderKL.from_pretrained(args.assets / "vae", local_files_only=True)
    .cuda()
    .eval()
    .requires_grad_(False)
)
latents = {}
for key in ["input_rgb", "target_rgb"]:
    parts = []
    for start in range(0, len(frame), 16):
        values = arrays[key][start : start + 16].cuda().float() / 127.5 - 1
        values = F.interpolate(values, size=(256, 256), mode="bicubic", align_corners=False).clamp(-1, 1)
        parts.append(vae.encode(values).latent_dist.mode().cpu())
        print(f"Generated VAE {key} {min(start+16,len(frame))}/{len(frame)}", flush=True)
    latents[key] = torch.cat(parts)
train = frame.split.eq("train").to_numpy()
mean = latents["target_rgb"][train].mean((0, 2, 3), keepdim=True)
scale = latents["target_rgb"][train].std((0, 2, 3), keepdim=True)
torch.save(
    dict(
        input=(latents["input_rgb"] - mean) / scale,
        target=(latents["target_rgb"] - mean) / scale,
        mean=mean,
        scale=scale,
    ),
    folder / "spatial_latents.pt",
)
frame = pd.DataFrame(temperatures)
frame["weight"] = 0.0
for split, part in frame.groupby("split"):
    for index, record in part.iterrows():
        food = part[part.food.eq(record.food)]
        run = food[food.run_id.eq(record.run_id)]
        event = run[run.event_key.eq(record.event_key)]
        frame.loc[index, "weight"] = len(part) / (
            part.food.nunique() * food.run_id.nunique() * run.event_key.nunique() * len(event)
        )
train = frame.split.eq("train")
mean, scale = float(frame.loc[train, "target_C"].mean()), float(frame.loc[train, "target_C"].std(ddof=0))
thermal_mean, thermal_scale = float(frame.loc[train, "visible_C"].mean()), float(
    frame.loc[train, "visible_C"].std(ddof=0)
)
packed = {key: arrays[key][frame.pair_index.to_numpy()] for key in ["rgb", "audio", "gas"]}
packed.update(
    target=torch.tensor((frame.target_C.to_numpy() - mean) / scale, dtype=torch.float32),
    thermal=torch.tensor(
        ((frame.visible_C.to_numpy() - thermal_mean) / thermal_scale)[:, None], dtype=torch.float32
    ),
    target_mean=mean,
    target_scale=scale,
    weight=torch.tensor(frame.weight.to_numpy(), dtype=torch.float32),
    records=frame.to_dict("records"),
)
torch.save(packed, root / "tasks/post_flip_temperature/reference/dataset.pt")
print("Rebuilt images, masks, temperatures and latents exclusively from sequence observations", flush=True)
