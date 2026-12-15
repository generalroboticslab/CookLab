"""Re-encode alternative architectures and reproducible corruptions from sequence pixels/audio."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchaudio

from sequence_observations import read_native
from frozen_encoders import load_encoders

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--assets", type=Path, required=True)
parser.add_argument("--kind", choices=["clip", "dinov3", "mel", "robustness"], required=True)
parser.add_argument("--shard", type=int, required=True)
args = parser.parse_args()
assert 0 <= args.shard < 8
root = Path(__file__).resolve().parents[1]
os.environ["USE_TF"], os.environ["USE_FLAX"] = "0", "0"
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.manual_seed(0)
formation = json.loads((args.source / "protocols/formation.json").read_text())
contract = json.loads((root / "tools/architecture_encoders.json").read_text())
if args.kind in ["clip", "dinov3"]:
    for relative, digest in contract["clip_ast" if args.kind == "clip" else "dinov3"]["files"].items():
        assert hashlib.sha256((args.assets / relative).read_bytes()).hexdigest() == digest, relative
if args.kind == "clip":
    from transformers import ASTModel, ASTFeatureExtractor

    sys.path.insert(0, str(args.assets / "clip_ast/CLIP"))
    import clip

    encoder, processor = clip.load(str(args.assets / "clip_ast/clip.pt"), device="cuda", jit=False)
    encoder = encoder.float().eval().requires_grad_(False)
    acoustic = (
        ASTModel.from_pretrained(
            args.assets / "clip_ast/ast", local_files_only=True, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    audio_processor = ASTFeatureExtractor.from_pretrained(args.assets / "clip_ast/ast", local_files_only=True)
elif args.kind == "dinov3":
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(args.assets / "dinov3/hf", local_files_only=True)
    encoder = (
        AutoModel.from_pretrained(
            args.assets / "dinov3/hf", local_files_only=True, attn_implementation="sdpa"
        )
        .float()
        .cuda()
        .eval()
        .requires_grad_(False)
    )
elif args.kind == "mel":
    encoder = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160,
        f_min=50.0,
        f_max=8000.0,
        n_mels=64,
        power=2.0,
        center=True,
        pad_mode="reflect",
        norm=None,
        mel_scale="htk",
    ).cuda()
else:
    encoder, acoustic = load_encoders(args.assets, "cuda")
    del acoustic
    y, x = np.indices((64, 64))
    roi = (y - 32) ** 2 + (x - 32) ** 2 <= 32**2
entries = [r for r in formation["records"] if args.kind != "robustness" or r["split"] == "test"]
folder = root / (
    "tasks/sensor_robustness/reference/features"
    if args.kind == "robustness"
    else "tasks/unimodal_comparison/reference/features/" + args.kind
)
folder.mkdir(parents=True, exist_ok=True)
print("Loaded frozen encoder " + args.kind, flush=True)
for entry in entries[args.shard :: 8]:
    data, pixels, frame_indices, waveform, audio_start = read_native(entry, args.source)
    targets = pd.read_csv(args.source / entry["targets"])
    selected = targets.window_index.to_numpy(int)
    arrays = {}
    if args.kind in ["clip", "dinov3"]:
        outputs = []
        for start in range(0, len(pixels), 64):
            images = [Image.fromarray(image) for image in pixels[start : start + 64]]
            if args.kind == "clip":
                encoded = encoder.encode_image(torch.stack([processor(image) for image in images]).cuda())
            else:
                encoded = encoder(
                    pixel_values=processor(images=images, return_tensors="pt")["pixel_values"].cuda()
                ).last_hidden_state[:, 0]
            outputs.append(encoded.cpu().numpy())
            print(
                f'{args.kind} {entry["view_id"]} frames {min(start+64, len(pixels))}/{len(pixels)}',
                flush=True,
            )
        arrays["rgb"] = np.concatenate(outputs)[frame_indices[selected]]
    if args.kind in ["clip", "mel"]:
        outputs = []
        for start in range(0, len(selected), 16):
            indices = audio_start[selected[start : start + 16]]
            batch = torch.tensor(
                np.stack([waveform[index : index + 144000] for index in indices]), device="cuda"
            )
            batch = torchaudio.functional.resample(batch, 48000, 16000)
            if args.kind == "clip":
                encoded = acoustic(
                    audio_processor(list(batch.cpu().numpy()), sampling_rate=16000, return_tensors="pt")[
                        "input_values"
                    ].cuda()
                ).pooler_output
            else:
                encoded = encoder(batch).clamp_min(1e-10).log()
            outputs.append(encoded.cpu().numpy().astype("float16" if args.kind == "mel" else "float32"))
            print(
                f'{args.kind} {entry["view_id"]} audio {min(start+16,len(selected))}/{len(selected)}',
                flush=True,
            )
        arrays["ast" if args.kind == "clip" else "mel"] = np.concatenate(outputs)
    if args.kind == "robustness":
        rng = np.random.default_rng(
            int(hashlib.sha256(entry["view_id"].encode()).hexdigest()[:8], 16) + 20261107
        )
        center = rng.integers(16, 49, size=2)
        order = np.flatnonzero(roi)
        order = order[
            np.argsort(np.maximum(abs(y - center[0]), abs(x - center[1])).ravel()[order], kind="stable")
        ]
        permutation = rng.permutation(len(pixels))
        fields = rng.random((len(pixels), 8, 8)).astype("float32")
        arrays["indices"] = frame_indices[selected]
        for condition in ["clean", "mask25", "mask50", "mask100", "light10", "light30", "heavy10", "heavy30"]:
            corrupted = pixels.copy()
            if condition.startswith("mask"):
                mask = np.zeros((64, 64), bool)
                mask.ravel()[order[: round(len(order) * int(condition[4:]) / 100)]] = True
                corrupted[:, mask] = 0
            if condition.startswith(("light", "heavy")):
                for index in permutation[: round(len(pixels) * int(condition[-2:]) / 100)]:
                    field = np.asarray(
                        Image.fromarray(fields[index]).resize((64, 64), Image.Resampling.BILINEAR)
                    )
                    alpha = ((0.35 if condition.startswith("light") else 0.80) * (0.4 + 0.6 * field) * roi)[
                        :, :, None
                    ]
                    corrupted[index] = np.rint(pixels[index] * (1 - alpha) + 235 * alpha).astype("uint8")
            outputs = []
            for start in range(0, len(pixels), 64):
                images = np.stack(
                    [
                        np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC))
                        for image in corrupted[start : start + 64]
                    ]
                )
                batch = torch.tensor(images, device="cuda").permute(0, 3, 1, 2).float() / 255
                encoded = encoder(
                    (batch - batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
                    / batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                )
                outputs.append(encoded.cpu().numpy())
                print(f'{entry["view_id"]} {condition} {min(start+64,len(pixels))}/{len(pixels)}', flush=True)
            arrays[condition] = np.concatenate(outputs)
    path = folder / (entry["view_id"] + (".npy" if args.kind == "mel" else ".npz"))
    if args.kind == "mel":
        np.save(path, arrays["mel"])
    else:
        np.savez_compressed(path, **arrays)
    assert all(np.isfinite(array).all() for array in arrays.values())
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frozen=True,
                source_archive=entry["archive"],
                kind=args.kind,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved " + str(path), flush=True)
