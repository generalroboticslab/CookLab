"""Build the portable primary feature bundle from per-recording observation ZIPs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchaudio

from frozen_encoders import load_encoders
from sequence_observations import read_view, read_native

args = argparse.ArgumentParser(description=__doc__)
args.add_argument(
    "--source", type=Path, required=True, help="CookLab Dataset root containing sequences/ and protocols/."
)
args.add_argument("--assets", type=Path, required=True, help="Verified local DINOv2 and BEATs assets.")
args.add_argument(
    "--output", type=Path, required=True, help="New directory for the generated feature bundle."
)
args.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args.add_argument(
    "--complete", action="store_true", help="Also encode every native window for supplementary tasks."
)
args = args.parse_args()
root = Path(__file__).resolve().parents[1]
protocol = json.loads((args.source / "protocols/formation.json").read_text())
assert protocol["schema_version"] == 1
assert not args.output.exists(), "Use a new output directory."
torch.set_num_threads(2)
torch.set_grad_enabled(False)
print("Loading verified DINOv2 and BEATs", flush=True)
visual, audio = load_encoders(args.assets, args.device)
args.output.mkdir(parents=True)
(args.output / "views").mkdir()
if args.complete:
    (args.output / "native").mkdir()
shutil.copyfile(root / "data/example/normalization.json", args.output / "normalization.json")
records = []
for entry in protocol["records"]:
    data, pixels, frame_indices, waveform, audio_start = (
        read_native(entry, args.source) if args.complete else read_view(entry, args.source)
    )
    encoded = {"rgb": [], "audio": []}
    for start in range(0, len(pixels), 64):
        images = np.stack(
            [
                np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC))
                for image in pixels[start : start + 64]
            ]
        )
        batch = torch.as_tensor(images, device=args.device).permute(0, 3, 1, 2).float() / 255
        mean = batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        scale = batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        features = visual((batch - mean) / scale)
        assert torch.isfinite(features).all()
        encoded["rgb"].append(features.cpu().numpy())
        print(f'{entry["view_id"]} RGB {min(start + 64, len(pixels))}/{len(pixels)}', flush=True)
    for start in range(0, len(audio_start), 32):
        batch = torch.as_tensor(
            np.stack([waveform[index : index + 144000] for index in audio_start[start : start + 32]]),
            device=args.device,
        )
        features = audio.extract_features(torchaudio.functional.resample(batch, 48000, 16000))[0]
        assert features.shape[-1] == 768 and torch.isfinite(features).all()
        encoded["audio"].append(features.mean(1).cpu().numpy())
        print(f'{entry["view_id"]} audio {min(start + 32, len(audio_start))}/{len(audio_start)}', flush=True)
    data.update(rgb=np.concatenate(encoded["rgb"])[frame_indices], audio=np.concatenate(encoded["audio"]))
    if args.complete:
        data["frame_rgb"] = np.concatenate(encoded["rgb"])
        np.savez_compressed(args.output / "native" / (entry["view_id"] + ".npz"), **data)
        targets = pd.read_csv(args.source / entry["targets"], float_precision="round_trip")
        indices = targets.window_index.to_numpy(int)
        data = {key: data[key][indices] for key in ["rgb", "audio", "voc", "length"]}
        for key in ["visible", "hidden", "visible_confidence", "hidden_confidence"]:
            data[key] = targets[key].to_numpy("float32")
        data.update(time=targets.time.to_numpy("float64"), food=targets.food.to_numpy("int64"))
        assert hashlib.sha256(data["voc"].tobytes()).hexdigest() == entry["reference_voc_sha256"]
    path = args.output / "views" / (entry["view_id"] + ".npz")
    np.savez_compressed(path, **data)
    records.append(
        {key: entry[key] for key in ["run_id", "view_id", "food", "split"]}
        | dict(
            path=path.relative_to(args.output).as_posix(),
            observations=len(data["time"]),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    )
    print(f'Saved {len(records)}/{len(protocol["records"])} views', flush=True)
manifest = dict(
    schema_version=1,
    scope="Primary tasks reconstructed from decoded observations",
    foods=protocol["foods"],
    records=records,
    normalization_sha256=hashlib.sha256((args.output / "normalization.json").read_bytes()).hexdigest(),
    formation_sha256=hashlib.sha256((args.source / "protocols/formation.json").read_bytes()).hexdigest(),
)
(args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Feature bundle complete: " + str(args.output), flush=True)
