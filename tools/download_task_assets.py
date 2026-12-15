"""Download revision-pinned external backbones for hidden-surface image checks."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from torch.hub import download_url_to_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
backbones = {
    "vae": {
        "repository": "stabilityai/sd-vae-ft-mse",
        "revision": "31f26fdeee1355a5c34592e401dd41e45d25a493",
        "patterns": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "sd15": {
        "repository": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "revision": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        "patterns": [
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "scheduler/scheduler_config.json",
        ],
    },
}
for name, source in backbones.items():
    print("Downloading pinned " + name, flush=True)
    snapshot_download(
        source["repository"],
        revision=source["revision"],
        local_dir=args.output / name,
        allow_patterns=source["patterns"],
    )
folder = args.output / "torch/hub/checkpoints"
folder.mkdir(parents=True, exist_ok=True)
path = folder / "alexnet-owt-7be5be79.pth"
url = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
download_url_to_file(url, str(path), hash_prefix="7be5be79", progress=True)
files = [path for path in args.output.rglob("*") if path.is_file() and ".cache" not in path.parts]
manifest = {"backbones": backbones, "alexnet_url": url, "files": {}}
for path in files:
    manifest["files"][str(path.relative_to(args.output))] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
(args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Backbone downloads and hashes recorded", flush=True)
