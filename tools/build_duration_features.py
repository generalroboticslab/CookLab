"""Encode every declared observation duration directly from the released float WAV."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
import torchaudio

from frozen_encoders import load_encoders

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--assets", type=Path, required=True)
parser.add_argument("--shard", type=int, required=True)
args = parser.parse_args()
assert 0 <= args.shard < 8
root = Path(__file__).resolve().parents[1]
folder = root / "tasks/temporal_context/observation_duration"
(folder / "features").mkdir(parents=True, exist_ok=True)
protocol = json.loads((folder / "protocol.json").read_text())
formation = {
    r["view_id"]: r for r in json.loads((args.source / "protocols/formation.json").read_text())["records"]
}
torch.set_num_threads(2)
torch.set_grad_enabled(False)
visual, encoder = load_encoders(args.assets, "cuda")
del visual
print("Loaded full-window frozen BEATs encoder", flush=True)
for record in protocol["records"][args.shard :: 8]:
    entry = formation[record["view_id"]]
    archive = ZipFile(args.source / entry["archive"])
    waveform, rate = sf.read(
        io.BytesIO(archive.read(entry["run_id"] + "/" + entry["hub"] + "/audio/data.wav")), dtype="float32"
    )
    archive.close()
    assert rate == 48000
    source = np.load(record["cache_path"])
    arrays = dict(time=source["time"])
    for window in protocol["windows"]:
        outputs = []
        batch_size = {1: 64, 3: 32, 5: 16, 10: 4, 20: 1}[window]
        for start in range(0, len(source["time"]), batch_size):
            ends = source["audio_end"][start : start + batch_size]
            assert (ends - window * 48000 >= 0).all() and (ends <= len(waveform)).all()
            batch = torch.tensor(
                np.stack([waveform[end - window * 48000 : end] for end in ends]), device="cuda"
            )
            values = encoder.extract_features(torchaudio.functional.resample(batch, 48000, 16000))[0].mean(1)
            assert torch.isfinite(values).all()
            outputs.append(values.cpu().numpy())
            print(
                f'{record["view_id"]} {window}s {min(start+batch_size,len(source["time"]))}/{len(source["time"])}',
                flush=True,
            )
        arrays[f"audio_{window}"] = np.concatenate(outputs)
    source.close()
    path = folder / "features" / (record["view_id"] + ".npz")
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                windows=protocol["windows"],
                source="released native float WAV",
                pooling="full-window mean tokens",
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved duration features " + record["view_id"], flush=True)
