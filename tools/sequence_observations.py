"""Read exported observations and the locked primary-task formation tables."""

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image


def read_view(entry, source):
    """Recover selected PNGs, audio windows, VOC samples and supplied targets."""
    source = Path(source)
    labels = source / entry["targets"]
    assert hashlib.sha256(labels.read_bytes()).hexdigest() == entry["targets_sha256"]
    targets = pd.read_csv(labels, float_precision="round_trip")
    archive = ZipFile(source / entry["archive"])
    prefix = entry["run_id"] + "/" + entry["hub"]
    windows = pd.read_csv(io.BytesIO(archive.read(prefix + "/windows.csv")), float_precision="round_trip")
    selected = windows.iloc[targets.window_index.to_numpy()]
    frames = pd.read_csv(io.BytesIO(archive.read(prefix + "/rgb/frames.csv")))
    frame_indices = selected[["rgb_first", "rgb_second", "rgb_third"]].to_numpy(dtype=int)
    unique, inverse = np.unique(frame_indices, return_inverse=True)
    pixels = np.stack(
        [
            np.asarray(
                Image.open(io.BytesIO(archive.read(prefix + "/" + frames.iloc[index]["file"]))).convert("RGB")
            )
            for index in unique
        ]
    )
    waveform, rate = sf.read(io.BytesIO(archive.read(prefix + "/audio/data.wav")), dtype="float32")
    assert rate == 48000 and waveform.ndim == 1
    readings = pd.read_csv(io.BytesIO(archive.read(prefix + "/sensors/readings.csv")))
    archive.close()
    values = (
        readings[[f"sensor{i}_V" for i in range(1, 12)]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy()[entry["valid_sensor_rows"]]
    )
    start, stop = targets.sensor_start.to_numpy(int), targets.sensor_stop.to_numpy(int)
    length = stop - start
    assert ((length >= 1) & (length <= 16)).all()
    voc = np.stack(
        [
            np.pad(values[left:right].astype("float32"), ((0, 16 - (right - left)), (0, 0)))
            for left, right in zip(start, stop)
        ]
    )
    voc = (voc - np.asarray(entry["voc_baseline"], dtype=entry["baseline_dtype"])).astype("float32")
    voc[np.arange(16)[None, :] >= length[:, None]] = 0
    assert hashlib.sha256(voc.tobytes()).hexdigest() == entry["reference_voc_sha256"]
    audio_start = selected.audio_start_sample.to_numpy(int)
    assert (audio_start >= 0).all() and (audio_start + 144000 <= len(waveform)).all()
    data = {
        key: targets[key].to_numpy(dtype="float32")
        for key in ["visible", "hidden", "visible_confidence", "hidden_confidence"]
    }
    data.update(
        time=targets.time.to_numpy("float64"),
        food=targets.food.to_numpy("int64"),
        voc=voc,
        length=length.astype("int64"),
    )
    return data, pixels, inverse.reshape(-1, 3), waveform, audio_start


def read_native(entry, source):
    """Read all causal observation windows and native measured rows in one sequence view."""
    source = Path(source)
    archive = ZipFile(source / entry["archive"])
    prefix = entry["run_id"] + "/" + entry["hub"]
    windows = pd.read_csv(io.BytesIO(archive.read(prefix + "/windows.csv")), float_precision="round_trip")
    formation = pd.read_csv(io.BytesIO(archive.read(prefix + "/formation.csv")), float_precision="round_trip")
    frames = pd.read_csv(io.BytesIO(archive.read(prefix + "/rgb/frames.csv")), float_precision="round_trip")
    pixels = np.stack(
        [
            np.asarray(Image.open(io.BytesIO(archive.read(prefix + "/" + name))).convert("RGB"))
            for name in frames.file
        ]
    )
    waveform, rate = sf.read(io.BytesIO(archive.read(prefix + "/audio/data.wav")), dtype="float32")
    assert rate == 48000 and waveform.ndim == 1
    readings = pd.read_csv(
        io.BytesIO(archive.read(prefix + "/sensors/readings.csv")), float_precision="round_trip"
    )
    clock = pd.read_csv(io.BytesIO(archive.read(prefix + "/sensors/clock.csv")), float_precision="round_trip")
    archive.close()
    values = (
        readings[[f"sensor{i}_V" for i in range(1, 12)]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy()[entry["valid_sensor_rows"]]
    )
    times = clock.bag_seconds.to_numpy()[entry["valid_sensor_rows"]]
    assert np.isfinite(times).all() and (np.diff(times) > 0).all()
    start, stop = formation.sensor_start.to_numpy(int), formation.sensor_stop.to_numpy(int)
    length = stop - start
    assert ((length >= 1) & (length <= 16)).all()
    slots = (start[:, None] + np.arange(16)).clip(max=len(values) - 1)
    voc = (
        values[slots].astype("float32") - np.asarray(entry["voc_baseline"], dtype=entry["baseline_dtype"])
    ).astype("float32")
    voc[np.arange(16)[None] >= length[:, None]] = 0
    data = dict(
        time=formation.time.to_numpy("float64"),
        voc=voc,
        length=length.astype("int64"),
        frame_time=frames.nominal_bag_seconds.to_numpy("float64"),
    )
    indices = windows[["rgb_first", "rgb_second", "rgb_third"]].to_numpy(int)
    audio_start = windows.audio_start_sample.to_numpy(int)
    assert len(indices) == len(length) and (audio_start >= 0).all()
    assert (audio_start + 144000 <= len(waveform)).all()
    return data, pixels, indices, waveform, audio_start
