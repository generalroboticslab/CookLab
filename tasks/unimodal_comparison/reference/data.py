"""Load matching labels/features and preserve the original task metric weighting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent


def load_data(architecture, target, split, device):
    task = 'food' if target == 'food' else 'state'
    protocol = json.loads((ROOT/(task+'_protocol.json')).read_text())
    normalization = json.loads((ROOT/(task+'_normalization.json')).read_text())[target]
    arrays = []; frames = []
    for index, record in enumerate(protocol['records']):
        if record['split'] != split:
            continue
        path = Path(record['cache_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['cache_sha256']
        archive = np.load(path)
        masks = np.ones(len(archive['time']), dtype=bool) if target == 'food' else np.isfinite(archive['target'][:, protocol['targets'].index(target)])
        if not masks.any():
            archive.close()
            continue
        if target == 'hidden':
            assert record['schema'] == 'dual'
        if architecture.startswith('voc_'):
            values = archive['voc'][masks].copy()
        elif architecture in ['dinov2','beats']:
            path=Path(record['rgb_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==record['features_sha256']
            features=np.load(path);indices=np.asarray(record['rgb_indices'])[masks]
            values=features['rgb' if architecture=='dinov2' else 'beats'][indices];features.close()
        else:
            metadata = record['feature_sources']['clip' if architecture == 'ast' else architecture]
            path = Path(metadata['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['sha256']
            features = np.load(path, mmap_mode='r')
            indices = np.asarray(record['rgb_indices'])[masks]
            if architecture == 'mel':
                values = np.asarray(features[indices], dtype=np.float32)
            else:
                values = features['ast' if architecture == 'ast' else 'rgb'][indices]
                features.close()
        metadata = normalization['voc' if architecture.startswith('voc_') else 'rgb' if architecture=='dinov2' else architecture]
        if architecture=='beats':values=values[:,metadata['active']]
        mean = np.asarray(metadata['mean'])
        std = np.asarray(metadata['std'])
        values = (values-mean[None, :, None])/std[None, :, None] if architecture == 'mel' else (values-mean)/std
        values = values.astype(np.float32)
        lengths = archive['length'][masks]
        if architecture.startswith('voc_'):
            values[np.arange(16)[None, :] >= lengths[:, None]] = 0
        assert np.isfinite(values).all()
        arrays.append(dict(values=values, length=lengths,
            target=archive['target'][masks] if target == 'food' else archive['target'][masks, protocol['targets'].index(target)],
            confidence=np.ones(masks.sum()) if target == 'food' else archive['confidence'][masks, protocol['targets'].index(target)]))
        frame = pd.DataFrame({key: record[key] for key in ['run_id', 'view_id', 'food', 'split', 'schema']}, index=np.arange(masks.sum()))
        frame['time'] = archive['time'][masks]
        frame['confidence'] = arrays[-1]['confidence']
        frames.append(frame)
        archive.close()
        if index % 15 == 0:
            print(f'Loaded {architecture}/{target}/{split}: {index} views', flush=True)
    data = {key: np.concatenate([values[key] for values in arrays]) for key in arrays[0]}
    frame = pd.concat(frames, ignore_index=True)
    frame['target'] = data['target']
    counts = frame.groupby('view_id').size(); hubs = frame.groupby('run_id').view_id.nunique(); runs = frame.groupby('food').run_id.nunique()
    weights = 1/frame.view_id.map(counts)/frame.run_id.map(hubs)
    if target != 'food' or split == 'train':
        weights /= frame.food.map(runs)
    weights /= weights.sum()
    data = {key: torch.tensor(values, dtype=torch.long if key == 'length' or key == 'target' and target == 'food' else torch.float32,
                              device=device) for key, values in data.items()}
    data.update(frame=frame, weights=torch.tensor(weights.to_numpy(), dtype=torch.float32),
                offset=0. if target == 'food' else normalization['target']['mean'][0])
    return data


def evaluate(model, data, target):
    model.eval()
    predictions = []
    for index in range(0, len(data['target']), 512):
        rows = slice(index, index+512)
        output = model(data['values'][rows], data['length'][rows])
        predictions.append((output.softmax(1) if target == 'food' else output+data['offset']).detach().cpu().numpy())
    values = np.concatenate(predictions)
    frame = data['frame'].copy()
    if target == 'food':
        frame['prediction'] = values.argmax(1)
        for index in range(model.outputs):
            frame[f'p{index}'] = values[:, index]
        frame['weight'] = data['weights'].detach().cpu().numpy()
        counts = np.zeros((model.outputs, model.outputs))
        np.add.at(counts, (frame.target.to_numpy(int), frame.prediction.to_numpy(int)), frame.weight.to_numpy())
        metrics = dict(accuracy=float(np.trace(counts)/counts.sum()), macro_f1=float((2*np.diag(counts)/(counts.sum(0)+counts.sum(1))).mean()))
    else:
        frame['prediction'] = values
        frame['ae'] = abs(frame.prediction-frame.target); frame['se'] = (frame.prediction-frame.target)**2
        part = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean()
        metrics = dict(mae=float(part.ae.mean()), rmse=float(np.sqrt(part.se.mean())))
    return metrics, frame
