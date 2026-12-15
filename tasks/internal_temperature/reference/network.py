"""Conditional full-window fusion with fixed slots and audited normalization."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
MODES = ['V', 'A', 'O', 'VA', 'VO', 'AO', 'VAO']


class WindowNet(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        if 'V' in mode:
            self.visual_projection = nn.Linear(384, 128)
            self.visual_sequence = nn.GRU(128, 128, batch_first=True)
        if 'A' in mode:
            self.audio_projection = nn.Linear(width, 128)
        if 'O' in mode:
            self.sensor_projection = nn.Linear(11, 128)
            position = torch.arange(101).float()[:, None]*torch.exp(torch.arange(0, 128, 2).float()*(-np.log(10000.)/128))
            encoding = torch.zeros(101, 128)
            encoding[:, 0::2] = position.sin(); encoding[:, 1::2] = position.cos()
            self.register_buffer('position', encoding)
            self.sequence = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 512, .1,
                activation='gelu', batch_first=True), 2, enable_nested_tensor=False)
            for layer in self.sequence.layers:
                nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
                nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
                nn.init.xavier_uniform_(layer.linear1.weight)
                nn.init.xavier_uniform_(layer.linear2.weight)
        self.head = nn.Sequential(nn.Linear(1 if mode == 'C' else 385 if mode.startswith('T') else 384, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, features, lengths):
        if self.mode == 'C':
            return self.head(features['context'])[:, 0]
        visual = self.visual_sequence(self.visual_projection(features['rgb']))[0][:, -1] if 'V' in self.mode else features['rgb'].new_zeros((len(lengths), 128))
        audio = self.audio_projection(features['audio']) if 'A' in self.mode else torch.zeros_like(visual)
        sensor = torch.zeros_like(visual)
        if 'O' in self.mode:
            values = features['sensor']
            valid = torch.arange(values.shape[1], device=values.device)[None, :] < lengths[:, None]
            output = self.sequence(self.sensor_projection(values)+self.position[None, :values.shape[1]], src_key_padding_mask=~valid)
            sensor = (output*valid[:, :, None]).sum(1)/lengths[:, None]
        slots = [visual, audio, sensor]+([features['context']] if self.mode.startswith('T') else [])
        return self.head(torch.cat(slots, 1))[:, 0]


def load_data(mode, window, target, split, device):
    protocol = json.loads((ROOT/'protocol.json').read_text())
    norms = json.loads((ROOT/'normalization.json').read_text())
    arrays, frames = [], []
    target_index = ['probe_mean'].index(target)
    assert window == 3
    for record in protocol['records']:
        if record['split'] != split:
            continue
        archive = np.load(record['cache_path'])
        mask = np.isfinite(archive['target'][:, target_index])
        if not mask.any():
            archive.close(); continue
        features = {}
        for key in ['rgb', 'audio', 'sensor']:
            norm = norms[target][key]
            features[key] = (archive[key][mask][..., norm['active']]-np.array(norm['mean']))/np.array(norm['std'])
        lengths = archive['length'][mask]
        features['sensor'][np.arange(16)[None, :] >= lengths[:, None]] = 0
        arrays.append(dict(**features, context=archive['time'][mask, None]/60,
            length=lengths, target=archive['target'][mask, target_index], confidence=np.ones(mask.sum())))
        frame = pd.DataFrame({key: [record[key]]*mask.sum() for key in ['run_id', 'view_id', 'food', 'split']})
        frame['time'] = archive['time'][mask]; frames.append(frame)
        archive.close()
    print(f'Loaded {mode}/{target}/{split}', flush=True)
    data = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    frame = pd.concat(frames, ignore_index=True); frame['target'] = data['target']
    counts = frame.groupby('view_id').size(); hubs = frame.groupby('run_id').view_id.nunique(); runs = frame.groupby('food').run_id.nunique()
    weights = 1/frame.view_id.map(counts)/frame.run_id.map(hubs)/frame.food.map(runs)
    weights /= weights.sum()
    assert all(np.isfinite(values).all() for values in data.values())
    data = {key: torch.tensor(values, dtype=torch.long if key == 'length' else torch.float32, device=device) for key, values in data.items()}
    data['features'] = {key: data.pop(key) for key in ['rgb', 'audio', 'sensor', 'context']}
    data.update(frame=frame, weights=torch.tensor(weights.to_numpy(), dtype=torch.float32), offset=norms[target]['target']['mean'][0], scale=norms[target]['target']['std'][0])
    return data


def evaluate(model, data):
    model.eval(); predictions = []
    for start in range(0, len(data['target']), 256):
        rows = slice(start, start+256)
        output = model({key: value[rows] for key, value in data['features'].items()}, data['length'][rows])*data['scale']+data['offset']
        predictions.append(output.detach().cpu().numpy())
    frame = data['frame'].copy(); frame['prediction'] = np.concatenate(predictions)
    frame['ae'] = abs(frame.prediction-frame.target); frame['se'] = (frame.prediction-frame.target)**2
    errors = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean()
    return dict(mae=float(errors.ae.mean()), rmse=float(np.sqrt(errors.se.mean()))), frame
