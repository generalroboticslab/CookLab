"""Fixed architectures, variable history, balanced state evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WINDOWS = [1, 3, 5, 10, 20]


class WindowNet(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        self.mode = mode
        if mode == 'V':
            self.projection = nn.Linear(384, 128)
            self.sequence = nn.GRU(128, 128, batch_first=True)
        elif mode == 'A':
            self.projection = nn.Linear(width, 128)
        elif mode == 'O':
            self.projection = nn.Linear(11, 128)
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
        else:
            assert mode == 'C'
        self.head = nn.Sequential(nn.Linear(10 if mode == 'C' else 384, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, features, lengths):
        if self.mode == 'C':
            return self.head(features)[:, 0]
        output = self.projection(features)
        if self.mode == 'V':
            output = self.sequence(output)[0][:, -1]
        elif self.mode == 'O':
            valid = torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None]
            output = self.sequence(output+self.position[None, :features.shape[1]], src_key_padding_mask=~valid)
            output = (output*valid[:, :, None]).sum(1)/lengths[:, None]
        slots = [torch.zeros_like(output) for _ in range(3)]
        slots[['V', 'A', 'O'].index(self.mode)] = output
        return self.head(torch.cat(slots, 1))[:, 0]


def load_data(mode, window, target, split, device, normalize=True):
    protocol = json.loads((ROOT/'protocol.json').read_text())
    arrays, frames = [], []
    target_index = ['visible', 'hidden'].index(target)
    for index, record in enumerate(protocol['records']):
        if record['split'] != split or target == 'hidden' and record['schema'] != 'dual':
            continue
        archive = np.load(record['cache_path'])
        mask = np.isfinite(archive['target'][:, target_index])
        if not mask.any():
            archive.close(); continue
        lengths = np.ones(mask.sum(), dtype=int)
        if mode == 'V':
            values = archive['rgb'][mask, -window:]
        elif mode == 'A':
            path = ROOT/'features'/(record['view_id']+'.npz')
            features = np.load(path)
            np.testing.assert_array_equal(features['time'], archive['time'])
            values = features[f'audio_{window}'][mask]
            features.close()
        elif mode == 'O':
            starts = archive['starts'][mask, WINDOWS.index(window)]
            lengths = archive['ends'][mask]-starts
            indices = (starts[:, None]+np.arange(window*5+1)[None, :]).clip(max=len(archive['gas'])-1)
            values = archive['gas'][indices]
            values[np.arange(window*5+1)[None, :] >= lengths[:, None]] = 0
        else:
            assert mode == 'C' and window == 0
            food = np.zeros((mask.sum(), 9), dtype=np.float32)
            food[:, protocol['foods'].index(record['food'])] = 1
            values = np.column_stack([archive['time'][mask]/60, food])
        arrays.append(dict(features=values, length=lengths, target=archive['target'][mask, target_index],
                           confidence=archive['confidence'][mask, target_index]))
        frame = pd.DataFrame({key: [record[key]]*mask.sum() for key in ['run_id', 'view_id', 'food', 'split']})
        frame['time'] = archive['time'][mask]
        frames.append(frame)
        archive.close()
        if index % 20 == 0:
            print(f'Loading {mode}/{window}/{target}/{split}: view {index}', flush=True)
    data = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    frame = pd.concat(frames, ignore_index=True)
    frame['target'] = data['target']
    counts = frame.groupby('view_id').size(); hubs = frame.groupby('run_id').view_id.nunique(); runs = frame.groupby('food').run_id.nunique()
    weights = 1/frame.view_id.map(counts)/frame.run_id.map(hubs)/frame.food.map(runs)
    weights /= weights.sum()
    data.update(frame=frame, weights=weights.to_numpy())
    if not normalize:
        return data
    normalization = json.loads((ROOT/'normalization.json').read_text())[f'{mode}_{window}_{target}']
    if mode != 'C':
        data['features'] = (data['features'][..., normalization['active']]-np.array(normalization['mean']))/np.array(normalization['std'])
    if mode == 'O':
        data['features'][np.arange(window*5+1)[None, :] >= data['length'][:, None]] = 0
    assert np.isfinite(data['features']).all()
    data = {key: torch.tensor(value, dtype=torch.long if key == 'length' else torch.float32,
            device='cpu' if key == 'weights' else device) for key, value in data.items() if key != 'frame'}
    data.update(frame=frame, offset=normalization['offset'])
    return data


def evaluate(model, data):
    model.eval()
    predictions = []
    for start in range(0, len(data['target']), 256):
        rows = slice(start, start+256)
        output = model(data['features'][rows], data['length'][rows])+data['offset']
        predictions.append(output.detach().cpu().numpy())
    frame = data['frame'].copy()
    frame['prediction'] = np.concatenate(predictions)
    frame['ae'] = abs(frame.prediction-frame.target)
    frame['se'] = (frame.prediction-frame.target)**2
    errors = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean()
    return dict(mae=float(errors.ae.mean()), rmse=float(np.sqrt(errors.se.mean()))), frame
