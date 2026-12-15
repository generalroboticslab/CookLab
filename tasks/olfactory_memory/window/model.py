"""Original modality encoders with independent, shared, or physical-surface memory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.fusion import AudioFusionNet

ROOT = Path(__file__).resolve().parent


class MemoryNet(AudioFusionNet):
    def __init__(self, mode, window, offset=0.):
        super().__init__('VA' if window == 0 else 'VAO', 1, 768)
        assert mode in ['reset', 'shared', 'surface'] and window in [0, 3, 10, 20, 60]
        self.memory_mode, self.window, self.offset = mode, window, offset
        if window:
            capacity = window * 5 + 1
            position = torch.arange(capacity).float()[:, None] * torch.exp(torch.arange(0, 128, 2).float() * (-np.log(10000.) / 128))
            encoding = torch.zeros(capacity, 128)
            encoding[:, 0::2], encoding[:, 1::2] = position.sin(), position.cos()
            self.voc_position = encoding
        self.context_projection = nn.Linear(5, 384, bias=False)
        self.role_projection = nn.Linear(3, 384, bias=False)
        self.memory = nn.GRU(384, 128, batch_first=True)
        self.memory_projection = nn.Linear(128, 384, bias=False)
        for layer in [self.context_projection, self.role_projection, self.memory_projection]:
            nn.init.zeros_(layer.weight)

    def encode(self, rgb, audio, voc, length):
        visual = self.visual_sequence(self.visual_projection(rgb))[0][:, -1]
        acoustic = self.audio_projection(audio)
        gas = torch.zeros_like(acoustic)
        if self.window:
            valid = torch.arange(voc.shape[1], device=voc.device)[None] < length[:, None]
            encoded = self.voc_sequence(self.voc_projection(voc) + self.voc_position[None, :voc.shape[1]], src_key_padding_mask=~valid)
            gas = (encoded * valid[:, :, None]).sum(1) / length[:, None]
        return torch.cat([visual, acoustic, gas], 1)

    def forward(self, records, target, device):
        lengths = [len(r['context']) for r in records]
        values = {key: torch.cat([r[target][key] for r in records]).to(device) for key in ['rgb', 'audio', 'voc', 'length']}
        chunks = []
        chunk_size = 128 if self.window >= 10 else 512
        for start in range(0, sum(lengths), chunk_size):
            inputs = [values[key][start:start + chunk_size] for key in ['rgb', 'audio', 'voc', 'length']]
            chunks.append(checkpoint(self.encode, *inputs, use_reentrant=False) if self.training else self.encode(*inputs))
        encoded = pad_sequence(torch.cat(chunks).split(lengths), batch_first=True)
        context = pad_sequence([r['context'] for r in records], batch_first=True).to(device)
        roles = pad_sequence([r['roles'] for r in records], batch_first=True).to(device)
        visible = pad_sequence([r['visible_index'] for r in records], batch_first=True).to(device)
        base = encoded + self.context_projection(context)
        role = self.role_projection(roles)
        readout = base[:, :, None, :] + role
        batch, time = base.shape[:2]
        if self.memory_mode == 'shared':
            visible_role = role.gather(2, visible[:, :, None, None].expand(-1, -1, 1, 384)).squeeze(2)
            memory = self.memory(base + visible_role)[0][:, :, None, :].expand(-1, -1, 2, -1)
        elif self.memory_mode == 'reset':
            memory = self.memory(readout.reshape(batch * time * 2, 1, 384))[0].reshape(batch, time, 2, 128)
        else:
            inputs = readout.permute(0, 2, 1, 3).reshape(batch * 2, time, 384)
            memory = self.memory(inputs)[0].reshape(batch, 2, time, 128).permute(0, 2, 1, 3)
        physical = self.head(readout + self.memory_projection(memory)).squeeze(-1)
        side = visible if target == 'visible' else 1 - visible
        return physical.gather(-1, side[:, :, None]).squeeze(-1)


def load_records(target, window):
    records = torch.load(ROOT / 'dataset.pt', weights_only=False)
    stats = json.loads((ROOT / 'protocol.json').read_text())['normalization'][target]['voc']
    for record in records:
        count = len(record['context'])
        if window:
            gas = np.load(ROOT / 'gas' / (record['record']['view_id'] + '.npz'))
            start = gas['starts'][:, [3, 10, 20, 60].index(window)]
            length = gas['ends'] - start
            slots = (start[:, None] + np.arange(window * 5 + 1)).clip(max=len(gas['gas']) - 1)
            values = (gas['gas'][slots] - np.array(stats['mean'])) / np.array(stats['std'])
            values[np.arange(window * 5 + 1)[None] >= length[:, None]] = 0
            if window == 3:
                torch.testing.assert_close(torch.tensor(values, dtype=torch.float32), record[target]['voc'], atol=2e-6, rtol=1e-6)
            record[target]['voc'] = torch.tensor(values, dtype=torch.float32)
            record[target]['length'] = torch.tensor(length, dtype=torch.long)
        else:
            record[target]['voc'] = torch.zeros(count, 1, 11)
            record[target]['length'] = torch.ones(count, dtype=torch.long)
    return records


def evaluate(model, records, target, offset, device):
    model.eval()
    frames = []
    column = ['visible', 'hidden'].index(target)
    for record in records:
        valid = record['valid'][:, column].numpy()
        if not valid.any():
            continue
        prediction = model([record], target, device)[0].detach().cpu().numpy() + offset
        frame = record['frame'].loc[valid, ['food', 'run_id', 'view_id', 'time', 'episode', 'seconds_hidden']].copy()
        frame['target'] = record['target'][valid, column].numpy()
        frame['prediction'] = prediction[valid]
        frame['ae'] = abs(frame.prediction - frame.target)
        frame['se'] = (frame.prediction - frame.target) ** 2
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    groups = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean()
    return dict(mae=float(groups.ae.mean()), rmse=float(np.sqrt(groups.se.mean()))), frame


def causal_batch(records, view_ids, positions, mode, target):
    if mode == 'reset':
        parts = []
        for view, point in torch.stack([view_ids, positions], 1).tolist():
            record = records[view]
            part = {key: record[key][point:point + 1] for key in ['context', 'roles', 'visible_index']}
            part[target] = {key: value[point:point + 1] for key, value in record[target].items()}
            parts.append(part)
        return parts, torch.arange(len(parts)), torch.zeros(len(parts), dtype=torch.long)
    unique, inverse = torch.unique(view_ids, sorted=True, return_inverse=True)
    parts = []
    for view in unique.tolist():
        stop = int(positions[view_ids == view].max()) + 1
        record = records[view]
        part = {key: record[key][:stop] for key in ['context', 'roles', 'visible_index']}
        part[target] = {key: value[:stop] for key, value in record[target].items()}
        parts.append(part)
    return parts, inverse, positions
