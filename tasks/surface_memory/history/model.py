"""Comparable reset/shared/surface memory models and matched state scoring."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class HistoryModel(nn.Module):
    def __init__(self, mode, feature_width, hidden_width=64):
        super().__init__()
        assert mode in ['reset', 'shared', 'surface', 'surface_gt']
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(feature_width, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, hidden_width))
        self.context = nn.Linear(6, hidden_width)
        self.role = nn.Linear(3, hidden_width, bias=False)
        self.memory = nn.GRU(hidden_width, hidden_width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_width, 32), nn.ReLU(), nn.Linear(32, 1))
        if mode == 'surface_gt':
            self.stage = nn.Linear(3, hidden_width, bias=False)

    def forward(self, features, context, roles, stages):
        batch, length = features.shape[:2]
        encoded = self.encoder(features) + self.context(context)
        role = self.role(roles)
        if self.mode == 'shared':
            memory = self.memory(encoded)[0][:, :, None, :].expand(-1, -1, 2, -1)
        else:
            tokens = encoded[:, :, None, :] + role
            if self.mode == 'reset':
                memory = self.memory(tokens.reshape(batch * length * 2, 1, -1))[0].reshape(batch, length, 2, -1)
            else:
                tokens = tokens.permute(0, 2, 1, 3).reshape(batch * 2, length, -1)
                memory = self.memory(tokens)[0].reshape(batch, 2, length, -1).permute(0, 2, 1, 3)
        readout = memory + role
        if self.mode == 'surface_gt':
            # Stage anchors never enter recurrence: no recently visible GT can bypass the pre-flip cutoff.
            readout = readout + self.stage(stages)
        return self.head(readout).squeeze(-1)


def batch_data(records, indices, device):
    """Right-pad complete recordings; no shuffled chunks or cross-recording memory."""
    chosen = [records[int(index)] for index in indices]
    keys = ['features', 'context', 'roles', 'stages', 'visible', 'target', 'valid', 'confidence', 'weight']
    batch = {key: pad_sequence([record[key] for record in chosen], batch_first=True).to(device) for key in keys}
    batch['lengths'] = [len(record['features']) for record in chosen]
    return batch


def evaluate(model, records, device, batch_views=8):
    """Return both task predictions, preserving exact benchmark endpoint identities."""
    model.eval()
    parts = []
    for start in range(0, len(records), batch_views):
        chosen = records[start:start + batch_views]
        batch = batch_data(records, range(start, min(start + batch_views, len(records))), device)
        physical = model(batch['features'], batch['context'], batch['roles'], batch['stages']).detach().cpu().numpy()
        for number, record in enumerate(chosen):
            indices = np.arange(len(record['features']))
            side = record['visible'].numpy()
            for column, task in enumerate(['visible', 'hidden']):
                valid = record['valid'][:, column].numpy()
                frame = record['frame'].loc[valid].copy()
                selected = side if column == 0 else 1 - side
                frame['task'] = task
                frame['target'] = record['target'][:, column].numpy()[valid]
                frame['prediction'] = physical[number, indices, selected][valid]
                stages = record['stages'].numpy()[indices, selected]
                frame['stage_available'] = stages[valid, 2] > 0
                frame['last_observed_stage'] = np.where(stages[valid, 2] > 0, stages[valid, 0] * 6, np.nan)
                frame['stage_age_seconds'] = np.where(stages[valid, 2] > 0, stages[valid, 1] * 60, np.nan)
                parts.append(frame)
    predictions = pd.concat(parts, ignore_index=True)
    assert np.isfinite(predictions.prediction).all()
    predictions['ae'] = abs(predictions.prediction - predictions.target)
    predictions['se'] = (predictions.prediction - predictions.target) ** 2
    metrics = {}
    for task, frame in predictions.groupby('task'):
        grouped = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean().mean()
        metrics[task + '_mae'] = float(grouped.ae)
        metrics[task + '_rmse'] = float(np.sqrt(grouped.se))
    metrics['selection_score'] = (metrics['visible_mae'] + metrics['hidden_mae']) / 2
    return metrics, predictions
