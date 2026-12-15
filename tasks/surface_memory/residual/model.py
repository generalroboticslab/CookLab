"""Comparable reset/shared/surface memory models and matched state scoring."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class HistoryModel(nn.Module):
    def __init__(self, mode, feature_width, hidden_width=64):
        super().__init__()
        assert mode in ['residual_pred', 'residual_gt']
        self.encoder = nn.Sequential(nn.Linear(feature_width, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, hidden_width))
        self.context = nn.Linear(6, hidden_width)
        self.role = nn.Linear(3, hidden_width, bias=False)
        self.initial = nn.Linear(387, hidden_width)
        self.age = nn.Linear(4, hidden_width)
        self.memory = nn.GRU(hidden_width, hidden_width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_width, 32), nn.ReLU(), nn.Linear(32, 1))

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, context, roles, stages):
        batch, length = features.shape[:2]
        role = self.role(roles)
        tokens = (self.encoder(features) + self.context(context))[:, :, None, :] + role
        anchor_features = torch.cat([stages[:, :, :, 3:387], stages[:, :, :, [0, 2, 388]]], -1)
        anchor_embedding = torch.tanh(self.initial(anchor_features))
        tokens = tokens + anchor_embedding
        tokens = tokens + self.age(stages[:, :, :, [1, 2, 387, 388]])
        tokens = tokens.permute(0, 2, 1, 3).reshape(batch * 2 * length, -1)
        anchors = stages.permute(0, 2, 1, 3).reshape(batch * 2 * length, -1)
        # Split each physical surface into independent visibility/hidden episodes.
        ids = stages[:, :, :, 389].permute(0, 2, 1).reshape(batch * 2, length)
        changes = torch.ones_like(ids, dtype=torch.bool)
        changes[:, 1:] = ids[:, 1:] != ids[:, :-1]
        starts = changes.flatten().nonzero().flatten()
        ends = torch.cat([starts[1:], starts.new_tensor([len(tokens)])])
        lengths = ends - starts
        offsets = torch.arange(int(lengths.max()), device=features.device)
        indices = starts[:, None] + offsets[None, :]
        indices = indices.clamp(max=len(tokens)-1)
        sequences = tokens[indices]
        initial = torch.tanh(self.initial(torch.cat([anchors[starts, 3:387], anchors[starts][:, [0, 2, 388]]], -1)))
        packed = nn.utils.rnn.pack_padded_sequence(sequences, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.memory(packed, initial.unsqueeze(0))
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        valid = offsets[None, :] < lengths[:, None]
        memory = torch.zeros_like(tokens).index_copy(0, indices[valid], output[valid])
        memory = memory.reshape(batch, 2, length, -1).permute(0, 2, 1, 3)
        correction = self.head(memory + role + anchor_embedding).squeeze(-1)
        return stages[:, :, :, 0] * 6 * stages[:, :, :, 2] + correction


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
