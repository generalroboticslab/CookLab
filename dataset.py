"""Portable frozen-feature input for the three primary CookLab tasks."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch


def load_features(directory, split, target):
    """Read verified feature bundles using fixed recording assignments and training statistics."""
    assert split in ['train', 'validation', 'test'] and target in ['food', 'visible', 'hidden']
    paths = {'data': Path(directory).resolve(), 'root': Path(__file__).resolve().parent}
    paths['manifest'] = paths['data'] / 'manifest.json'
    protocol = json.loads(paths['manifest'].read_text())
    assert protocol['schema_version'] == 1 and len(protocol['foods']) == 9
    assert len({entry['view_id'] for entry in protocol['records']}) == len(protocol['records'])
    assert all(len({entry['split'] for entry in protocol['records'] if entry['run_id'] == source['run_id']}) == 1
        for source in protocol['records'])
    assert hashlib.sha256((paths['data'] / 'normalization.json').read_bytes()).hexdigest() == protocol['normalization_sha256']
    stats = json.loads((paths['data'] / 'normalization.json').read_text())[target]
    protocol['assignments'] = pd.read_csv(paths['root'] / f'data/splits/{target}.csv').set_index('run_id')
    assert protocol['assignments'].index.is_unique
    data = {'parts': [], 'frames': []}
    for entry in protocol['records']:
        if entry['split'] != split:
            continue
        paths['file'] = Path(entry['path'])
        assert not paths['file'].is_absolute() and '..' not in paths['file'].parts
        paths['file'] = paths['data'] / paths['file']
        assert hashlib.sha256(paths['file'].read_bytes()).hexdigest() == entry['sha256'], paths['file']
        records = np.load(paths['file'], allow_pickle=False)
        assert set(['time', 'rgb', 'audio', 'voc', 'length', 'food', 'visible', 'hidden',
            'visible_confidence', 'hidden_confidence']) == set(records.files)
        assert records['rgb'].shape == (len(records['time']), 3, 384)
        assert records['audio'].shape == (len(records['time']), 768)
        assert records['voc'].shape == (len(records['time']), 16, 11)
        assert records['length'].shape == (len(records['time']),)
        assert np.all((records['length'] >= 1) & (records['length'] <= 16))
        assert np.isfinite(records['time']).all() and np.all(np.diff(records['time']) > 0)
        assert all(records[key].shape == records['time'].shape for key in ['food', 'visible', 'hidden',
            'visible_confidence', 'hidden_confidence'])
        assert np.all(records['food'] == protocol['foods'].index(entry['food']))
        mask = np.isfinite(records[target])
        if not mask.any():
            records.close()
            continue
        assert entry['run_id'] in protocol['assignments'].index
        assert protocol['assignments'].loc[entry['run_id'], 'split'] == split
        assert protocol['assignments'].loc[entry['run_id'], 'food'] == entry['food']
        data['parts'].append({key: records[key][mask] for key in ['rgb', 'audio', 'voc', 'length']})
        data['parts'][-1]['target'] = records[target][mask]
        data['parts'][-1]['confidence'] = np.ones(mask.sum()) if target == 'food' else records[target + '_confidence'][mask]
        frame = pd.DataFrame({key: entry[key] for key in ['run_id', 'view_id', 'food', 'split']}, index=np.arange(mask.sum()))
        frame['time'], frame['target'] = records['time'][mask], records[target][mask]
        frame['confidence'] = data['parts'][-1]['confidence']
        data['frames'].append(frame)
        records.close()
    assert data['parts'], f'No valid {split}/{target} observations in the feature bundle.'
    frame = pd.concat(data['frames'], ignore_index=True)
    data = {key: np.concatenate([entry[key] for entry in data['parts']]) for key in data['parts'][0]}
    assert not frame.duplicated(['run_id', 'view_id', 'time']).any()
    for key in ['voc', 'rgb']:
        assert (np.asarray(stats[key]['std']) > 0).all()
        data[key] = (data[key] - np.asarray(stats[key]['mean'])) / np.asarray(stats[key]['std'])
    data['audio'] = (data['audio'][:, stats['beats']['active']] - np.asarray(stats['beats']['mean'])) / np.asarray(stats['beats']['std'])
    data['voc'][np.arange(16)[None, :] >= data['length'][:, None]] = 0
    assert all(np.isfinite(data[key]).all() for key in data)
    assert ((data['confidence'] > 0) & (data['confidence'] <= 1)).all()
    if target != 'food':
        assert ((data['target'] >= 0) & (data['target'] <= 6)).all()
    data = {key: torch.tensor(entry, dtype=torch.long if key == 'length' or key == 'target' and target == 'food'
        else torch.float32) for key, entry in data.items()}
    stats['weights'] = 1 / frame.view_id.map(frame.groupby('view_id').size()) / frame.run_id.map(frame.groupby('run_id').view_id.nunique())
    if target != 'food' or split == 'train':
        stats['weights'] /= frame.food.map(frame.groupby('food').run_id.nunique())
    stats['weights'] /= stats['weights'].sum()
    data.update(frame=frame, weights=torch.tensor(stats['weights'].to_numpy(), dtype=torch.float32),
        offset=0. if target == 'food' else float(stats['target']['mean'][0]), foods=protocol['foods'])
    print(f'Loaded {split}/{target}: {len(frame)} windows, {frame.run_id.nunique()} recordings.', flush=True)
    return data
