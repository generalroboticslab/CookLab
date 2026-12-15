"""Check metric identities, recording balance, model padding and invalid submissions."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import torch

paths = {'root': Path(__file__).resolve().parents[1], 'temporary': Path(tempfile.mkdtemp(prefix='cooklab-check-'))}
sys.path.insert(0, str(paths['root']))
from dataset import load_features
from evaluation import score_predictions
from models.fusion import AudioFusionNet

frame = pd.DataFrame({'run_id': [f'r{key}' for key in range(9)], 'view_id': [f'v{key}' for key in range(9)],
    'food': [f'f{key}' for key in range(9)], 'time': np.zeros(9), 'target': np.arange(9), 'prediction': np.arange(9)})
frame.loc[0, 'prediction'] = 1
stats = score_predictions(frame, 'food')
np.testing.assert_allclose([stats['accuracy'], stats['macro_f1']], [8 / 9, 23 / 27], atol=1e-12, rtol=0)
records = pd.concat([frame.iloc[[0]].assign(time=key) for key in range(1, 31)], ignore_index=True)
stats = score_predictions(pd.concat([frame, records], ignore_index=True), 'food')
np.testing.assert_allclose([stats['accuracy'], stats['macro_f1']], [8 / 9, 23 / 27], atol=1e-12, rtol=0)
records = frame.iloc[[0]].assign(view_id='second_view', prediction=0)
stats = score_predictions(pd.concat([frame, records], ignore_index=True), 'food')
np.testing.assert_allclose([stats['accuracy'], stats['macro_f1']], [17 / 18, 127 / 135], atol=1e-12, rtol=0)
frame = pd.DataFrame({'run_id': ['a1', 'a1', 'a2', 'b1'], 'view_id': ['a1v1', 'a1v2', 'a2v1', 'b1v1'],
    'food': ['a', 'a', 'a', 'b'], 'time': np.zeros(4), 'target': np.zeros(4),
    'prediction': [0., 2., 3., 6.], 'confidence': [0.001, 1., 1., 0.001]})
stats = score_predictions(frame, 'visible')
np.testing.assert_allclose([stats['mae'], stats['rmse']], [4., np.sqrt(20.75)], atol=1e-12, rtol=0)

torch.set_num_threads(2)
torch.manual_seed(0)
data = load_features(paths['root'] / 'data/example', 'train', 'visible')
model = AudioFusionNet('VAO', 1, data['audio'].shape[1])
model.eval()
records = data['voc'][:8].clone()
records[torch.arange(16)[None, :] >= data['length'][:8, None]] = 1000
output = model(data['rgb'][:8], data['audio'][:8], data['voc'][:8], data['length'][:8])
torch.testing.assert_close(output, model(data['rgb'][:8], data['audio'][:8], records, data['length'][:8]))
loss = torch.nn.functional.smooth_l1_loss(output + data['offset'], data['target'][:8])
loss.backward()
assert all(torch.isfinite(entry.grad).all() for entry in model.parameters() if entry.grad is not None)

frame = pd.read_csv(paths['root'] / 'data/ground_truth/food.csv', float_precision='round_trip').groupby('food').head(1)
frame['prediction'] = frame.target
for key in ['valid', 'duplicate', 'unknown', 'changed_truth', 'invalid_split']:
    records = frame.copy()
    if key == 'duplicate':
        records = pd.concat([records, records.iloc[[0]]], ignore_index=True)
    elif key == 'unknown':
        records.loc[records.index[0], 'run_id'] = 'unknown_recording'
    elif key == 'invalid_split':
        records['split'] = 'train'
    elif key == 'changed_truth':
        records.loc[records.index[0], 'target'] = 100
    paths['input'] = paths['temporary'] / (key + '.csv')
    records.to_csv(paths['input'], index=False)
    stats = subprocess.run([sys.executable, str(paths['root'] / 'evaluate.py'), '--predictions', str(paths['input']),
        '--target', 'food', '--output', str(paths['temporary'] / key)], capture_output=True, text=True)
    assert (stats.returncode == 0) == (key == 'valid'), (key, stats.stdout, stats.stderr)

paths['bad_data'] = paths['temporary'] / 'bad_data'
paths['bad_data'].mkdir()
records = json.loads((paths['root'] / 'data/example/manifest.json').read_text())
records['records'][-1]['split'] = 'train'
(paths['bad_data'] / 'manifest.json').write_text(json.dumps(records))
for entry in list((paths['root'] / 'data/example').glob('*.npz')) + [paths['root'] / 'data/example/normalization.json']:
    (paths['bad_data'] / entry.name).symlink_to(entry)
stats = subprocess.run([sys.executable, str(paths['root'] / 'train.py'), '--data', str(paths['bad_data']),
    '--target', 'food', '--seed', '0', '--epochs', '1', '--output', str(paths['temporary'] / 'invalid_training')], capture_output=True, text=True)
assert stats.returncode != 0 and 'protocol' in stats.stderr, stats.stderr

records = json.loads((paths['root'] / 'data/example/manifest.json').read_text())
entry = next(record for record in records['records'] if record['split'] == 'test')
paths['feature'] = paths['bad_data'] / entry['path']
arrays = np.load(paths['feature'], allow_pickle=False)
changed = dict(arrays)
arrays.close()
changed['visible'][np.isfinite(changed['visible'])] = 6 - changed['visible'][np.isfinite(changed['visible'])]
paths['feature'].unlink()
np.savez_compressed(paths['feature'], **changed)
entry['sha256'] = hashlib.sha256(paths['feature'].read_bytes()).hexdigest()
(paths['bad_data'] / 'manifest.json').write_text(json.dumps(records))
paths['run'] = paths['temporary'] / 'invalid_test_labels'
stats = subprocess.run([sys.executable, str(paths['root'] / 'train.py'), '--data', str(paths['bad_data']),
    '--target', 'visible', '--seed', '0', '--epochs', '1', '--output', str(paths['run'])], capture_output=True, text=True)
assert stats.returncode != 0 and 'Test labels differ from official targets' in stats.stderr, stats.stderr
assert not (paths['run'] / 'test_metrics.json').exists()
print('Passed: analytic metrics, recording/view balance, masked padding, finite gradients, submission validation, '
    'split-leakage rejection and official test-label checks.', flush=True)
