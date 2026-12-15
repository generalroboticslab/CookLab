"""Aggregate selected seeds, paired gas gains, and error versus time since flip."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
protocol = json.loads((ROOT / 'protocol.json').read_text())
selected = sorted((ROOT / 'selected').glob('*/test.json'))
assert len(selected) == 90
frames = []
for path in selected:
    result = json.loads(path.read_text())
    frame = pd.read_csv(path.parent / 'test_predictions.csv')
    for key in ['mode', 'window', 'target', 'seed']:
        if key == 'target':
            frame['task'] = result[key]
        else:
            frame[key] = result[key]
    frames.append(frame)
all_predictions = pd.concat(frames, ignore_index=True)
keys = ['mode', 'window', 'task', 'seed']
identity = ['food', 'run_id', 'view_id', 'time']
for task, group in all_predictions.groupby('task'):
    reference = group[(group['mode'] == 'reset') & (group.window == 0) & (group.seed == 0)][identity].sort_values(identity).reset_index(drop=True)
    for _, part in group.groupby(keys):
        pd.testing.assert_frame_equal(reference, part[identity].sort_values(identity).reset_index(drop=True))
record_rows = []
for experiment, frame in all_predictions.groupby(keys):
    settings = dict(zip(keys, experiment))
    grouped = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().reset_index()
    record_rows.append(grouped.assign(scope='all', bin='all', **settings))
    if settings['task'] != 'hidden':
        continue
    intervals = frame[(frame.episode >= 0) & np.isfinite(frame.seconds_hidden) & (frame.seconds_hidden >= 0)].copy()
    grouped = intervals.groupby(['food', 'run_id', 'episode', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id', 'episode']).mean().groupby(['food', 'run_id']).mean().reset_index()
    record_rows.append(grouped.assign(scope='interflip', bin='all', **settings))
    intervals['bin'] = pd.cut(intervals.seconds_hidden, [0, 10, 20, 40, 60, 120, np.inf], right=False, labels=['0–10', '10–20', '20–40', '40–60', '60–120', '120+'])
    # Different bins can contain different episodes: report available and matched episodes separately.
    membership = intervals.groupby(['food', 'run_id', 'episode'], observed=True)['bin'].agg(lambda x: set(x.astype(str)))
    common = membership[membership.map(lambda x: {'0–10', '10–20', '20–40', '40–60', '60–120'}.issubset(x))].index
    for scope in ['time_available', 'time_matched']:
        subset = intervals if scope == 'time_available' else intervals.set_index(['food', 'run_id', 'episode']).loc[intervals.set_index(['food', 'run_id', 'episode']).index.isin(common)].reset_index()
        if scope == 'time_matched':
            subset = subset[subset['bin'] != '120+']
        for label, part in subset.groupby('bin', observed=True):
            grouped = part.groupby(['food', 'run_id', 'episode', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id', 'episode']).mean().groupby(['food', 'run_id']).mean().reset_index()
            record_rows.append(grouped.assign(scope=scope, bin=str(label), **settings))
record_errors = pd.concat(record_rows, ignore_index=True)
record_errors.to_csv(ROOT / 'record_errors.csv', index=False)
index = keys + ['scope', 'bin']
by_food = record_errors.groupby(index + ['food'])[['ae', 'se']].mean()
by_seed = by_food.groupby(index).mean().reset_index().rename(columns={'ae': 'mae', 'se': 'mse'})
by_seed['rmse'] = np.sqrt(by_seed.mse)
by_seed.to_csv(ROOT / 'metrics_by_seed.csv', index=False)
summary = by_seed.groupby(['mode', 'window', 'task', 'scope', 'bin'])[['mae', 'rmse']].agg(['mean', 'std']).reset_index()
summary.columns = ['_'.join(filter(None, key)) for key in summary.columns]
summary.to_csv(ROOT / 'metrics_summary.csv', index=False)
mean_record = record_errors.groupby(['mode', 'window', 'task', 'scope', 'bin', 'food', 'run_id'])[['ae', 'se']].mean().reset_index()
comparisons = []
for (mode, task, scope, label), group in mean_record.groupby(['mode', 'task', 'scope', 'bin']):
    reference = group[group.window == 0].set_index(['food', 'run_id']).ae
    for window in [3, 10, 20, 60]:
        actual = group[group.window == window].set_index(['food', 'run_id']).ae
        pd.testing.assert_index_equal(reference.index, actual.index)
        delta = (reference - actual).rename('gain').reset_index()
        rng = np.random.default_rng(20261114)
        draws = []
        for _, food in delta.groupby('food'):
            values = food.gain.to_numpy()
            draws.append(values[rng.integers(0, len(values), size=(5000, len(values)))].mean(1))
        bootstrap = np.stack(draws).mean(0)
        lo, hi = np.quantile(bootstrap, [.025, .975])
        comparisons.append(dict(mode=mode, task=task, scope=scope, bin=label, window=window,
            gas_mae_gain=float(delta.groupby('food').gain.mean().mean()), low=float(lo), high=float(hi), recordings=len(delta), foods=delta.food.nunique()))
gains = pd.DataFrame(comparisons)
gains.to_csv(ROOT / 'paired_gas_gains.csv', index=False)
