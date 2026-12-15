"""Full-cohort and inter-flip interval results; no manuscript or PDF edits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2] / 'tasks/perception/reference'
protocol = json.loads((ROOT / 'protocol.json').read_text())
counts = pd.read_csv(ROOT / 'cohort_counts.csv')
files = sorted((ROOT / 'selected').glob('*/test.json'))
comparison_files = sorted((ROOT.parents[2] / 'tasks/surface_memory/history/selected').glob('*/test.json'))
frames = []
comparison_files += sorted((ROOT.parents[2] / 'tasks/surface_memory/recent/selected').glob('*/test.json'))
for path in files + comparison_files:
    result = json.loads(path.read_text())
    frame = pd.read_csv(path.with_name('test_predictions.csv'))
    frame['mode'], frame['seed'] = result['mode'], result['seed']
    frames.append(frame)
metrics = []
record_errors = []
age_rows = []
if frames:
    metadata = pd.concat([pd.read_csv(path) for path in (ROOT / 'sequences').glob('*.csv')], ignore_index=True)
    metadata = metadata[metadata.split == 'test'].copy()
    metadata['time_key'] = metadata.time.round(6)
    assert not metadata.duplicated(['run_id', 'view_id', 'time_key']).any()
    jobs = json.loads((SOURCE / 'selection_lock.json').read_text())['jobs']
    for job in jobs:
        if job['mode'] != 'VAO' or job['target'] not in ['visible', 'hidden']:
            continue
        old = pd.read_csv(SOURCE / 'trials' / job['name'] / 'test_predictions.csv')
        old['time_key'] = old.time.round(6)
        joined = old[['run_id', 'view_id', 'time_key', 'prediction', 'target']].merge(metadata,
            on=['run_id', 'view_id', 'time_key'], validate='one_to_one')
        assert len(joined) == len(old)
        np.testing.assert_allclose(joined.target, joined[job['target'] + '_target'], rtol=0, atol=1e-5)
        joined['mode'], joined['seed'], joined['task'] = 'paper_VAO', job['seed'], job['target']
        joined['ae'] = abs(joined.prediction - joined.target)
        joined['se'] = (joined.prediction - joined.target) ** 2
        frames.append(joined)
    predictions = pd.concat(frames, ignore_index=True)
    for (mode, seed, task), part in predictions.groupby(['mode', 'seed', 'task']):
        for scope in ['all_windows', 'hidden_intervals']:
            if scope == 'hidden_intervals' and task != 'hidden':
                continue
            selected = part if scope == 'all_windows' else part[part.episode >= 0]
            if scope == 'all_windows':
                recording = selected.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean()
            else:
                recording = selected.groupby(['food', 'run_id', 'episode', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id', 'episode']).mean().groupby(['food', 'run_id']).mean()
            balanced = recording.groupby('food').mean().mean()
            metrics.append(dict(mode=mode, seed=int(seed), task=task, scope=scope, MAE=float(balanced.ae),
                RMSE=float(np.sqrt(balanced.se)), recordings=selected.run_id.nunique(), windows=len(selected)))
            part_record = recording.reset_index()
            part_record['mode'], part_record['seed'], part_record['task'], part_record['scope'] = mode, seed, task, scope
            record_errors.append(part_record)
        if task == 'hidden':
            selected = part[part.episode >= 0].copy()
            selected['age_bin'] = pd.cut(selected.seconds_hidden, [-1e-9, 10, 30, 60, np.inf], right=False,
                                         labels=['0-10s', '10-30s', '30-60s', '60s+'])
            for age, group in selected.groupby('age_bin', observed=True):
                value = group.groupby(['food', 'run_id', 'episode', 'view_id']).ae.mean().groupby(['food', 'run_id', 'episode']).mean().groupby(['food', 'run_id']).mean().groupby('food').mean().mean()
                age_rows.append(dict(mode=mode, seed=int(seed), age=str(age), MAE=float(value), windows=len(group), recordings=group.run_id.nunique()))
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(ROOT / 'metrics_by_seed.csv', index=False)
    pd.DataFrame(age_rows).to_csv(ROOT / 'hidden_age_by_seed.csv', index=False)
    records = pd.concat(record_errors, ignore_index=True)
    records.to_csv(ROOT / 'recording_errors.csv', index=False)
    summary = metrics.groupby(['mode', 'task', 'scope']).agg(MAE=('MAE', 'mean'), SD=('MAE', 'std'),
        RMSE=('RMSE', 'mean'), seeds=('seed', 'nunique'), recordings=('recordings', 'first'), windows=('windows', 'first')).reset_index()
    summary.to_csv(ROOT / 'summary.csv', index=False)
    gains = []
    rng = np.random.default_rng(76112)
    for baseline, candidate in [('recent_pred', 'residual_pred'), ('recent_gt', 'residual_gt'), ('surface', 'residual_pred'), ('surface_gt', 'residual_gt')]:
        for task, scope in [('visible', 'all_windows'), ('hidden', 'all_windows'), ('hidden', 'hidden_intervals')]:
            subset = records[(records.task == task) & (records.scope == scope)]
            left, right = subset[subset['mode'] == baseline], subset[subset['mode'] == candidate]
            if left.seed.nunique() != 3 or right.seed.nunique() != 3:
                continue
            paired = left.merge(right, on=['seed', 'food', 'run_id', 'task', 'scope'], validate='one_to_one', suffixes=('_base', '_new'))
            assert len(paired) == len(left) == len(right)
            paired['gain'] = paired.ae_base - paired.ae_new
            grouped = paired.groupby(['food', 'run_id']).gain.mean()
            draws = []
            for food, group in grouped.groupby(level='food'):
                values = group.to_numpy()
                draws.append(values[rng.integers(0, len(values), (5000, len(values)))].mean(1))
            bounds = np.quantile(np.stack(draws).mean(0), [.025, .975])
            gains.append(dict(baseline=baseline, candidate=candidate, task=task, scope=scope,
                MAE_gain=float(grouped.groupby('food').mean().mean()), lower=float(bounds[0]), upper=float(bounds[1])))
    pd.DataFrame(gains).to_csv(ROOT / 'paired_gains.csv', index=False)
    stage = predictions[(predictions['mode'] == 'surface_gt') & (predictions.task == 'hidden') & (predictions.episode >= 0)]
    stage[['run_id', 'view_id', 'time', 'seed', 'stage_available', 'last_observed_stage', 'stage_age_seconds']].to_csv(ROOT / 'stage_input_coverage.csv', index=False)
