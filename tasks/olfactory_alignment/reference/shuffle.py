"""Matched frozen-model controls; preserve complete Gas windows and paired views."""
import hashlib
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
TRAINED = ROOT.parents[2] / 'tasks/perception/reference'
spec = importlib.util.spec_from_file_location('primary_shuffle', TRAINED / 'network.py')
network = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network)
network.ROOT = ROOT
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.cuda.set_per_process_memory_fraction(0.2)
jobs = json.loads((TRAINED / 'selection_lock.json').read_text())['jobs']
(ROOT / 'shuffle_predictions').mkdir(exist_ok=True)
(ROOT / 'donor_maps').mkdir(exist_ok=True)
summary = []
checks = []
started = time.time()
print('Started frozen shuffle controls on ' + torch.cuda.get_device_name(), flush=True)

for target in ['food', 'visible', 'hidden']:
    task = 'food' if target == 'food' else 'state'
    data = network.load_data(task, 'test', target, 'cuda')
    frame = data['frame'].reset_index(drop=True)
    assert frame.run_id.nunique() == (23 if target == 'hidden' else 49)
    events = {}
    for run, rows in frame.groupby('run_id', sort=True):
        views = sorted(rows.view_id.unique())
        assert len(views) == 2
        tables = [part.set_index('time') for _, part in rows.reset_index().groupby('view_id', sort=True)]
        common = np.intersect1d(tables[0].index, tables[1].index)
        assert len(common) > 0
        events[run] = dict(food=rows.food.iloc[0], times=common,
                           indices=np.stack([part.loc[common, 'index'].to_numpy() for part in tables], 1))
    recipients = []
    for run, event in events.items():
        donors = [key for key, value in events.items() if key != run and value['food'] == event['food']]
        if not donors:
            continue
        for position, stamp in enumerate(event['times']):
            valid = np.flatnonzero(abs(event['times'] - stamp) >= 60)
            if len(valid):
                recipients.append((run, position, valid, donors))
    assert recipients
    selected = np.concatenate([events[run]['indices'][position] for run, position, _, _ in recipients])
    sample = {key: data[key][selected] for key in ['rgb', 'audio', 'voc', 'length', 'target']}
    sample['frame'] = frame.iloc[selected].reset_index(drop=True)
    sample['offset'] = data['offset']
    rows = sample['frame']
    weights = 1 / rows.view_id.map(rows.groupby('view_id').size()) / rows.run_id.map(rows.groupby('run_id').view_id.nunique())
    sample['weights'] = torch.tensor((weights / weights.sum()).to_numpy(), dtype=torch.float32)
    assert np.array_equal(sample['frame'].target.to_numpy(), sample['target'].cpu().numpy())
    mappings = []
    for mapping in range(20):
        random = np.random.default_rng(731000 + mapping)
        within = []
        across = []
        for run, position, valid, donors in recipients:
            within.extend(events[run]['indices'][random.choice(valid)])
            donor = random.choice(donors)
            across.extend(events[donor]['indices'][random.integers(len(events[donor]['times']))])
        mappings.append((np.asarray(within), np.asarray(across)))
        for condition, indices in zip(['within_run', 'cross_run_same_food'], mappings[-1]):
            donors = frame.iloc[indices].reset_index(drop=True)
            audit = rows[['run_id', 'view_id', 'food', 'time']].add_prefix('recipient_')
            audit = pd.concat([audit, donors[['run_id', 'view_id', 'food', 'time']].add_prefix('donor_')], axis=1)
            audit['target'] = rows.target
            assert (audit.recipient_food == audit.donor_food).all()
            if condition == 'within_run':
                assert (audit.recipient_run_id == audit.donor_run_id).all()
                assert (abs(audit.recipient_time - audit.donor_time) >= 60).all()
            else:
                assert (audit.recipient_run_id != audit.donor_run_id).all()
            audit.to_csv(ROOT / 'donor_maps' / f'{target}_{condition}_{mapping:02d}.csv', index=False)
    print(f'{target}: matched {len(rows)} windows, {rows.run_id.nunique()} runs; donor audit passed', flush=True)
    for job in [j for j in jobs if j['target'] == target and j['mode'] in ['VA', 'VAO']]:
        checkpoint = TRAINED / 'trials' / job['name'] / 'model.pt'
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == job['checkpoint_sha256']
        model = network.AudioFusionNet(job['mode'], 9 if target == 'food' else 1, data['audio'].shape[1]).cuda()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cuda'))
        original, predictions = network.evaluate(model, data, task)
        previous = TRAINED / 'trials' / job['name'] / 'test_predictions.csv'
        old = pd.read_csv(previous)
        merged = predictions.merge(old[['run_id', 'view_id', 'time', 'prediction']], on=['run_id', 'view_id', 'time'], suffixes=('', '_old'), validate='one_to_one')
        assert len(merged) == len(predictions) == len(old)
        np.testing.assert_allclose(merged.prediction, merged.prediction_old, atol=2e-5, rtol=2e-5)
        checks.append(dict(target=target, model=job['name'], original_metrics=original,
                           original_runs=frame.run_id.nunique(), matched_runs=rows.run_id.nunique(),
                           original_windows=len(frame), matched_windows=len(rows), checkpoint_sha256=job['checkpoint_sha256']))
        cases = [('aligned', -1, selected)]
        if job['mode'] == 'VAO':
            cases += [(condition, mapping, indices) for mapping, pair in enumerate(mappings)
                      for condition, indices in zip(['within_run', 'cross_run_same_food'], pair)]
        for condition, mapping, indices in cases:
            sample['voc'] = data['voc'][indices]
            sample['length'] = data['length'][indices]
            metrics, predictions = network.evaluate(model, sample, task)
            assert np.array_equal(predictions.target.to_numpy(), rows.target.to_numpy())
            name = f'{target}_{job["mode"]}_s{job["seed"]}_{condition}_{mapping:02d}'
            predictions.to_csv(ROOT / 'shuffle_predictions' / (name + '.csv'), index=False)
            summary.append(dict(target=target, mode=job['mode'], seed=job['seed'], condition=condition,
                                mapping=mapping, runs=rows.run_id.nunique(), windows=len(rows), **metrics))
            pd.DataFrame(summary).to_csv(ROOT / 'shuffle_metrics.csv', index=False)
            (ROOT / 'shuffle_status.json').write_text(json.dumps(dict(status='running', target=target,
                model=job['name'], condition=condition, mapping=mapping, evaluations=len(summary), elapsed_seconds=time.time()-started), indent=2))
            print(f'{target} {job["mode"]} seed={job["seed"]} {condition}/{mapping}: {metrics}', flush=True)
        del model
    del data, sample
    torch.cuda.empty_cache()
(ROOT / 'shuffle_verification.json').write_text(json.dumps(checks, indent=2))
(ROOT / 'shuffle_status.json').write_text(json.dumps(dict(status='complete', evaluations=len(summary), elapsed_seconds=time.time()-started), indent=2))
print('Frozen shuffles complete; all original predictions reproduced.', flush=True)
