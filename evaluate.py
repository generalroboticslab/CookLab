"""Evaluate primary-task predictions against fixed official test targets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import re
import pandas as pd
from evaluation import align_test_targets, score_predictions

args = argparse.ArgumentParser(description=__doc__)
args.add_argument('--predictions', type=Path, required=True, help='One CSV or a directory of locked trial predictions.')
args.add_argument('--target', choices=['food', 'visible', 'hidden'], help='Required for one CSV; inferred from job names in directory mode.')
args.add_argument('--output', type=Path, required=True, help='New metrics directory.')
args = args.parse_args()
paths = {'root': Path(__file__).resolve().parent, 'input': args.predictions.resolve(), 'output': args.output.resolve()}
assert paths['input'].exists() and not paths['output'].exists(), 'Use an existing input and a new output directory.'
records = []
if paths['input'].is_file():
    assert args.target is not None, '--target is required for a single prediction CSV.'
    records = [{'path': paths['input'], 'target': args.target, 'family': 'submitted', 'mode': 'submitted', 'seed': None}]
else:
    assert args.target is None, 'Directory mode infers tasks from locked trial names.'
    for source in sorted(paths['input'].rglob('test_predictions.csv')):
        spec = re.fullmatch(r'(.+)_(food|visible|hidden)_lr[0-9.e-]+_s([0-9]+)', source.parent.name)
        assert spec is not None, 'Unrecognized locked trial name: ' + source.parent.name
        records.append({'path': source, 'target': spec[2], 'family': source.parents[2].name,
            'mode': spec[1], 'seed': int(spec[3])})
assert records, 'No test prediction CSVs found.'
data = {target: pd.read_csv(paths['root'] / f'data/ground_truth/{target}.csv', float_precision='round_trip')
    for target in sorted({entry['target'] for entry in records})}
checks = {'full_cohort_required': paths['input'].is_dir(), 'evaluations': []}
history = []
for key in range(0, len(records), 8):
    state = {'frames': [], 'jobs': records[key:key + 8]}
    for entry in state['jobs']:
        frame = pd.read_csv(entry['path'], float_precision='round_trip')
        assert 'prediction' in frame, 'A prediction column is required.'
        frame, entry['coverage'] = align_test_targets(frame, data[entry['target']])
        if checks['full_cohort_required']:
            assert entry['coverage'] == 'full', 'Directory scoring requires the full official cohort.'
        state['frames'].append(frame)
    state['pool'] = ThreadPoolExecutor(max_workers=4)
    stats = list(state['pool'].map(score_predictions, state['frames'], [entry['target'] for entry in state['jobs']]))
    state['pool'].shutdown()
    for entry, score in zip(state['jobs'], stats):
        history.append({key: entry[key] for key in ['family', 'mode', 'seed', 'target', 'coverage']} | score)
        checks['evaluations'].append({'source': str(entry['path'].relative_to(paths['input'])) if paths['input'].is_dir()
            else entry['path'].name, 'target': entry['target'], 'coverage': entry['coverage']})
    print(f'Scored {min(key + 8, len(records))}/{len(records)} predictions against official targets.', flush=True)
frame = pd.DataFrame(history)
assert not frame.duplicated(['family', 'mode', 'target', 'seed']).any(), 'Provide one locked model per seed.'
paths['output'].mkdir(parents=True)
frame.to_csv(paths['output'] / 'metrics_by_seed.csv', index=False)
records = []
for target in sorted(frame.target.unique()):
    for entry in ['accuracy', 'macro_f1'] if target == 'food' else ['mae', 'rmse']:
        data['summary'] = frame[frame.target.eq(target)].groupby(['family', 'mode', 'target'])[entry].agg(['mean', 'std', 'count']).reset_index()
        data['summary']['metric'] = entry
        if target == 'food':
            data['summary'][['mean', 'std']] *= 100
        records.append(data['summary'])
data['summary'] = pd.concat(records, ignore_index=True)
data['summary'].to_csv(paths['output'] / 'summary.csv', index=False)
checks['status'] = 'passed'
(paths['output'] / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n')
print(json.dumps({key: checks[key] for key in checks if key != 'evaluations'}, indent=2), flush=True)
