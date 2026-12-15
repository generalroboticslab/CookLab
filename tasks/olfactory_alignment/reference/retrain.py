"""Matched aligned/shuffled Gas retraining with validation-only model selection."""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
TRAINED = ROOT.parents[2] / 'tasks/perception/reference'
target = sys.argv[1]
assert target in ['food', 'visible', 'hidden']
task = 'food' if target == 'food' else 'state'
spec = importlib.util.spec_from_file_location('primary_retrain', TRAINED / 'network.py')
network = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network)
network.ROOT = ROOT
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(0.2)
torch.use_deterministic_algorithms(True)
output = ROOT / 'retraining' / target
output.mkdir(parents=True, exist_ok=True)
started = time.time()
print(f'Starting {target} retraining on {torch.cuda.get_device_name()}', flush=True)
data = {}
sources = {}
banks = {}
audit = []
splits = {}

for split, number in [('train', 200), ('validation', 5), ('test', 20)]:
    torch.set_grad_enabled(False)
    full = network.load_data(task, split, target, 'cuda')
    frame = full['frame'].reset_index(drop=True)
    splits[split] = set(frame.run_id)
    events = {}
    for run, rows in frame.groupby('run_id', sort=True):
        tables = [part.set_index('time') for _, part in rows.reset_index().groupby('view_id', sort=True)]
        if len(tables) != 2:
            print(f'{target}/{split}: exclude {run} from matched controls; only one valid view', flush=True)
            continue
        common = np.intersect1d(tables[0].index, tables[1].index)
        if not len(common):
            print(f'{target}/{split}: exclude {run}; no paired target timestamps', flush=True)
            continue
        events[run] = dict(food=rows.food.iloc[0], times=common,
            indices=np.stack([part.loc[common, 'index'].to_numpy() for part in tables], 1))
    records = []
    for run, event in events.items():
        donors = [key for key, value in events.items() if key != run and value['food'] == event['food']]
        stamps = event['times']
        lower = np.searchsorted(stamps, stamps - 60, side='right')
        upper = np.searchsorted(stamps, stamps + 60, side='left')
        valid = np.flatnonzero(lower + len(stamps) - upper > 0)
        if donors and len(valid):
            records.append(dict(run=run, positions=valid, lower=lower[valid], upper=upper[valid], donors=donors))
    selected = np.concatenate([events[record['run']]['indices'][record['positions']].reshape(-1) for record in records])
    sources[split] = dict(voc=full['voc'], length=full['length'])
    data[split] = {key: full[key][selected] for key in ['rgb', 'audio', 'voc', 'length', 'target', 'confidence']}
    sample = data[split]
    sample['offset'] = full['offset']
    sample['frame'] = frame.iloc[selected].reset_index(drop=True)
    rows = sample['frame']
    weights = 1 / rows.view_id.map(rows.groupby('view_id').size()) / rows.run_id.map(rows.groupby('run_id').view_id.nunique())
    if split == 'train' or task == 'state':
        weights /= rows.food.map(rows.groupby('food').run_id.nunique())
    sample['weights'] = torch.tensor((weights / weights.sum()).to_numpy(), dtype=torch.float32)
    sample['frame'].to_csv(output / f'{split}_recipients.csv', index=False)
    metadata = dict(food=frame.food.to_numpy(), run=frame.run_id.to_numpy(),
        hub=frame.view_id.str.rsplit('_', n=1).str[-1].to_numpy(), time=frame.time.to_numpy())
    banks[split] = {'aligned': selected[None, :].astype(np.int32)}
    random = np.random.default_rng({'train': 1711000, 'validation': 2711000, 'test': 3711000}[split])
    banks[split].update({key: np.empty((number, len(selected)), dtype=np.int32) for key in ['within_run', 'cross_run_same_food']})
    for mapping in range(number):
        within = []
        across = []
        for record in records:
            event = events[record['run']]
            size = len(record['positions'])
            draw = random.integers(record['lower'] + len(event['times']) - record['upper'])
            donor_position = np.where(draw < record['lower'], draw, record['upper'] + draw - record['lower'])
            within.extend(event['indices'][donor_position].reshape(-1))
            donor_run = random.integers(len(record['donors']), size=size)
            indices = np.empty((size, 2), dtype=np.int32)
            for number_run, run in enumerate(record['donors']):
                mask = donor_run == number_run
                indices[mask] = events[run]['indices'][random.integers(len(events[run]['times']), size=mask.sum())]
            across.extend(indices.reshape(-1))
        for condition, indices in [('within_run', within), ('cross_run_same_food', across)]:
            indices = np.asarray(indices, dtype=np.int32)
            assert np.array_equal(metadata['food'][indices], metadata['food'][selected])
            assert np.array_equal(metadata['hub'][indices], metadata['hub'][selected])
            if condition == 'within_run':
                assert np.array_equal(metadata['run'][indices], metadata['run'][selected])
                assert (abs(metadata['time'][indices] - metadata['time'][selected]) >= 60 - 1e-9).all()
            else:
                assert (metadata['run'][indices] != metadata['run'][selected]).all()
            banks[split][condition][mapping] = indices
        if mapping % 20 == 0:
            print(f'{target}/{split}: donor maps {mapping + 1}/{number}', flush=True)
    frame[['run_id', 'view_id', 'food', 'time']].to_csv(output / f'{split}_donor_index.csv', index=False)
    np.savez_compressed(output / f'{split}_donor_maps.npz', **banks[split])
    audit.append(dict(split=split, original_runs=frame.run_id.nunique(), matched_runs=rows.run_id.nunique(),
                      original_windows=len(frame), matched_windows=len(rows), maps=number))
    del full
assert not (splits['train'] & splits['validation'] or splits['train'] & splits['test'] or splits['validation'] & splits['test'])
(output / 'preflight.json').write_text(json.dumps(dict(status='passed', split_disjoint=True,
    donor_stage_matching=False, matched_all_conditions=True, counts=audit), indent=2))
print(f'{target}: matched donors and split audit passed. Starting 18 fits.', flush=True)
fits = []

for condition in ['aligned', 'within_run', 'cross_run_same_food']:
    for rate in [0.001, 0.0003]:
        for seed in [0, 1, 2]:
            name = f'{condition}_lr{rate}_s{seed}'
            folder = output / name
            if (folder / 'complete.json').exists():
                fits.append(json.loads((folder / 'complete.json').read_text()))
                print('Already complete: ' + target + '/' + name, flush=True)
                continue
            assert not folder.exists(), 'Incomplete fit requires explicit inspection before restart: ' + name
            folder.mkdir()
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = network.AudioFusionNet('VAO', 9 if task == 'food' else 1, data['train']['audio'].shape[1]).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.0001)
            best = float('inf')
            best_round = -1
            history = []
            heartbeat = time.monotonic()
            for epoch in range(200):
                torch.set_grad_enabled(True)
                model.train()
                mapping = torch.tensor(banks['train'][condition][0 if condition == 'aligned' else epoch], dtype=torch.long, device='cuda')
                draws = torch.multinomial(data['train']['weights'], 16384, replacement=True).cuda()
                losses = []
                for batch, rows in enumerate(draws.split(128)):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(data['train']['rgb'][rows], data['train']['audio'][rows], sources['train']['voc'][mapping[rows]], sources['train']['length'][mapping[rows]])
                    if task == 'food':
                        loss = torch.nn.functional.cross_entropy(prediction, data['train']['target'][rows])
                    else:
                        loss = (torch.nn.functional.smooth_l1_loss(prediction + data['train']['offset'], data['train']['target'][rows], beta=1., reduction='none') * data['train']['confidence'][rows]).sum() / data['train']['confidence'][rows].sum()
                    assert torch.isfinite(loss)
                    loss.backward()
                    assert epoch != 0 or batch != 0 or all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    losses.append(loss.item())
                    if time.monotonic() - heartbeat >= 20:
                        print(f'{target}/{name}: round={epoch} batch={batch + 1}/128 loss={np.mean(losses):.5f}', flush=True)
                        heartbeat = time.monotonic()
                torch.set_grad_enabled(False)
                validation = []
                for indices in banks['validation'][condition]:
                    data['validation']['voc'] = sources['validation']['voc'][indices]
                    data['validation']['length'] = sources['validation']['length'][indices]
                    if task == 'food':
                        sample = data['validation']
                        prediction = torch.cat([model(sample['rgb'][i:i+512], sample['audio'][i:i+512], sample['voc'][i:i+512], sample['length'][i:i+512]).argmax(1) for i in range(0, len(sample['target']), 512)]).cpu().numpy()
                        matrix = np.zeros((9, 9))
                        np.add.at(matrix, (sample['frame'].target.to_numpy(int), prediction), sample['weights'].numpy())
                        denominator = matrix.sum(0) + matrix.sum(1)
                        metrics = dict(accuracy=float(matrix.trace()), macro_f1=float(np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(9), where=denominator > 0).mean()))
                    else:
                        metrics, _ = network.evaluate(model, data['validation'], task)
                    validation.append(metrics)
                metrics = pd.DataFrame(validation).mean().to_dict()
                score = -metrics['macro_f1'] if task == 'food' else metrics['mae']
                assert np.isfinite(score)
                history.append(dict(round=epoch, loss=float(np.mean(losses)), **metrics))
                pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
                if score < best:
                    best = score
                    best_round = epoch
                    torch.save(model.state_dict(), folder / 'model.pt')
                    (folder / 'validation.json').write_text(json.dumps(dict(target=target, condition=condition,
                        rate=rate, seed=seed, best_round=best_round, score=float(best), **metrics), indent=2))
                (output / 'status.json').write_text(json.dumps(dict(status='training', target=target, fit=name,
                    round=epoch, best_round=best_round, complete_fits=len(fits), total_fits=18,
                    elapsed_seconds=time.time()-started), indent=2))
                print(f'{target}/{name}: round={epoch} validation={metrics} best={best_round}', flush=True)
                heartbeat = time.monotonic()
                if epoch - best_round >= 12:
                    break
            record = dict(target=target, condition=condition, rate=rate, seed=seed, name=name,
                          score=float(best), best_round=best_round, last_round=epoch,
                          checkpoint_sha256=hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest())
            (folder / 'complete.json').write_text(json.dumps(record, indent=2))
            fits.append(record)
            pd.DataFrame(fits).to_csv(output / 'validation_fits.csv', index=False)
            print(f'{target}: completed {len(fits)}/18 fits', flush=True)
            del model, optimizer
assert len(fits) == 18
table = pd.DataFrame(fits)
rates = table.groupby(['condition', 'rate']).score.agg(['mean', 'count']).reset_index()
assert rates['count'].eq(3).all()
selection = rates.loc[rates.groupby('condition')['mean'].idxmin()]
selection.to_csv(output / 'validation_selection.csv', index=False)
locked = table.merge(selection[['condition', 'rate']], on=['condition', 'rate']).to_dict('records')
(output / 'selection_lock.json').write_text(json.dumps(dict(selected_using='three-seed validation mean only', jobs=locked), indent=2))
results = []
for job in locked:
    folder = output / job['name']
    assert hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest() == job['checkpoint_sha256']
    model = network.AudioFusionNet('VAO', 9 if task == 'food' else 1, data['test']['audio'].shape[1]).cuda()
    model.load_state_dict(torch.load(folder / 'model.pt', weights_only=True, map_location='cuda'))
    for mapping, indices in enumerate(banks['test'][job['condition']]):
        data['test']['voc'] = sources['test']['voc'][indices]
        data['test']['length'] = sources['test']['length'][indices]
        if task == 'food':
            sample = data['test']
            probability = torch.cat([model(sample['rgb'][i:i+512], sample['audio'][i:i+512], sample['voc'][i:i+512], sample['length'][i:i+512]).softmax(1) for i in range(0, len(sample['target']), 512)]).cpu().numpy()
            predictions = sample['frame'].copy()
            predictions['prediction'] = probability.argmax(1)
            predictions['weight'] = sample['weights'].numpy()
            for column in range(9):
                predictions[f'p{column}'] = probability[:, column]
            matrix = np.zeros((9, 9))
            np.add.at(matrix, (predictions.target.to_numpy(int), predictions.prediction.to_numpy(int)), predictions.weight)
            denominator = matrix.sum(0) + matrix.sum(1)
            metrics = dict(accuracy=float(matrix.trace()), macro_f1=float(np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(9), where=denominator > 0).mean()))
        else:
            metrics, predictions = network.evaluate(model, data['test'], task)
        predictions.to_csv(folder / f'test_{mapping:02d}.csv', index=False)
        results.append(dict(target=target, condition=job['condition'], seed=job['seed'], mapping=mapping,
                            runs=data['test']['frame'].run_id.nunique(), windows=len(predictions), **metrics))
        pd.DataFrame(results).to_csv(output / 'test_metrics.csv', index=False)
        print(f'{target}/{job["name"]}: test map={mapping} {metrics}', flush=True)
    del model
(output / 'status.json').write_text(json.dumps(dict(status='complete', target=target, complete_fits=18,
    total_fits=18, test_evaluations=len(results), elapsed_seconds=time.time()-started), indent=2))
print(target + ': all matched retraining and locked evaluations complete.', flush=True)
