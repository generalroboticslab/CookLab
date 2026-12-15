"""Train a primary-task baseline on portable primary-task frozen features."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
import pandas as pd
import torch
from dataset import load_features
from evaluation import align_test_targets, predict_features
from models.fusion import AudioFusionNet

args = argparse.ArgumentParser(description=__doc__)
args.add_argument('--data', type=Path, required=True, help='Portable feature bundle directory.')
args.add_argument('--output', type=Path, required=True, help='New run directory; existing outputs are not overwritten.')
args.add_argument('--target', choices=['food', 'visible', 'hidden'], required=True, help='Primary prediction target.')
args.add_argument('--seed', type=int, required=True, help='Nonnegative training replay seed.')
args.add_argument('--epochs', type=int, required=True, help='Maximum balanced passes, 1-200; patience is 12.')
args.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
args.add_argument('--recipe', choices=['reference', 'paper'], default='reference',
    help='Reference uses an available-data-sized pass; paper uses 16,384 draws per round.')
args = args.parse_args()
assert 0 < args.epochs <= 200 and args.seed >= 0
assert not args.output.exists(), 'Choose a new output directory; recorded runs are never overwritten.'
if args.device == 'cuda':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
paths = {'data': args.data.resolve(), 'output': args.output.resolve()}
data = {split: load_features(paths['data'], split, args.target) for split in ['train', 'validation']}
assert set(data['train']['frame'].run_id).isdisjoint(data['validation']['frame'].run_id)
for split in data:
    data[split].update({key: value.to(args.device) for key, value in data[split].items()
                       if isinstance(value, torch.Tensor)})
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
paths['output'].mkdir(parents=True)
state = {'selected_score': float('inf'), 'selected_rate': None, 'selected_epoch': None}
history = []
for rate in [0.001, 0.0003]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = AudioFusionNet('VAO', 9 if args.target == 'food' else 1, data['train']['audio'].shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.0001)
    state.update(best=float('inf'), best_epoch=-1)
    for epoch in range(args.epochs):
        model.train()
        indices = torch.multinomial(data['train']['weights'].cpu(), 16384 if args.recipe == 'paper' else max(128, len(data['train']['target'])), replacement=True).to(args.device)
        state['losses'] = []
        for batch in indices.split(128):
            optimizer.zero_grad(set_to_none=True)
            output = model(data['train']['rgb'][batch], data['train']['audio'][batch],
                data['train']['voc'][batch], data['train']['length'][batch])
            if args.target == 'food':
                loss = torch.nn.functional.cross_entropy(output, data['train']['target'][batch])
            else:
                output = output + data['train']['offset']
                loss = (torch.nn.functional.smooth_l1_loss(output, data['train']['target'][batch],
                    beta=1., reduction='none') * data['train']['confidence'][batch]).sum() / data['train']['confidence'][batch].sum()
            assert torch.isfinite(loss)
            loss.backward()
            assert all(torch.isfinite(entry.grad).all() for entry in model.parameters() if entry.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            state['losses'].append(float(loss.detach()))
        stats, frame = predict_features(model, data['validation'], args.target)
        score = -stats['macro_f1'] if args.target == 'food' else stats['mae']
        history.append({'rate': rate, 'epoch': epoch + 1, 'train_loss': float(np.mean(state['losses'])), **stats})
        pd.DataFrame(history).to_csv(paths['output'] / 'history.csv', index=False)
        if score < state['best']:
            state.update(best=score, best_epoch=epoch + 1)
            torch.save({'state_dict': model.state_dict(), 'target': args.target, 'mode': 'VAO',
                'audio_width': data['train']['audio'].shape[1], 'offset': data['train']['offset'],
                'seed': args.seed, 'rate': rate, 'epoch': epoch + 1,
                'manifest_sha256': hashlib.sha256((paths['data'] / 'manifest.json').read_bytes()).hexdigest()},
                paths['output'] / f'candidate_{rate}.pt')
            frame.to_csv(paths['output'] / f'validation_{rate}.csv', index=False)
        print(f'{args.device.upper()} {args.target} rate={rate} epoch={epoch + 1}/{args.epochs} loss={history[-1]["train_loss"]:.5f} '
            f'validation_score={score:.5f} best_epoch={state["best_epoch"]}', flush=True)
        if epoch + 1 - state['best_epoch'] >= 12:
            break
    if state['best'] < state['selected_score']:
        state.update(selected_score=state['best'], selected_rate=rate, selected_epoch=state['best_epoch'])
assert state['selected_rate'] is not None
paths['selected'] = paths['output'] / f'candidate_{state["selected_rate"]}.pt'
spec = torch.load(paths['selected'], map_location='cpu', weights_only=True)
model = AudioFusionNet(spec['mode'], 9 if args.target == 'food' else 1, spec['audio_width']).to(args.device)
model.load_state_dict(spec['state_dict'])
assert spec['offset'] == data['train']['offset']
assert spec['manifest_sha256'] == hashlib.sha256((paths['data'] / 'manifest.json').read_bytes()).hexdigest()
torch.save(spec, paths['output'] / 'model.pt')
(paths['output'] / 'validation_predictions.csv').write_bytes((paths['output'] / f'validation_{state["selected_rate"]}.csv').read_bytes())
data['test'] = load_features(paths['data'], 'test', args.target)
data['test'].update({key: value.to(args.device) for key, value in data['test'].items()
                     if isinstance(value, torch.Tensor)})
assert set(data['test']['frame'].run_id).isdisjoint(set(data['train']['frame'].run_id) | set(data['validation']['frame'].run_id))
data['test']['frame'], state['coverage'] = align_test_targets(data['test']['frame'], pd.read_csv(
    Path(__file__).resolve().parent / f'data/ground_truth/{args.target}.csv', float_precision='round_trip'))
stats, frame = predict_features(model, data['test'], args.target)
stats['coverage'] = state['coverage']
frame.to_csv(paths['output'] / 'test_predictions.csv', index=False)
(paths['output'] / 'test_metrics.json').write_text(json.dumps(stats, indent=2) + '\n')
spec = {'target': args.target, 'seed': args.seed, 'device': args.device, 'recipe': args.recipe, 'mode': 'VAO',
    'rate_candidates': [0.001, 0.0003], 'selected_rate': state['selected_rate'],
    'selected_epoch': state['selected_epoch'], 'validation_selection_score': state['selected_score'],
    'maximum_epochs': args.epochs, 'patience': 12, 'selection_uses_test': False,
    'sampling': 'Food/run/view-balanced replacement draws.',
    'draws_per_round': 16384 if args.recipe == 'paper' else max(128, len(data['train']['target'])),
    'scope': json.loads((paths['data'] / 'manifest.json').read_text())['scope'],
    'feature_manifest_sha256': hashlib.sha256((paths['data'] / 'manifest.json').read_bytes()).hexdigest(),
    'test_metrics': stats}
(paths['output'] / 'run.json').write_text(json.dumps(spec, indent=2) + '\n')
print('Selected model and held-out predictions saved: ' + str(paths['output']), flush=True)
