"""Full-training-set passes, validation-only rate selection, one locked test per seed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import pandas as pd
import torch
from model import HistoryModel, batch_data, evaluate

ROOT = Path(__file__).resolve().parent
mode, seed = sys.argv[1], int(sys.argv[2])
protocol = json.loads((ROOT / 'protocol.json').read_text())
assert mode in protocol['modes'] and seed in protocol['seeds']
assert json.loads((ROOT / 'verification.json').read_text())['status'] == 'passed'
assert hashlib.sha256((ROOT / f'dataset_s{seed}.pt').read_bytes()).hexdigest() == protocol['data_sha256'][str(seed)]
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
device = 'cuda'
records = torch.load(ROOT / f'dataset_s{seed}.pt', map_location='cpu', weights_only=False)
data = {split: [r for r in records if r['record']['split'] == split] for split in ['train', 'validation', 'test']}
for record in records:
    record['stages'] = record['stages_' + mode.split('_')[1]]
expected = {r['record']['view_id'] for r in data['train']}
assert len({r['record']['run_id'] for r in data['train']}) == 198
mass = sum(float((r['weight'] * r['confidence']).sum()) for r in data['train'])
trials = ROOT / 'trials'
trials.mkdir(exist_ok=True)
completed = []
print(f'{mode}/s{seed}: {len(expected)} train views, 198 recordings; GPU {torch.cuda.get_device_name()}', flush=True)
for rate in protocol['rates']:
    folder = trials / f'{mode}_lr{rate}_s{seed}'
    if (folder / 'complete.json').exists():
        completed.append(json.loads((folder / 'complete.json').read_text()))
        continue
    assert not folder.exists(), 'Inspect incomplete trial before restarting: ' + str(folder)
    folder.mkdir()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HistoryModel(mode, protocol['feature_width'], protocol['hidden_width']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.0001)
    best, best_epoch = float('inf'), -1
    history = []
    started, heartbeat = time.time(), time.monotonic()
    for epoch in range(protocol['maximum_epochs']):
        torch.set_grad_enabled(True)
        model.train()
        order = torch.randperm(len(data['train']))
        seen, losses = set(), []
        for indices in order.split(protocol['batch_views']):
            batch = batch_data(data['train'], indices, device)
            optimizer.zero_grad(set_to_none=True)
            physical = model(batch['features'], batch['context'], batch['roles'], batch['stages'])
            role_index = torch.stack([batch['visible'], 1 - batch['visible']], -1)
            prediction = physical.gather(-1, role_index)
            errors = torch.nn.functional.smooth_l1_loss(prediction, batch['target'], beta=1, reduction='none')
            loss = (errors * batch['weight'] * batch['confidence']).sum() * len(data['train']) / (len(indices) * mass)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            seen.update(data['train'][int(index)]['record']['view_id'] for index in indices)
            losses.append(float(loss.detach()))
            if time.monotonic() - heartbeat >= 20:
                print(f'{mode}/s{seed}/lr{rate}: epoch {epoch}, views {len(seen)}/{len(expected)}, loss {np.mean(losses):.4f}', flush=True)
                heartbeat = time.monotonic()
        assert seen == expected, 'A full training pass omitted views.'
        torch.set_grad_enabled(False)
        metrics, frame = evaluate(model, data['validation'], device, protocol['batch_views'])
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), visited_views=len(seen), **metrics))
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        if metrics['selection_score'] < best:
            best, best_epoch = metrics['selection_score'], epoch
            torch.save(model.state_dict(), folder / 'model.pt')
            frame.to_csv(folder / 'validation_predictions.csv', index=False)
        print(f'{mode}/s{seed}/lr{rate}: epoch {epoch}, val {metrics}, best {best_epoch}', flush=True)
        heartbeat = time.monotonic()
        if epoch - best_epoch >= protocol['patience']:
            break
    result = dict(mode=mode, seed=seed, rate=rate, folder=str(folder), best_score=best, best_epoch=best_epoch,
        last_epoch=epoch, parameters=sum(p.numel() for p in model.parameters()), all_training_views_each_epoch=True,
        training_recordings=198, started=started, completed=time.time(),
        checkpoint_sha256=hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest())
    (folder / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')
    completed.append(result)
    del model, optimizer
    torch.cuda.empty_cache()
selected = min(completed, key=lambda result: result['best_score'])
destination = ROOT / 'selected' / f'{mode}_s{seed}'
destination.mkdir(parents=True, exist_ok=True)
(destination / 'selection.json').write_text(json.dumps(selected, indent=2) + '\n')
torch.set_grad_enabled(False)
model = HistoryModel(mode, protocol['feature_width'], protocol['hidden_width']).to(device)
model.load_state_dict(torch.load(Path(selected['folder']) / 'model.pt', map_location=device, weights_only=True))
metrics, predictions = evaluate(model, data['test'], device, protocol['batch_views'])
predictions.to_csv(destination / 'test_predictions.csv', index=False)
(destination / 'test.json').write_text(json.dumps(dict(mode=mode, seed=seed, **metrics), indent=2) + '\n')
print(f'LOCKED TEST COMPLETE {mode}/s{seed}: {metrics}', flush=True)
