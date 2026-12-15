"""Original random target-window loss with full causal history backpropagation."""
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
from model import MemoryNet, load_records, evaluate, causal_batch

ROOT = Path(__file__).resolve().parent
mode, window, target, seed = sys.argv[1:]
window = int(window)
seed = int(seed)
protocol = json.loads((ROOT / 'protocol.json').read_text())
verification = json.loads((ROOT / 'verification.json').read_text())
assert verification['status'] == 'passed'
for name, digest in verification['code_hashes'].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
assert mode in protocol['modes'] and target in protocol['targets']
assert hashlib.sha256((ROOT / 'dataset.pt').read_bytes()).hexdigest() == protocol['dataset_sha256']
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
records = load_records(target, window)
column = ['visible', 'hidden'].index(target)
data = {split: [r for r in records if r['record']['split'] == split and r['valid'][:, column].any()]
        for split in ['train', 'validation', 'test']}
bank_path = ROOT / f'sampling_{target}_s{seed}.pt'
assert hashlib.sha256(bank_path.read_bytes()).hexdigest() == protocol['sampling_hashes'][f'{target}_s{seed}']
bank = torch.load(bank_path, weights_only=False)
endpoints = bank['endpoints']
truth = torch.cat([r['target'][r['valid'][:, column], column] for r in data['train']]).cuda()
confidence = torch.cat([r['confidence'][r['valid'][:, column], column] for r in data['train']]).cuda()
offset = protocol['normalization'][target]['target']['mean'][0]
trials = ROOT / 'trials'
trials.mkdir(exist_ok=True)
completed = []
for rate in protocol['rates']:
    folder = trials / f'{mode}_g{window}_{target}_lr{rate}_s{seed}'
    if (folder / 'complete.json').exists():
        completed.append(json.loads((folder / 'complete.json').read_text()))
        continue
    assert not folder.exists(), 'Inspect incomplete/existing trials before restarting.'
    folder.mkdir()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MemoryNet(mode, window, offset).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.0001)
    best, best_epoch = float('inf'), -1
    history = []
    started, heartbeat = time.time(), time.monotonic()
    print(f'{mode}/gas{window}/{target}/s{seed} lr={rate}; 16384 balanced targets/round; batch128; full prefix replay', flush=True)
    for epoch in range(protocol['maximum_epochs']):
        torch.set_grad_enabled(True)
        model.train()
        losses, observations = [], 0
        for batch_number, selected in enumerate(bank['draws'][epoch].split(128)):
            views, points = endpoints[selected].unbind(1)
            parts, local_views, local_times = causal_batch(data['train'], views, points, mode, target)
            optimizer.zero_grad(set_to_none=True)
            physical = model(parts, target, 'cuda')
            prediction = physical[local_views.cuda(), local_times.cuda()] + offset
            selected = selected.cuda()
            errors = torch.nn.functional.smooth_l1_loss(prediction, truth[selected], beta=1, reduction='none')
            loss = (errors * confidence[selected]).sum() / confidence[selected].sum()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            observations += sum(len(part['context']) for part in parts)
            if time.monotonic() - heartbeat >= 20:
                print(f'round={epoch} batch={batch_number + 1}/128 loss={np.mean(losses):.5f} replayed={observations}', flush=True)
                heartbeat = time.monotonic()
        torch.set_grad_enabled(False)
        metrics, frame = evaluate(model, data['validation'], target, offset, 'cuda')
        history.append(dict(round=epoch, loss=float(np.mean(losses)), targets=16384, replayed=observations, **metrics))
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        if metrics['mae'] < best:
            best, best_epoch = metrics['mae'], epoch
            torch.save(model.state_dict(), folder / 'model.pt')
            frame.to_csv(folder / 'validation_predictions.csv', index=False)
        print(f'round={epoch} validation={metrics} best_round={best_epoch}', flush=True)
        heartbeat = time.monotonic()
        if epoch - best_epoch >= protocol['patience']:
            break
    result = dict(mode=mode, window=window, target=target, seed=seed, rate=rate, folder=str(folder), best_score=best,
                  best_epoch=best_epoch, last_epoch=epoch, started=started, completed=time.time(),
                  parameters=sum(p.numel() for p in model.parameters()), sampling_sha256=protocol['sampling_hashes'][f'{target}_s{seed}'])
    (folder / 'complete.json').write_text(json.dumps(result, indent=2))
    completed.append(result)
    del model, optimizer
    torch.cuda.empty_cache()
selected = min(completed, key=lambda result: result['best_score'])
destination = ROOT / 'selected' / f'{mode}_g{window}_{target}_s{seed}'
destination.mkdir(parents=True)
(destination / 'selection.json').write_text(json.dumps(selected, indent=2))
model = MemoryNet(mode, window, offset).cuda()
model.load_state_dict(torch.load(Path(selected['folder']) / 'model.pt', weights_only=True))
torch.set_grad_enabled(False)
metrics, frame = evaluate(model, data['test'], target, offset, 'cuda')
frame.to_csv(destination / 'test_predictions.csv', index=False)
(destination / 'test.json').write_text(json.dumps(dict(mode=mode, window=window, target=target, seed=seed, **metrics), indent=2))
print(f'LOCKED TEST {mode}/gas{window}/{target}/s{seed}: {metrics}', flush=True)
