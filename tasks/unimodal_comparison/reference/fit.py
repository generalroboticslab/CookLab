"""One architecture/task fit or locked test evaluation, with frequent progress."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import load_data, evaluate
from model import Baseline

ROOT = Path(__file__).resolve().parent
job = json.loads(Path(sys.argv[1]).read_text())
torch.set_num_threads(2)
torch.manual_seed(job['seed']); np.random.seed(job['seed'])
torch.use_deterministic_algorithms(True)
target = job['target']
folder = ROOT/'trials'/job['name']
if job['stage'] == 'test':
    torch.set_grad_enabled(False)
    assert hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest() == job['checkpoint_sha256']
    assert job in json.loads((ROOT/'selection_lock.json').read_text())['jobs']
    for path,sha in json.loads((folder/'source_lock.json').read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    data = load_data(job['architecture'], target, 'test', 'cuda')
    model = Baseline(job['architecture'],9 if target=='food' else 1,data['values'].shape[-1]).cuda()
    model.load_state_dict(torch.load(folder/'model.pt', weights_only=True))
    metrics, frame = evaluate(model, data, target)
    frame.to_csv(folder/'test_predictions.csv', index=False)
    (folder/'test.tmp').write_text(json.dumps(dict(job=job, **metrics), indent=2)+'\n')
    (folder/'test.tmp').replace(folder/'test.json')
    print('Locked test complete: '+job['name']+' '+str(metrics), flush=True)
    sys.exit(0)

print('Loading '+job['name'], flush=True)
data = {split: load_data(job['architecture'], target, split, 'cuda') for split in ['train', 'validation']}
model = Baseline(job['architecture'],9 if target=='food' else 1,data['train']['values'].shape[-1]).cuda()
rows = torch.arange(8, device='cuda')
output = model(data['train']['values'][rows], data['train']['length'][rows])
loss = output.square().mean()
loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(value.grad).all() for value in model.parameters() if value.grad is not None)
model.eval()
output = model(data['train']['values'][rows], data['train']['length'][rows])
assert output.shape == ((8, 9) if target == 'food' else (8,))
if job['architecture'].startswith('voc_'):
    values = data['train']['values'][rows].clone()
    values[torch.arange(16, device='cuda')[None, :] >= data['train']['length'][rows, None]] = 1000
    torch.testing.assert_close(output, model(values, data['train']['length'][rows]))
print('Real-data forward/backward and applicable padding checks passed.', flush=True)
del model, output, loss
torch.manual_seed(job['seed']); np.random.seed(job['seed'])
model = Baseline(job['architecture'],9 if target=='food' else 1,data['train']['values'].shape[-1]).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=job['rate'], weight_decay=.0001)
folder.mkdir(exist_ok=False)
protocol_files=[ROOT/('food_protocol.json' if target=='food' else 'state_protocol.json'),ROOT/('food_normalization.json' if target=='food' else 'state_normalization.json')]
(folder/'source_lock.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protocol_files},indent=2)+'\n')
state = dict(best=float('inf'), epoch=-1, last_update=time.monotonic(), started_unix=time.time())
history = []
for epoch in range(job['epochs']):
    model.train()
    indices = torch.multinomial(data['train']['weights'], 16384, replacement=True).cuda()
    values = []
    for rows in indices.split(128):
        optimizer.zero_grad(set_to_none=True)
        output = model(data['train']['values'][rows], data['train']['length'][rows])
        if target == 'food':
            loss = torch.nn.functional.cross_entropy(output, data['train']['target'][rows])
        else:
            output = output+data['train']['offset']
            loss = (torch.nn.functional.smooth_l1_loss(output, data['train']['target'][rows], beta=1., reduction='none')*
                    data['train']['confidence'][rows]).sum()/data['train']['confidence'][rows].sum()
        assert torch.isfinite(loss)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step(); values.append(loss.item())
        if time.monotonic()-state['last_update'] > 20:
            print(f'epoch={epoch} batches={len(values)}/128 loss={np.mean(values):.5f}', flush=True)
            state['last_update'] = time.monotonic()
    torch.set_grad_enabled(False)
    metrics, frame = evaluate(model, data['validation'], target)
    torch.set_grad_enabled(True)
    history.append(dict(epoch=epoch, train_loss=float(np.mean(values)), **metrics))
    pd.DataFrame(history).to_csv(folder/'history.csv', index=False)
    score = -metrics['macro_f1'] if target == 'food' else metrics['mae']
    if score < state['best']:
        state.update(best=score, epoch=epoch)
        torch.save(model.state_dict(), folder/'model.pt')
        frame.to_csv(folder/'validation_predictions.csv', index=False)
        (folder/'validation.json').write_text(json.dumps(dict(job=job, epoch=epoch,
            parameters=sum(value.numel() for value in model.parameters()), **metrics), indent=2)+'\n')
    print(f'epoch={epoch} val={metrics} best_epoch={state["epoch"]}', flush=True)
    state['last_update'] = time.monotonic()
    if epoch-state['epoch'] >= 12:
        break
state.update(last_epoch=epoch, started_from_scratch=True, smoke_passed=True, completed_unix=time.time())
(folder/'complete.json').write_text(json.dumps(state, indent=2)+'\n')
print('Completed '+job['name'], flush=True)
