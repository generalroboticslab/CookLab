"""One fixed-budget fit or locked test, with training and validation heartbeat."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from network import WindowNet, load_data, evaluate

ROOT = Path(__file__).resolve().parent
job = json.loads(Path(sys.argv[1]).read_text())
torch.set_num_threads(2)
torch.manual_seed(job['seed']); np.random.seed(job['seed'])
torch.use_deterministic_algorithms(True)
folder = ROOT/'trials'/job['name']
if job['stage'] == 'test':
    torch.set_grad_enabled(False)
    assert hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest() == job['checkpoint_sha256']
    data = load_data(job['mode'], job['window'], job['target'], 'test', 'cuda')
    model = WindowNet(job['mode'], data['features']['audio'].shape[-1]).cuda()
    model.load_state_dict(torch.load(folder/'model.pt', weights_only=True))
    metrics, frame = evaluate(model, data)
    frame.to_csv(folder/'test_predictions.csv', index=False)
    (folder/'test.json').write_text(json.dumps(dict(job=job, **metrics), indent=2)+'\n')
    print('Verified checkpoint test '+job['name']+' '+str(metrics), flush=True)
    sys.exit(0)

data = {split: load_data(job['mode'], job['window'], job['target'], split, 'cuda') for split in ['train', 'validation']}
model = WindowNet(job['mode'], data['train']['features']['audio'].shape[-1]).cuda()
rows = torch.arange(8, device='cuda')
output = model({key: value[rows] for key, value in data['train']['features'].items()}, data['train']['length'][rows])
loss = output.square().mean()
loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
model.eval()
if 'O' in job['mode']:
    features = {key: value[rows].clone() for key, value in data['train']['features'].items()}
    output = model(features, data['train']['length'][rows])
    features['sensor'][torch.arange(features['sensor'].shape[1], device='cuda')[None, :] >= data['train']['length'][rows, None]] = 1000
    torch.testing.assert_close(output, model(features, data['train']['length'][rows]))
print('Real-data forward/backward and padding checks passed', flush=True)
del model, output, loss
torch.manual_seed(job['seed']); np.random.seed(job['seed'])
model = WindowNet(job['mode'], data['train']['features']['audio'].shape[-1]).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=job['rate'], weight_decay=.0001)
folder.mkdir(exist_ok=False)
history = []
state = dict(best=float('inf'), epoch=-1, last_update=time.monotonic(), started_unix=time.time())
for epoch in range(job['epochs']):
    model.train()
    indices = torch.multinomial(data['train']['weights'], 16384, replacement=True).cuda()
    losses = []
    for rows in indices.split(128):
        optimizer.zero_grad(set_to_none=True)
        output = model({key: value[rows] for key, value in data['train']['features'].items()}, data['train']['length'][rows])
        loss = (torch.nn.functional.smooth_l1_loss(output, (data['train']['target'][rows]-data['train']['offset'])/data['train']['scale'], beta=1., reduction='none')*
                data['train']['confidence'][rows]).sum()/data['train']['confidence'][rows].sum()
        assert torch.isfinite(loss)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step(); losses.append(loss.item())
        if time.monotonic()-state['last_update'] > 20:
            print(f'round={epoch} batches={len(losses)}/128 loss={np.mean(losses):.5f}', flush=True)
            state['last_update'] = time.monotonic()
    torch.set_grad_enabled(False)
    metrics, frame = evaluate(model, data['validation'])
    torch.set_grad_enabled(True)
    history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), **metrics))
    pd.DataFrame(history).to_csv(folder/'history.csv', index=False)
    if metrics['mae'] < state['best']:
        state.update(best=metrics['mae'], epoch=epoch)
        torch.save(model.state_dict(), folder/'model.pt')
        frame.to_csv(folder/'validation_predictions.csv', index=False)
        (folder/'validation.json').write_text(json.dumps(dict(job=job, epoch=epoch,
            parameters=sum(p.numel() for p in model.parameters()), **metrics), indent=2)+'\n')
    print(f'round={epoch} val={metrics} best_round={state["epoch"]}', flush=True)
    state['last_update'] = time.monotonic()
    if epoch-state['epoch'] >= 12:
        break
state.update(last_epoch=epoch, completed_unix=time.time(), smoke_passed=True)
(folder/'complete.json').write_text(json.dumps(state, indent=2)+'\n')
print('Completed '+job['name'], flush=True)
