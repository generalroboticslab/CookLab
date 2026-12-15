"""Matched paired-unit fits with validation selection and full round checkpoints."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from network import ROOT,DualNet,load_data,primary

job=json.loads(Path(sys.argv[1]).read_text());target=job['target'];task='food' if target=='food' else 'state'
folder=ROOT/'trials'/job['name'];folder.mkdir(exist_ok=True)
if (folder/'complete.json').exists():print('Already complete',job['name'],flush=True);sys.exit(0)
torch.set_num_threads(2);torch.manual_seed(job['seed']);np.random.seed(job['seed']);torch.use_deterministic_algorithms(True)
data={split:load_data(split,target,'cuda') for split in ['train','validation']}
outputs=len(json.loads((ROOT/'food_protocol.json').read_text())['foods']) if task=='food' else 1
model=DualNet(job['method'],outputs,data['train']['audio'].shape[-1]).cuda()
model.eval();rows=slice(0,8)
args=[data['train'][k][rows].clone() for k in ['rgb','audio','voc','length']]
expected=model(*args)
changed=args[2].clone();changed[torch.arange(16,device='cuda')[None,None,:]>=args[3][:,:,None]]=1000
assert torch.isfinite(expected).all()
torch.testing.assert_close(expected,model(args[0],args[1],changed,args[3]))
if job['method']!='joint':
    inactive=1 if job['method']=='unit1' else 0
    args[0][:,inactive]=1000;args[1][:,inactive]=1000;args[2][:,inactive]=1000
    torch.testing.assert_close(expected,model(*args))
print('Forward/padding/inactive-unit checks passed',job['name'],flush=True)
torch.manual_seed(job['seed']);np.random.seed(job['seed'])
model=DualNet(job['method'],outputs,data['train']['audio'].shape[-1]).cuda()
optimizer=torch.optim.AdamW(model.parameters(),lr=job['rate'],weight_decay=.0001)
state=dict(best=float('inf'),best_epoch=-1,next_epoch=0);history=[]
if (folder/'resume.pt').exists():
    checkpoint=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer']);state=checkpoint['state'];history=checkpoint['history']
    torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng']);np.random.set_state(checkpoint['numpy_rng'])
    print('Resumed epoch',state['next_epoch'],flush=True)
heartbeat=time.monotonic()
for epoch in range(state['next_epoch'],200):
    model.train();indices=torch.multinomial(data['train']['weights'],16384,replacement=True).cuda();losses=[]
    for rows in indices.split(128):
        optimizer.zero_grad(set_to_none=True)
        output=model(*[data['train'][k][rows] for k in ['rgb','audio','voc','length']])
        if task=='food':loss=torch.nn.functional.cross_entropy(output,data['train']['target'][rows])
        else:
            error=torch.nn.functional.smooth_l1_loss(output+data['train']['offset'],data['train']['target'][rows],reduction='none')
            confidence=data['train']['confidence'][rows];loss=(error*confidence).sum()/confidence.sum()
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();losses.append(loss.item())
        if time.monotonic()-heartbeat>20:
            print(job['name'],'epoch',epoch,'batches',len(losses),'/128','loss',np.mean(losses),flush=True);heartbeat=time.monotonic()
    torch.set_grad_enabled(False);metrics,frame=primary.evaluate(model,data['validation'],task);torch.set_grad_enabled(True)
    score=-metrics['macro_f1'] if task=='food' else metrics['mae']
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)),**metrics))
    if score<state['best']:
        state.update(best=score,best_epoch=epoch);torch.save(model.state_dict(),folder/'model.tmp');(folder/'model.tmp').replace(folder/'model.pt')
        frame.to_csv(folder/'validation_predictions.csv',index=False)
        (folder/'validation.json').write_text(json.dumps(dict(job=job,epoch=epoch,parameters=sum(p.numel() for p in model.parameters()),**metrics),indent=2)+'\n')
    state['next_epoch']=epoch+1
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),state=state,history=history,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state()),folder/'resume.tmp')
    (folder/'resume.tmp').replace(folder/'resume.pt');pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    print(job['name'],'epoch',epoch,'validation',metrics,'best',state['best_epoch'],flush=True);heartbeat=time.monotonic()
    if epoch-state['best_epoch']>=12:break
(folder/'complete.json').write_text(json.dumps(dict(status='complete',job=job,**state,completed_unix=time.time()),indent=2)+'\n')
print('Fit complete',job['name'],flush=True)
