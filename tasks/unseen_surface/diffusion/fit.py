"""Standard epsilon-MSE LoRA fitting; validation noise schedule fixed in advance."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
SPATIAL=ROOT.parents[2]/'tasks/unseen_surface/spatial'
sys.path[:0]=[str(ROOT/'dependencies'),str(SPATIAL/'dependencies')]
import numpy as np
import pandas as pd
import torch
from model import PretrainedGenerator

spec=json.loads(Path(sys.argv[1]).read_text()); output=ROOT/'trials'/spec['name'];output.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2);torch.manual_seed(spec['seed']);torch.cuda.manual_seed_all(spec['seed'])
source=ROOT.parents[2]/'tasks/unseen_surface/training/dataset.pt'
assert json.loads((SPATIAL/'representation_gate.json').read_text())['passed']
data=torch.load(source,map_location='cpu',weights_only=False)
spatial=torch.load(SPATIAL/'spatial_latents.pt',map_location='cuda',weights_only=True)
latents=(spatial['target']*spatial['scale']+spatial['mean'])*.18215
visible=(spatial['input']*spatial['scale']+spatial['mean'])*.18215 if spec['input']!='AO' else None
features={}
if spec['input'] in ['V','VAO']:features['rgb']=data['rgb'].cuda()
if spec['input'] in ['AO','VAO']:features.update(audio=data['audio'].cuda(),gas=data['gas'].cuda())
model=PretrainedGenerator(spec['input']).cuda(); trainable=[p for p in model.parameters() if p.requires_grad]
optimizer=torch.optim.AdamW(trainable,lr=spec['lr'],weight_decay=.0001)
assert all(p.dtype==torch.float32 for p in trainable)
train=torch.tensor([i for i,s in enumerate(data['split']) if s=='train'],device='cuda')
validation=torch.tensor([i for i,s in enumerate(data['split']) if s=='validation'],device='cuda')
weights=data['weight'].cuda();history=[];best=float('inf');stale=0;begun=time.time()
for epoch in range(200):
    model.train();torch.set_grad_enabled(True);losses=[]
    order=train[torch.randperm(len(train),device='cuda')]
    for start in range(0,len(order),32):
        batch=order[start:start+32];optimizer.zero_grad(set_to_none=True)
        for offset in range(0,len(batch),4):
            ids=batch[offset:offset+4];noise=torch.randn_like(latents[ids]);steps=torch.randint(0,1000,(len(ids),),device='cuda')
            noisy=model.scheduler.add_noise(latents[ids],noise,steps)
            prediction=model(noisy,steps,{k:v[ids] for k,v in features.items()},visible[ids] if visible is not None else None)
            objective=(prediction-noise).square().mean((1,2,3));loss=(objective*weights[ids]).sum()/len(batch)
            assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach())*len(batch))
        torch.nn.utils.clip_grad_norm_(trainable,5);optimizer.step()
        print(f"{spec['name']} epoch{epoch+1} train{min(start+32,len(train))}/{len(train)}",flush=True)
    model.eval();torch.set_grad_enabled(False);scores=[]
    rng=torch.Generator(device='cuda').manual_seed(90177)
    for start in range(0,len(validation),8):
        ids=validation[start:start+8];noise=torch.randn(latents[ids].shape,generator=rng,device='cuda');values=[]
        for step in [100,350,600,850]:
            steps=torch.full((len(ids),),step,device='cuda',dtype=torch.long)
            noisy=model.scheduler.add_noise(latents[ids],noise,steps)
            prediction=model(noisy,steps,{k:v[ids] for k,v in features.items()},visible[ids] if visible is not None else None)
            values.append((prediction-noise).square().mean((1,2,3)))
        scores.append(torch.stack(values).mean(0))
        print(f"{spec['name']} epoch{epoch+1} validation{min(start+8,len(validation))}/{len(validation)}",flush=True)
    metric=float((torch.cat(scores)*weights[validation]).sum()/weights[validation].sum());assert np.isfinite(metric)
    if metric<best-1e-7:
        best=metric;stale=0
        state={name:p.detach().cpu() for name,p in model.named_parameters() if p.requires_grad}
        torch.save(dict(spec=spec,trainable=state,epoch=epoch+1,score=best,
            dataset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            latent_sha256=hashlib.sha256((SPATIAL/'spatial_latents.pt').read_bytes()).hexdigest(),
            assets_sha256=hashlib.sha256((ROOT/'assets.json').read_bytes()).hexdigest()),output/'best.pt')
    else:stale+=1
    row=dict(epoch=epoch+1,train_noise_MSE=float(sum(losses)/len(train)),validation_noise_MSE=metric,best=best,stale=stale,elapsed_seconds=time.time()-begun)
    history.append(row);pd.DataFrame(history).to_csv(output/'history.csv',index=False)
    (output/'progress.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(dict(trial=spec['name'],**row)),flush=True)
    if stale>=12:break
(output/'result.json').write_text(json.dumps(dict(spec=spec,epochs=len(history),best_score=best,
    checkpoint_sha256=hashlib.sha256((output/'best.pt').read_bytes()).hexdigest(),trainable_parameters=sum(p.numel() for p in trainable),
    selection='fixed validation epsilon MSE',elapsed_seconds=time.time()-begun,test_accessed=False),indent=2)+'\n')
print('Training complete '+spec['name'],flush=True)
