"""One controlled model fit; validation picks checkpoints, test is locked."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import GasAE,Predictor,load_data,evaluate

ROOT=Path(__file__).resolve().parent
job=json.loads(Path(sys.argv[1]).read_text())
torch.set_num_threads(2);torch.manual_seed(job['seed']);np.random.seed(job['seed']);torch.use_deterministic_algorithms(True)
folder=ROOT/'trials'/job['name'];method=job['method']
if job['stage']=='test':
    torch.set_grad_enabled(False)
    assert hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()==job['checkpoint_sha256']
    data=load_data('test','cuda')
    model=GasAE().cuda() if method=='ae' else Predictor(job['mode'],method,data['audio'].shape[-1],job['teacher']).cuda()
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    metric,frame=evaluate(model,data);frame.to_csv(folder/'test_predictions.csv',index=False)
    (folder/'test.json').write_text(json.dumps(dict(job=job,**metric),indent=2)+'\n')
    print('Test complete '+job['name']+' '+str(metric),flush=True);sys.exit(0)

data={split:load_data(split,'cuda') for split in ['train','validation']}
model=GasAE().cuda() if method=='ae' else Predictor(job['mode'],method,data['train']['audio'].shape[-1],job['teacher']).cuda()
if method=='fine':
    decoder_ids={id(p) for p in model.teacher.decoder.parameters()}
    parameters=[dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in decoder_ids]),dict(params=model.teacher.decoder.parameters(),lr=job['rate']*.1)]
else:parameters=[p for p in model.parameters() if p.requires_grad]
optimizer=torch.optim.AdamW(parameters,lr=job['rate'],weight_decay=.0001)
folder.mkdir(exist_ok=False);history=[];best=float('inf');best_epoch=-1;heartbeat=time.monotonic()
for epoch in range(200):
    model.train();losses=[]
    indices=torch.multinomial(data['train']['weights'],16384,replacement=True).cuda()
    for rows in indices.split(128):
        optimizer.zero_grad(set_to_none=True)
        truth=data['train']['target'][rows]
        features={key:data['train'][key][rows] for key in ['rgb','audio']}
        if method=='ae':loss=torch.nn.functional.smooth_l1_loss(model(truth),truth)
        elif method=='diffusion':
            step=torch.randint(0,64,(len(rows),),device='cuda');alpha=model.alpha[step,None]
            noise=torch.randn_like(truth);noisy=alpha.sqrt()*truth+(1-alpha).sqrt()*noise
            velocity,_=model(features,noisy,step)
            loss=torch.nn.functional.mse_loss(velocity,alpha.sqrt()*noise-(1-alpha).sqrt()*truth)
        else:
            prediction,latent=model(features)
            loss=torch.nn.functional.smooth_l1_loss(prediction,truth)
            if method in ['latent','fine']:
                encoded=model.teacher.encoder(truth).detach()
                loss=loss+torch.nn.functional.mse_loss(latent,(encoded-model.latent_mean)/model.latent_std)
                if method=='fine':loss=loss+.1*torch.nn.functional.smooth_l1_loss(model.teacher.decoder(encoded),truth)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);optimizer.step();losses.append(loss.item())
        if time.monotonic()-heartbeat>20:
            print(f'round={epoch} batch={len(losses)}/128 loss={np.mean(losses):.5f}',flush=True);heartbeat=time.monotonic()
    torch.set_grad_enabled(False);metrics,frame=evaluate(model,data['validation']);torch.set_grad_enabled(True)
    history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),**metrics));pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    if metrics['mae']<best:
        best,best_epoch=metrics['mae'],epoch
        torch.save(model.state_dict(),folder/'model.pt');frame.to_csv(folder/'validation_predictions.csv',index=False)
        (folder/'validation.json').write_text(json.dumps(dict(job=job,epoch=epoch,**metrics),indent=2)+'\n')
    print(f'round={epoch} validation={metrics} best_round={best_epoch}',flush=True);heartbeat=time.monotonic()
    if epoch-best_epoch>=12:break
if method=='ae':
    torch.set_grad_enabled(False);model.load_state_dict(torch.load(folder/'model.pt',weights_only=True));model.eval()
    latent=model.encoder(data['train']['target']);weights=data['train']['weights'].cuda()[:,None]
    mean=(latent*weights).sum(0);std=((latent-mean).square()*weights).sum(0).sqrt();assert (std>1e-6).all()
    torch.save(dict(model={key:value.cpu() for key,value in model.state_dict().items()},latent_mean=mean.cpu(),latent_std=std.cpu()),folder/'teacher.pt')
(folder/'complete.json').write_text(json.dumps(dict(best_epoch=best_epoch,last_epoch=epoch,validation_mae=best,completed_unix=time.time()),indent=2)+'\n')
print('Fit completed '+job['name'],flush=True)
