"""One seed/rate/input trial; validation-only selection, full eligible-pair passes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'dependencies'))
os.environ['TORCH_HOME'] = str(ROOT / 'models/torch')
import lpips
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL
from generator import SpatialGenerator

spec = json.loads(Path(sys.argv[1]).read_text()); output = ROOT / 'trials' / spec['name']
output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2); torch.manual_seed(spec['seed']); torch.cuda.manual_seed_all(spec['seed'])
assert json.loads((ROOT / 'representation_gate.json').read_text())['passed']
source = ROOT.parents[2] / 'tasks/unseen_surface/training/dataset.pt'
data = torch.load(source, map_location='cpu', weights_only=False)
spatial = torch.load(ROOT / 'spatial_latents.pt', map_location='cuda', weights_only=True)
parts = []
if spec['input'] in ['V', 'VAO']: parts.append(data['rgb'])
if spec['input'] in ['AO', 'VAO']: parts.extend([data['audio'], data['gas']])
conditions = torch.cat(parts, 1).cuda(); has_rgb = spec['input'] != 'AO'
assert conditions.shape[1] == {'V':1152, 'AO':790, 'VAO':1942}[spec['input']]
visible = spatial['input'] if has_rgb else torch.zeros_like(spatial['input'])
target = spatial['target']; mask = data['mask'].cuda().float()[:, None]
pixels = data['target_rgb'].cuda().float() / 255; weights = data['weight'].cuda()
vae = AutoencoderKL.from_pretrained(ROOT/'models/vae', local_files_only=True).cuda().eval().requires_grad_(False)
perceptual = lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
model = SpatialGenerator(conditions.shape[1], spec['method'], has_rgb).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=spec['lr'], weight_decay=.0001)
train = torch.tensor([i for i,s in enumerate(data['split']) if s == 'train'], device='cuda')
validation = torch.tensor([i for i,s in enumerate(data['split']) if s == 'validation'], device='cuda')
history = []; best = float('inf'); stale = 0; begun = time.time()
for epoch in range(200):
    model.train(); torch.set_grad_enabled(True); losses = []
    order = train[torch.randperm(len(train), device='cuda')]
    for start in range(0, len(order), 32):
        batch = order[start:start+32]; optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(batch), 8):
            ids = batch[offset:offset+8]
            noise = torch.randn_like(target[ids]); steps = torch.randint(0, 100, (len(ids),), device='cuda')
            predicted, velocity = model(conditions[ids], visible[ids], target[ids], noise, steps)
            image = (F.interpolate(vae.decode(predicted*spatial['scale']+spatial['mean']).sample, size=(128,128), mode='bicubic', align_corners=False) / 2 + .5).clamp(0,1)
            pan_l1 = ((image-pixels[ids]).abs()*mask[ids]).sum((1,2,3)) / (3*mask[ids].sum((1,2,3)))
            lp = perceptual(2*image-1, 2*pixels[ids]-1).flatten()
            if spec['method'] == 'spatial_unet':
                objective = pan_l1 + .1*lp + .1*(predicted-target[ids]).square().mean((1,2,3))
            else: objective = velocity + .1*pan_l1 + .05*lp
            loss = (objective*weights[ids]).sum()/len(batch); assert torch.isfinite(loss)
            loss.backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
    model.eval(); torch.set_grad_enabled(False)
    rng = torch.Generator(device='cuda').manual_seed(90177+spec['seed'])
    values = []; preview = None
    for start in range(0, len(validation), 32):
        ids = validation[start:start+32]; scores = []
        for sample in range(8 if spec['method'] == 'spatial_diffusion' else 1):
            noise = torch.randn(target[ids].shape, generator=rng, device='cuda')
            predicted, _ = model(conditions[ids], visible[ids], target[ids], noise, torch.zeros(len(ids), dtype=torch.long, device='cuda'), sample=True)
            image = (F.interpolate(vae.decode(predicted*spatial['scale']+spatial['mean']).sample, size=(128,128), mode='bicubic', align_corners=False) / 2 + .5).clamp(0,1)
            image = (image*255).round()/255
            mae = ((image-pixels[ids]).abs()*mask[ids]).sum((1,2,3))/(3*mask[ids].sum((1,2,3)))
            lp = perceptual(2*image-1, 2*pixels[ids]-1).flatten()
            scores.append(torch.stack([mae,lp],1))
            if preview is None: preview = (image[0]*255).byte().cpu().numpy()
        values.append(torch.stack(scores).mean(0))
        print(f"{spec['name']} epoch{epoch+1} validation {min(start+32,len(validation))}/{len(validation)}", flush=True)
    scores = torch.cat(values); average = (scores*weights[validation,None]).sum(0)/weights[validation].sum()
    metric = float(average[0]+.1*average[1]); improved = metric < best-1e-7
    if improved:
        best=metric; stale=0
        torch.save(dict(model=model.state_dict(), spec=spec, epoch=epoch+1, score=best,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), condition_sources=spec['input'],
            latent_sha256=hashlib.sha256((ROOT/'spatial_latents.pt').read_bytes()).hexdigest()), output/'best.pt')
        Image.fromarray(preview.transpose(1,2,0)).save(output/'validation_preview.png')
    else: stale += 1
    history.append(dict(epoch=epoch+1, train_loss=float(np.mean(losses)), validation_MAE=float(average[0]), validation_LPIPS=float(average[1]), selection_score=metric, best=best, elapsed_seconds=time.time()-begun))
    pd.DataFrame(history).to_csv(output/'history.csv', index=False)
    (output/'progress.json').write_text(json.dumps(history[-1], indent=2)+'\n')
    print(f"{spec['name']} epoch{epoch+1} loss{np.mean(losses):.5f} val{metric:.5f} best{best:.5f} stale{stale}/12", flush=True)
    if stale >= 12: break
result = dict(spec=spec, epochs=len(history), best_score=best, checkpoint_sha256=hashlib.sha256((output/'best.pt').read_bytes()).hexdigest(),
              parameter_count=sum(p.numel() for p in model.parameters()), elapsed_seconds=time.time()-begun, test_accessed=False)
(output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
print('Training complete '+spec['name'], flush=True)
