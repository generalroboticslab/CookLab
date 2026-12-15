"""Locked spatial predictions, expected sample image metrics and frozen task outputs."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'dependencies'))
os.environ['TORCH_HOME'] = str(ROOT/'models/torch')
import lpips
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL
from evaluator import FrozenProbe, image_metrics
from generator import SpatialGenerator

spec = json.loads(Path(sys.argv[1]).read_text()); output = ROOT/'trials'/spec['name']
output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2); torch.set_grad_enabled(False)
SOURCE = ROOT.parents[2]/'tasks/unseen_surface/training'
FROZEN = ROOT.parents[2]/'tasks/unseen_surface/downstream'
data = torch.load(SOURCE/'dataset.pt', map_location='cpu', weights_only=False)
spatial = torch.load(ROOT/'spatial_latents.pt', map_location='cuda', weights_only=True)
vae = AutoencoderKL.from_pretrained(ROOT/'models/vae', local_files_only=True).cuda().eval().requires_grad_(False)
perceptual = lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
probe = FrozenProbe().cuda(); cohort = pd.read_csv(FROZEN/'cohort.csv').set_index('pair_id')
if spec['method'] not in ['vae_reference', 'copy_visible', 'real_target']:
    lock = json.loads((ROOT/'selection_lock.json').read_text())
    assert spec in lock['selected']
    checkpoint = torch.load(output/'best.pt', map_location='cuda', weights_only=False)
    assert checkpoint['spec'] == spec
    assert hashlib.sha256((output/'best.pt').read_bytes()).hexdigest() == lock['checkpoint_sha256'][spec['name']]
    assert checkpoint['source_sha256'] == hashlib.sha256((SOURCE/'dataset.pt').read_bytes()).hexdigest()
    assert checkpoint['latent_sha256'] == hashlib.sha256((ROOT/'spatial_latents.pt').read_bytes()).hexdigest()
    parts = []
    if spec['input'] in ['V','VAO']: parts.append(data['rgb'])
    if spec['input'] in ['AO','VAO']: parts.extend([data['audio'],data['gas']])
    conditions = torch.cat(parts,1).cuda()
    model = SpatialGenerator(conditions.shape[1], spec['method'], spec['input']!='AO').cuda()
    model.load_state_dict(checkpoint['model']); model.eval().requires_grad_(False)
    visible = spatial['input'] if spec['input']!='AO' else torch.zeros_like(spatial['input'])
rows = []; tasks = []; exports = []
for split in ['validation','test']:
    ids_all = [i for i,s in enumerate(data['split']) if s==split]
    rng = torch.Generator(device='cuda').manual_seed(90177+spec['seed']); saved=[]
    for start in range(0,len(ids_all),32):
        ids=ids_all[start:start+32]; samples=[]; scores=[]
        for sample in range(8 if spec['method']=='spatial_diffusion' else 1):
            if spec['method']=='copy_visible': image=data['input_rgb'][ids].cuda().float()/255
            elif spec['method']=='real_target': image=data['target_rgb'][ids].cuda().float()/255
            elif spec['method']=='vae_reference': image=(F.interpolate(vae.decode(spatial['target'][ids]*spatial['scale']+spatial['mean']).sample, size=(128,128), mode='bicubic', align_corners=False)/2+.5).clamp(0,1)
            else:
                noise=torch.randn(spatial['target'][ids].shape,generator=rng,device='cuda')
                predicted,_=model(conditions[ids],visible[ids],torch.zeros_like(noise),noise,torch.zeros(len(ids),dtype=torch.long,device='cuda'),sample=True)
                image=(F.interpolate(vae.decode(predicted*spatial['scale']+spatial['mean']).sample, size=(128,128), mode='bicubic', align_corners=False)/2+.5).clamp(0,1)
            quantized=(image*255).round().byte(); image=quantized.float()/255
            scores.append(image_metrics(image,data['target_rgb'][ids].cuda().float()/255,data['mask'][ids].cuda(),perceptual).cpu().numpy())
            values=quantized.cpu().numpy(); samples.append(values); outputs=probe(values)
            for position,index in enumerate(ids):
                pair=data['records'][index]['pair_id']; record=cohort.loc[pair].to_dict()
                record.update(pair_id=pair,group=spec['method']+':'+spec['input'],generator_seed=spec['seed'],sample=sample,state_prediction=float(outputs['visible'][position]))
                record.update({f'p{i}':float(v) for i,v in enumerate(outputs['food'][position])}); tasks.append(record)
        samples=np.stack(samples); saved.append(samples); averages=np.stack(scores).mean(0)
        spread=(torch.tensor(samples,device='cuda').float().std(0,unbiased=False)/255*data['mask'][ids].cuda()[:,None]).sum((1,2,3))/(3*data['mask'][ids].cuda().sum((1,2)))
        for index,values,diversity in zip(ids,averages,spread.cpu().numpy()):
            record={key:data['records'][index][key] for key in ['pair_id','food','run_id','event_key','hub']}
            rows.append(dict(record,split=split,method=spec['method'],input=spec['input'],seed=spec['seed'],diversity=float(diversity),**dict(zip(['MAE','RMSE','PSNR','SSIM','LPIPS'],map(float,values)))))
        print(f"{spec['name']} {split}: {min(start+32,len(ids_all))}/{len(ids_all)}",flush=True)
    path=output/(split+'_images.npz'); np.savez_compressed(path,predictions=np.concatenate(saved,axis=1),indices=np.array(ids_all))
    exports.append(dict(split=split,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
pd.DataFrame(tasks).to_csv(output/'task_predictions.csv',index=False)
(output/'evaluation.json').write_text(json.dumps(dict(spec=spec,exports=exports,metrics_sha256=hashlib.sha256((output/'metrics.csv').read_bytes()).hexdigest(),task_sha256=hashlib.sha256((output/'task_predictions.csv').read_bytes()).hexdigest()),indent=2)+'\n')
print('Evaluation complete '+spec['name'],flush=True)
