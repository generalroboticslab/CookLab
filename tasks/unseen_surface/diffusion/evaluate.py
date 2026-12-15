"""Locked pretrained-LoRA samples and matched image/frozen-task evaluation."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SPATIAL=ROOT.parents[2]/'tasks/unseen_surface/spatial'
sys.path[:0]=[str(ROOT/'dependencies'),str(SPATIAL/'dependencies'),str(SPATIAL)]
os.environ['TORCH_HOME'] = str(SPATIAL/'models/torch')
import lpips
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL
from evaluator import FrozenProbe, image_metrics
from model import PretrainedGenerator

spec = json.loads(Path(sys.argv[1]).read_text()); output = ROOT/'trials'/spec['name']
output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2); torch.set_grad_enabled(False)
SOURCE = ROOT.parents[2]/'tasks/unseen_surface/training'
FROZEN = ROOT.parents[2]/'tasks/unseen_surface/downstream'
data = torch.load(SOURCE/'dataset.pt', map_location='cpu', weights_only=False)
spatial = torch.load(SPATIAL/'spatial_latents.pt', map_location='cuda', weights_only=True)
vae = AutoencoderKL.from_pretrained(SPATIAL/'models/vae', local_files_only=True).cuda().eval().requires_grad_(False)
perceptual = lpips.LPIPS(net='alex').cuda().eval().requires_grad_(False)
probe = FrozenProbe().cuda(); cohort = pd.read_csv(FROZEN/'cohort.csv').set_index('pair_id')
lock = json.loads((ROOT/'selection_lock.json').read_text())
assert spec in lock['selected']
checkpoint = torch.load(output/'best.pt', map_location='cuda', weights_only=False)
assert checkpoint['spec'] == spec
assert hashlib.sha256((output/'best.pt').read_bytes()).hexdigest() == lock['checkpoint_sha256'][spec['name']]
assert checkpoint['dataset_sha256'] == hashlib.sha256((SOURCE/'dataset.pt').read_bytes()).hexdigest()
assert checkpoint['latent_sha256'] == hashlib.sha256((SPATIAL/'spatial_latents.pt').read_bytes()).hexdigest()
assert checkpoint['assets_sha256'] == hashlib.sha256((ROOT/'assets.json').read_bytes()).hexdigest()
model = PretrainedGenerator(spec['input']).cuda()
assert set(checkpoint['trainable']) == {n for n,p in model.named_parameters() if p.requires_grad}
loaded = model.load_state_dict(checkpoint['trainable'],strict=False)
assert not loaded.unexpected_keys
model.eval().requires_grad_(False)
features = {}
if spec['input'] in ['V','VAO']:features['rgb']=data['rgb'].cuda()
if spec['input'] in ['AO','VAO']:features.update(audio=data['audio'].cuda(),gas=data['gas'].cuda())
visible=(spatial['input']*spatial['scale']+spatial['mean'])*.18215 if spec['input']!='AO' else None
rows = []; tasks = []; exports = []
for split in ['validation','test']:
    ids_all = [i for i,s in enumerate(data['split']) if s==split]
    rng = torch.Generator(device='cuda').manual_seed(90177+spec['seed']); saved=[]; native_saved=[]
    for start in range(0,len(ids_all),8):
        ids=ids_all[start:start+8]; samples=[]; scores=[]; native=[]
        for sample in range(8):
            noise=torch.randn((len(ids),4,32,32),generator=rng,device='cuda')
            predicted=model.sample({k:v[ids] for k,v in features.items()},visible[ids] if visible is not None else None,noise)
            decoded=(vae.decode(predicted/.18215).sample/2+.5).clamp(0,1)
            native.append((decoded*255).round().byte().cpu().numpy())
            image=F.interpolate(decoded,size=(128,128),mode='bicubic',align_corners=False).clamp(0,1)
            quantized=(image*255).round().byte(); image=quantized.float()/255
            scores.append(image_metrics(image,data['target_rgb'][ids].cuda().float()/255,data['mask'][ids].cuda(),perceptual).cpu().numpy())
            values=quantized.cpu().numpy(); samples.append(values); outputs=probe(values)
            for position,index in enumerate(ids):
                pair=data['records'][index]['pair_id']; record=cohort.loc[pair].to_dict()
                record.update(pair_id=pair,group=spec['method']+':'+spec['input'],generator_seed=spec['seed'],sample=sample,state_prediction=float(outputs['visible'][position]))
                record.update({f'p{i}':float(v) for i,v in enumerate(outputs['food'][position])}); tasks.append(record)
        native_saved.append(np.stack(native)); samples=np.stack(samples); saved.append(samples); averages=np.stack(scores).mean(0)
        spread=(torch.tensor(samples,device='cuda').float().std(0,unbiased=False)/255*data['mask'][ids].cuda()[:,None]).sum((1,2,3))/(3*data['mask'][ids].cuda().sum((1,2)))
        for index,values,diversity in zip(ids,averages,spread.cpu().numpy()):
            record={key:data['records'][index][key] for key in ['pair_id','food','run_id','event_key','hub']}
            rows.append(dict(record,split=split,method=spec['method'],input=spec['input'],seed=spec['seed'],diversity=float(diversity),**dict(zip(['MAE','RMSE','PSNR','SSIM','LPIPS'],map(float,values)))))
        print(f"{spec['name']} {split}: {min(start+8,len(ids_all))}/{len(ids_all)}",flush=True)
    path=output/(split+'_images.npz'); np.savez_compressed(path,predictions=np.concatenate(saved,axis=1),indices=np.array(ids_all))
    native_path=output/(split+'_native256.npz');np.savez_compressed(native_path,predictions=np.concatenate(native_saved,axis=1),indices=np.array(ids_all))
    exports.append(dict(split=split,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native_path=str(native_path),native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest()))
pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
pd.DataFrame(tasks).to_csv(output/'task_predictions.csv',index=False)
(output/'evaluation.json').write_text(json.dumps(dict(spec=spec,exports=exports,metrics_sha256=hashlib.sha256((output/'metrics.csv').read_bytes()).hexdigest(),task_sha256=hashlib.sha256((output/'task_predictions.csv').read_bytes()).hexdigest()),indent=2)+'\n')
print('Evaluation complete '+spec['name'],flush=True)
