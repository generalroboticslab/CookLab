"""Evaluate one frozen model over six matched gaps, without an optimizer."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[2]/'tasks/perception/reference'
sys.path.insert(0,str(SOURCE))
from network import AudioFusionNet, load_data, evaluate

torch.set_num_threads(2);torch.set_grad_enabled(False)
torch.use_deterministic_algorithms(True)
protocol=json.loads((ROOT/'protocol.json').read_text())
job=protocol['jobs'][int(sys.argv[1])]
assert hashlib.sha256(Path(job['checkpoint']).read_bytes()).hexdigest()==job['checkpoint_sha256']
assert hashlib.sha256(Path(protocol['normalization_path']).read_bytes()).hexdigest()==protocol['normalization_sha256']
norm=json.loads(Path(protocol['normalization_path']).read_text())[job['target']]
model=AudioFusionNet(job['mode'],1,len(norm['beats']['active'])).cuda().eval()
model.load_state_dict(torch.load(job['checkpoint'],map_location='cuda',weights_only=True),strict=True)
folder=ROOT/'predictions'/job['name'];folder.mkdir(parents=True,exist_ok=False)
checks=[];reproduction=[]
for split in ['validation','test']:
    arrays=[];frames=[]
    for record in protocol['records']:
        if record['split']!=split:continue
        history=np.load(record['history_path'])
        target_index=['visible','hidden'].index(job['target'])
        mask=np.isfinite(history['target'][:,target_index])
        if not mask.any():history.close();continue
        assert hashlib.sha256(Path(record['history_path']).read_bytes()).hexdigest()==record['history_sha256']
        features=np.load(record['source_features'])
        indices=history['indices'][mask]
        arrays.append(dict(rgb=features['rgb'][indices],audio=features['beats'][indices],voc=history['voc'][mask],length=history['length'][mask]))
        frames.append(pd.DataFrame(dict(food=record['food'],run_id=record['run_id'],view_id=record['view_id'],time=history['time'][mask],target=history['target'][mask,target_index],near=history['near'][mask,target_index])))
        history.close();features.close()
        print('Loaded '+job['name']+'/'+split+'/'+record['view_id'],flush=True)
    data={key:np.concatenate([item[key] for item in arrays]) for key in arrays[0]}
    frame=pd.concat(frames,ignore_index=True);del arrays,frames
    for index,gap in enumerate(protocol['gaps']):
        outputs=[]
        for start in range(0,len(frame),512):
            rows=slice(start,start+512)
            rgb=(data['rgb'][rows,index]-np.asarray(norm['rgb']['mean']))/np.asarray(norm['rgb']['std'])
            audio=(data['audio'][rows,index][:,norm['beats']['active']]-np.asarray(norm['beats']['mean']))/np.asarray(norm['beats']['std'])
            voc=(data['voc'][rows,index]-np.asarray(norm['voc']['mean']))/np.asarray(norm['voc']['std'])
            length=data['length'][rows,index]
            voc[np.arange(16)[None,:]>=length[:,None]]=0
            values=model(torch.tensor(rgb,dtype=torch.float32,device='cuda'),torch.tensor(audio,dtype=torch.float32,device='cuda'),torch.tensor(voc,dtype=torch.float32,device='cuda'),torch.tensor(length,dtype=torch.long,device='cuda'))+norm['target']['mean'][0]
            assert torch.isfinite(values).all()
            outputs.append(values.cpu().numpy())
            if start%4096==0:print(f"{job['name']} {split} gap={gap}: {start}/{len(frame)}",flush=True)
        result=frame.copy();result['prediction']=np.concatenate(outputs)
        if gap==0:
            path=Path(job[split+'_predictions'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==job[split+'_prediction_sha256']
            prior=pd.read_csv(path)
            joined=result.merge(prior[['run_id','view_id','time','target','prediction']],on=['run_id','view_id','time'],validate='one_to_one',suffixes=('','_prior'))
            assert len(joined)==len(result)
            np.testing.assert_allclose(joined.target,joined.target_prior,atol=1e-6,rtol=1e-6)
            # Original full-batch inference must still pass the original strict tolerance.
            source_data=load_data('state',split,job['target'],'cuda')
            _,full=evaluate(model,source_data,'state')
            full_join=full.merge(prior[['run_id','view_id','time','prediction']],on=['run_id','view_id','time'],validate='one_to_one',suffixes=('','_prior'))
            assert len(full_join)==len(full)==len(prior)
            np.testing.assert_allclose(full_join.prediction,full_join.prediction_prior,atol=2e-5,rtol=1e-5)
            # Check exact normalized input identity for the matched zero-gap rows.
            source_rows=frame[['run_id','view_id','time']].merge(source_data['frame'].reset_index(),on=['run_id','view_id','time'],validate='one_to_one')['index'].to_numpy()
            for key,nkey in [('rgb','rgb'),('audio','beats'),('voc','voc')]:
                values=data[key][:,0]
                if key=='audio':values=values[:,norm[nkey]['active']]
                values=((values-np.asarray(norm[nkey]['mean']))/np.asarray(norm[nkey]['std'])).astype(np.float32)
                if key=='voc':values[np.arange(16)[None,:]>=data['length'][:,0,None]]=0
                np.testing.assert_array_equal(values,source_data[key][source_rows].cpu().numpy())
            # Independently diagnosed batch-shape drift, at most 0.0001 stage unit.
            np.testing.assert_allclose(joined.prediction,joined.prediction_prior,atol=1e-4,rtol=0)
            reproduction.append(dict(split=split,exact_normalized_inputs=True,full_batch_strict_pass=True,full_max_difference=float(abs(full_join.prediction-full_join.prediction_prior).max()),subset_max_difference=float(abs(joined.prediction-joined.prediction_prior).max()),subset_absolute_tolerance=1e-4))
            del source_data,full,full_join
        path=folder/f'{split}_gap{gap}.csv';result.to_csv(path,index=False)
        checks.append(dict(split=split,gap=gap,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(result)))
        print('Saved '+str(path),flush=True)
    del data,frame
assert hashlib.sha256(Path(job['checkpoint']).read_bytes()).hexdigest()==job['checkpoint_sha256']
(folder/'complete.json').write_text(json.dumps(dict(status='passed',job=job,checks=checks,reproduction=reproduction,gap_zero_predictions_reproduced=True,no_fitting=True),indent=2)+'\n')
print('Frozen evaluation completed '+job['name'],flush=True)
