"""Frozen single-unit corruptions and validation-locked paired-unit comparisons."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from network import ROOT,DualNet,load_data,primary

torch.set_num_threads(2);torch.set_grad_enabled(False)
conditions=['clean','mask25','mask50','mask100','light10','light30','heavy10','heavy30']
job=json.loads(Path(sys.argv[1]).read_text());target=job['target'];task='food' if target=='food' else 'state'
outputs=len(json.loads((ROOT/'food_protocol.json').read_text())['foods']) if task=='food' else 1
folder=ROOT/'evaluations'/job['name'];folder.mkdir(exist_ok=True)
if (folder/'complete.json').exists():print('Already evaluated',job['name'],flush=True);sys.exit(0)
metrics=[]
if job['study']=='fixed':
    data=primary.load_data(task,'test',target,'cuda');clean=data['rgb'].clone()
    source=ROOT.parents[2]/'tasks/perception/reference'/'trials'/job['name']/'model.pt'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==job['checkpoint_sha256']
    model=primary.AudioFusionNet(job['mode'],outputs,data['audio'].shape[1]).cuda()
    model.load_state_dict(torch.load(source,weights_only=True))
    protocol=json.loads((ROOT/f'{task}_protocol.json').read_text())
    normal=json.loads((ROOT/f'{task}_normalization.json').read_text())[target]
    for condition in conditions:
        features=[]
        for record in protocol['records']:
            if record['split']!='test' or target=='hidden' and record['schema']!='dual':continue
            archive=np.load(record['cache_path'])
            mask=np.ones(len(archive['time']),bool) if task=='food' else np.isfinite(archive['target'][:,protocol['targets'].index(target)])
            if not mask.any():archive.close();continue
            encoded=np.load(ROOT/'features'/(record['view_id']+'.npz'))
            rows=np.asarray(record['rgb_indices'])[mask]
            features.append(encoded[condition][encoded['indices'][rows]])
            archive.close();encoded.close()
        values=(np.concatenate(features)-np.asarray(normal['rgb']['mean']))/np.asarray(normal['rgb']['std'])
        assert values.shape==tuple(clean.shape)
        data['rgb']=torch.tensor(values,dtype=torch.float32,device='cuda')
        if condition=='clean':torch.testing.assert_close(data['rgb'],clean,rtol=3e-4,atol=5e-4)
        result,frame=primary.evaluate(model,data,task)
        if condition=='clean':reference=frame.prediction.to_numpy().copy()
        if 'V' not in job['mode']:np.testing.assert_array_equal(frame.prediction.to_numpy(),reference)
        frame.to_csv(folder/(condition+'.csv'),index=False);metrics.append(dict(condition=condition,**result))
        print(job['name'],condition,result,flush=True)
else:
    lock=json.loads((ROOT/'dual_selection_lock.json').read_text())['jobs']
    models=[]
    members=[job] if job['method']!='prediction_average' else [j for j in lock if j['target']==target and j['seed']==job['seed'] and j['method'] in ['unit1','unit2']]
    assert len(members)==(2 if job['method']=='prediction_average' else 1)
    for condition in (['clean','camera1_mask','camera2_mask','both_mask'] if job['method']=='joint' else ['clean']):
        data=load_data('test',target,'cuda',condition);frames=[]
        for member in members:
            source=ROOT/'trials'/member['name']/'model.pt'
            assert hashlib.sha256(source.read_bytes()).hexdigest()==member['checkpoint_sha256']
            model=DualNet(member['method'],outputs,data['audio'].shape[-1]).cuda();model.load_state_dict(torch.load(source,weights_only=True))
            result,frame=primary.evaluate(model,data,task);frames.append(frame)
        if len(frames)==2:
            frame=frames[0].copy()
            if task=='food':
                probabilities=(frames[0][[f'p{i}' for i in range(outputs)]].to_numpy()+frames[1][[f'p{i}' for i in range(outputs)]].to_numpy())/2
                frame['prediction']=probabilities.argmax(1);counts=np.zeros((outputs,outputs))
                for i in range(outputs):frame[f'p{i}']=probabilities[:,i]
                np.add.at(counts,(frame.target.to_numpy(),frame.prediction.to_numpy()),frame.weight.to_numpy())
                result=dict(accuracy=float(np.trace(counts)/counts.sum()),macro_f1=float((2*np.diag(counts)/(counts.sum(0)+counts.sum(1))).mean()))
            else:
                frame['prediction']=(frames[0].prediction+frames[1].prediction)/2
                frame['ae']=abs(frame.prediction-frame.target);frame['se']=(frame.prediction-frame.target)**2
                errors=frame.groupby(['food','run_id'])[['ae','se']].mean().groupby('food').mean()
                result=dict(mae=float(errors.ae.mean()),rmse=float(np.sqrt(errors.se.mean())))
        frame.to_csv(folder/(condition+'.csv'),index=False);metrics.append(dict(condition=condition,**result))
        print(job['name'],condition,result,flush=True)
pd.DataFrame(metrics).to_csv(folder/'metrics.csv',index=False)
(folder/'complete.json').write_text(json.dumps(dict(status='complete',job=job,metrics=metrics),indent=2)+'\n')
