"""Fixed-slot fusion and train-only normalization with food/run/hub weighting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.fusion import AudioFusionNet

ROOT=Path(__file__).resolve().parent
MODES = ['V', 'A', 'O', 'VA', 'VO', 'AO', 'VAO']



def load_data(task,split,target,device):
    """Load exact task windows and normalize only with valid training statistics."""
    protocol=json.loads((ROOT/(task+'_protocol.json')).read_text())
    normalization=json.loads((ROOT/(task+'_normalization.json')).read_text())[target]
    arrays=[];records=[]
    for index,record in enumerate(protocol['records']):
        if record['split']!=split or target=='hidden' and record['schema']!='dual':continue
        path=Path(record['cache_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['cache_sha256']
        archive=np.load(path);features=np.load(record['rgb_path'])
        mask=np.ones(len(archive['time']),dtype=bool) if task=='food' else np.isfinite(archive['target'][:,protocol['targets'].index(target)])
        if not mask.any():
            archive.close();features.close();continue
        assert hashlib.sha256(Path(record['rgb_path']).read_bytes()).hexdigest()==record['features_sha256']
        values=features['beats'][np.array(record['rgb_indices'])[mask]]
        arrays.append(dict(voc=archive['voc'][mask],length=archive['length'][mask],rgb=features['rgb'][np.array(record['rgb_indices'])[mask]],audio=values,
            target=archive['target'][mask] if task=='food' else archive['target'][mask,protocol['targets'].index(target)],
            confidence=np.ones(mask.sum()) if task=='food' else archive['confidence'][mask,protocol['targets'].index(target)]))
        frame=pd.DataFrame({key:[record[key]]*int(mask.sum()) for key in ['run_id','view_id','food','split','schema']})
        frame['time']=archive['time'][mask];frame['confidence']=arrays[-1]['confidence'];records.append(frame)
        archive.close();features.close()
        if index%15==0:print(f'Loaded {task}/{target}/{split}: {index} views',flush=True)
    data={key:np.concatenate([values[key] for values in arrays]) for key in arrays[0]}
    for key in ['voc','rgb']:
        data[key]=(data[key]-np.array(normalization[key]['mean']))/np.array(normalization[key]['std'])
    data['audio']=(data['audio'][:,normalization['beats']['active']]-np.array(normalization['beats']['mean']))/np.array(normalization['beats']['std'])
    data['voc'][np.arange(16)[None,:]>=data['length'][:,None]]=0
    frame=pd.concat(records,ignore_index=True);frame['target']=data['target']
    counts=frame.groupby('view_id').size();hubs=frame.groupby('run_id').view_id.nunique();runs=frame.groupby('food').run_id.nunique()
    weights=1/frame.view_id.map(counts)/frame.run_id.map(hubs)
    if task=='state' or split=='train':weights/=frame.food.map(runs)
    weights/=weights.sum()
    data={key:torch.tensor(values,dtype=(torch.long if key=='length' or key=='target' and task=='food' else torch.float32),device=device) for key,values in data.items()}
    assert torch.isfinite(data['audio']).all()
    data.update(weights=torch.tensor(weights.to_numpy(),dtype=torch.float32),frame=frame,
                offset=0. if task=='food' else normalization['target']['mean'][0])
    return data


def evaluate(model,data,task):
    """Evaluate without confidence weights using historical task aggregation."""
    model.eval();predictions=[]
    for index in range(0,len(data['target']),512):
        rows=slice(index,index+512)
        output=model(data['rgb'][rows],data['audio'][rows],data['voc'][rows],data['length'][rows])
        predictions.append((output.softmax(1) if task=='food' else output+data['offset']).detach().cpu().numpy())
    values=np.concatenate(predictions);frame=data['frame'].copy()
    if task=='food':
        frame['prediction']=values.argmax(1)
        for index in range(model.outputs):frame[f'p{index}']=values[:,index]
        frame['weight']=data['weights'].numpy()
        counts=np.zeros((model.outputs,model.outputs));np.add.at(counts,(frame.target.to_numpy(),frame.prediction.to_numpy()),frame.weight.to_numpy())
        metrics=dict(accuracy=float(np.trace(counts)/counts.sum()),macro_f1=float((2*np.diag(counts)/(counts.sum(0)+counts.sum(1))).mean()))
    else:
        frame['prediction']=values;frame['ae']=abs(frame.prediction-frame.target);frame['se']=(frame.prediction-frame.target)**2
        part=frame.groupby(['food','run_id','view_id'])[['ae','se']].mean().groupby(['food','run_id']).mean().groupby('food').mean()
        metrics=dict(mae=float(part.ae.mean()),rmse=float(np.sqrt(part.se.mean())))
    return metrics,frame
