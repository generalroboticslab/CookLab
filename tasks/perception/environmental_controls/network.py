"""Fixed-slot fusion and train-only normalization with food/run/hub weighting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
MODES = ['E', 'B', 'VAE', 'VAB']


class AudioFusionNet(nn.Module):
    def __init__(self,mode,outputs,audio_width):
        super().__init__()
        self.mode=mode
        self.outputs=outputs
        if 'V' in mode:
            self.visual_projection=nn.Linear(384,128)
            self.visual_sequence=nn.GRU(128,128,batch_first=True)
        if 'A' in mode:
            self.audio_projection=nn.Linear(audio_width,128)
        if any(key in mode for key in ['O', 'E', 'B']):
            self.sensor_indices = [11, 12] if 'E' in mode else list(range(13 if 'B' in mode else 11))
            self.voc_projection=nn.Linear(len(self.sensor_indices),128)
            position=torch.arange(16).float()[:,None]*torch.exp(torch.arange(0,128,2).float()*(-np.log(10000.)/128))
            encoding=torch.zeros(16,128);encoding[:,0::2]=position.sin();encoding[:,1::2]=position.cos()
            self.register_buffer('voc_position',encoding)
            self.voc_sequence=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,.1,activation='gelu',batch_first=True),2,enable_nested_tensor=False)
            for layer in self.voc_sequence.layers:
                nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
                nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
                nn.init.xavier_uniform_(layer.linear1.weight)
                nn.init.xavier_uniform_(layer.linear2.weight)
        self.head=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,outputs))

    def forward(self,vision,audio,voc,length):
        features=[]
        if 'V' in self.mode:
            output,_=self.visual_sequence(self.visual_projection(vision))
            features.append(output[:,-1])
        else:
            features.append(torch.zeros(len(voc),128,device=voc.device))
        if 'A' in self.mode:
            features.append(self.audio_projection(audio))
        else:
            features.append(torch.zeros(len(voc),128,device=voc.device))
        if any(key in self.mode for key in ['O', 'E', 'B']):
            valid=torch.arange(voc.shape[1],device=voc.device)[None,:]<length[:,None]
            output=self.voc_sequence(self.voc_projection(voc[:,:,self.sensor_indices])+self.voc_position[None,:voc.shape[1]],src_key_padding_mask=~valid)
            features.append((output*valid[:,:,None]).sum(1)/length[:,None])
        else:
            features.append(torch.zeros(len(voc),128,device=voc.device))
        output=self.head(torch.cat(features,1))
        return output[:,0] if self.outputs==1 else output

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
        path=Path(record['environment_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['environment_sha256']
        environment=np.load(path)
        indices=np.searchsorted(environment['time'],archive['time'][mask])
        np.testing.assert_array_equal(environment['time'][indices],archive['time'][mask])
        np.testing.assert_array_equal(environment['length'][indices],archive['length'][mask])
        arrays.append(dict(environment=environment['environment'][indices],voc=archive['voc'][mask],length=archive['length'][mask],rgb=features['rgb'][np.array(record['rgb_indices'])[mask]],audio=values,
            target=archive['target'][mask] if task=='food' else archive['target'][mask,protocol['targets'].index(target)],
            confidence=np.ones(mask.sum()) if task=='food' else archive['confidence'][mask,protocol['targets'].index(target)]))
        frame=pd.DataFrame({key:[record[key]]*int(mask.sum()) for key in ['run_id','view_id','food','split','schema']})
        frame['time']=archive['time'][mask];frame['confidence']=arrays[-1]['confidence'];records.append(frame)
        archive.close();features.close();environment.close()
        if index%15==0:print(f'Loaded {task}/{target}/{split}: {index} views',flush=True)
    data={key:np.concatenate([values[key] for values in arrays]) for key in arrays[0]}
    for key in ['voc','rgb']:
        data[key]=(data[key]-np.array(normalization[key]['mean']))/np.array(normalization[key]['std'])
    data['environment']=(data['environment']-np.array(normalization['environment']['mean']))/np.array(normalization['environment']['std'])
    data['voc']=np.concatenate([data['voc'],data.pop('environment')],axis=2)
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
