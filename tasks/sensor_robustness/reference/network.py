"""Shared modality encoders and exact-time paired-unit tensor loading."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('primary_network',ROOT.parents[2]/'tasks/perception/reference'/'network.py')
primary=importlib.util.module_from_spec(spec);spec.loader.exec_module(primary);primary.ROOT=ROOT


class DualNet(nn.Module):
    def __init__(self,method,outputs,audio_width):
        super().__init__();assert method in ['unit1','unit2','joint']
        self.method=method;self.outputs=outputs
        self.encoder=primary.AudioFusionNet('VAO',384,audio_width);self.encoder.head=nn.Identity()
        self.head=nn.Sequential(nn.Linear(768,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,outputs))

    def forward(self,rgb,audio,voc,length):
        slots=[]
        for unit in range(2):
            active=self.method=='joint' or self.method=='unit'+str(unit+1)
            slots.append(self.encoder(rgb[:,unit],audio[:,unit],voc[:,unit],length[:,unit]) if active else torch.zeros(len(rgb),384,device=rgb.device))
        output=self.head(torch.cat(slots,1))
        return output[:,0] if self.outputs==1 else output


def load_data(split,target,device,condition='clean'):
    task='food' if target=='food' else 'state'
    protocol=json.loads((ROOT/'paired_protocol.json').read_text())
    normal=json.loads((ROOT/f'{task}_normalization.json').read_text())[target]
    arrays=[];frames=[]
    for number,record in enumerate(protocol['records']):
        if record['task']!=task or record['split']!=split:continue
        archive=np.load(record['path']);column=0 if target=='visible' else 1
        mask=np.ones(len(archive['time']),bool) if task=='food' else np.isfinite(archive['target'][:,column])
        if not mask.any():archive.close();continue
        values={key:archive[key][mask].copy() for key in ['rgb','audio','voc','length']}
        if condition!='clean':
            assert split=='test'
            for unit in ([0] if condition=='camera1_mask' else [1] if condition=='camera2_mask' else [0,1]):
                r=record['views'][unit];features=np.load(ROOT/'features'/(r['view_id']+'.npz'))
                rows=np.asarray(r['rgb_indices'])[np.asarray(record['paired_rows'][unit])[mask]]
                values['rgb'][:,unit]=features['mask100'][features['indices'][rows]];features.close()
        values.update(target=archive['target'][mask] if task=='food' else archive['target'][mask,column],
            confidence=archive['confidence'][mask] if task=='food' else archive['confidence'][mask,column])
        arrays.append(values)
        frame=pd.DataFrame({k:[record[k]]*int(mask.sum()) for k in ['run_id','view_id','food','split']})
        frame['time']=archive['time'][mask];frame['absolute_time_ns']=archive['absolute_time_ns'][mask];frame['target']=values['target'];frames.append(frame)
        archive.close()
        if number%20==0:print('Loaded paired',split,target,number,flush=True)
    data={key:np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    for key in ['rgb','voc']:data[key]=(data[key]-np.asarray(normal[key]['mean']))/np.asarray(normal[key]['std'])
    data['audio']=(data['audio'][:,:,normal['beats']['active']]-np.asarray(normal['beats']['mean']))/np.asarray(normal['beats']['std'])
    data['voc'][np.arange(16)[None,None,:]>=data['length'][:,:,None]]=0
    frame=pd.concat(frames,ignore_index=True);counts=frame.groupby('run_id').size();runs=frame.groupby('food').run_id.nunique()
    weights=1/frame.run_id.map(counts)
    if task=='state' or split=='train':weights/=frame.food.map(runs)
    weights/=weights.sum()
    assert all(np.isfinite(v).all() for v in data.values())
    data={k:torch.tensor(v,dtype=torch.long if k=='length' or k=='target' and task=='food' else torch.float32,device=device) for k,v in data.items()}
    data.update(frame=frame,weights=torch.tensor(weights.to_numpy(),dtype=torch.float32),offset=0. if task=='food' else normal['target']['mean'][0])
    return data
