"""Small cross-modal predictors; no observed Gas enters prediction inputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
METHODS=['direct','pca','latent','fine','masked','diffusion']
MODES=['V','A','VA']


class GasAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,8))
        self.decoder=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,11))

    def forward(self,values):
        return self.decoder(self.encoder(values))


class Predictor(nn.Module):
    def __init__(self,mode,method,width,teacher_path):
        super().__init__()
        assert mode in MODES and method in METHODS
        self.mode,self.method=mode,method
        if 'V' in mode:
            self.rgb_projection=nn.Linear(384,128);self.rgb_sequence=nn.GRU(128,128,batch_first=True)
        if 'A' in mode:self.audio_projection=nn.Linear(width,128)
        if method=='masked':
            self.gas_mask=nn.Parameter(torch.zeros(1,1,128))
            self.types=nn.Parameter(torch.randn(3,128)*.02)
            self.transformer=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,.1,batch_first=True),1,enable_nested_tensor=False)
            self.head=nn.Linear(128,11)
        else:
            self.fusion=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.1))
            if method!='diffusion':self.head=nn.Linear(128,8 if method in ['pca','latent','fine'] else 11)
        if method=='pca':self.register_buffer('components',torch.tensor(np.load(ROOT/'pca.npz')['components'],dtype=torch.float32))
        if method in ['latent','fine']:
            assert teacher_path is not None
            state=torch.load(teacher_path,weights_only=True)
            self.teacher=GasAE();self.teacher.load_state_dict(state['model'])
            self.register_buffer('latent_mean',state['latent_mean']);self.register_buffer('latent_std',state['latent_std'])
            for parameter in self.teacher.parameters():parameter.requires_grad=False
            if method=='fine':
                for parameter in self.teacher.decoder.parameters():parameter.requires_grad=True
        if method=='diffusion':
            self.denoiser=nn.Sequential(nn.Linear(128+11+32,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,11))
            grid=torch.arange(65,dtype=torch.float64)/64
            cumulative=torch.cos((grid+.008)/1.008*np.pi/2)**2;cumulative=cumulative/cumulative[0]
            beta=(1-cumulative[1:]/cumulative[:-1]).clamp(max=.999)
            self.register_buffer('alpha',torch.cumprod(1-beta,0).float())
            self.register_buffer('frequencies',torch.exp(torch.arange(16).float()*(-np.log(10000)/15)))

    def forward(self,features,noisy=None,steps=None):
        zero=features['rgb'].new_zeros((len(features['rgb']),128))
        visual=self.rgb_sequence(self.rgb_projection(features['rgb']))[0][:,-1] if 'V' in self.mode else zero
        audio=self.audio_projection(features['audio']) if 'A' in self.mode else zero
        if self.method=='masked':
            tokens=[]
            if 'V' in self.mode:tokens.append(visual+self.types[0])
            if 'A' in self.mode:tokens.append(audio+self.types[1])
            tokens.append(self.gas_mask.expand(len(visual),1,128)[:,0]+self.types[2])
            hidden=self.transformer(torch.stack(tokens,1))[:,-1]
            return self.head(hidden),None
        hidden=self.fusion(torch.cat([visual,audio],1))
        if self.method=='diffusion':
            assert noisy is not None and steps is not None
            angle=steps[:,None]*self.frequencies[None,:]
            return self.denoiser(torch.cat([hidden,noisy,angle.sin(),angle.cos()],1)),None
        latent=self.head(hidden)
        if self.method=='pca':return latent@self.components.T,None
        if self.method in ['latent','fine']:
            return self.teacher.decoder(latent*self.latent_std+self.latent_mean),latent
        return latent,None


def load_data(split,device):
    protocol=json.loads((ROOT/'protocol.json').read_text());norm=json.loads((ROOT/'normalization.json').read_text())
    arrays=[];frames=[]
    for record in protocol['records']:
        if record['split']!=split:continue
        a=np.load(record['path']);values={}
        for key in ['rgb','audio','target']:
            stats=norm[key];values[key]=(a[key][...,stats['active']]-np.array(stats['mean']))/np.array(stats['std'])
        arrays.append(values)
        frame=pd.DataFrame({key:[record[key]]*len(a['time']) for key in ['food','run_id','view_id']})
        frame['time']=a['time'];frames.append(frame)
    frame=pd.concat(frames,ignore_index=True)
    data={key:torch.tensor(np.concatenate([a[key] for a in arrays]),dtype=torch.float32,device=device) for key in arrays[0]}
    counts=frame.groupby('view_id').size();views=frame.groupby('run_id').view_id.nunique();foods=frame.groupby('food').run_id.nunique()
    weights=1/frame.view_id.map(counts)/frame.run_id.map(views)/frame.food.map(foods);weights/=weights.sum()
    data.update(frame=frame,weights=torch.tensor(weights.to_numpy(),dtype=torch.float32),
        scale=np.array(norm['target']['std']),offset=np.array(norm['target']['mean']))
    print(f'Loaded {split}: {len(frame)} windows, {frame.run_id.nunique()} runs',flush=True)
    return data


def evaluate(model,data):
    model.eval();outputs=[]
    generator=torch.Generator(device=data['target'].device).manual_seed(71031)
    for start in range(0,len(data['target']),256):
        if start%4096==0 and isinstance(model,Predictor) and model.method=='diffusion':print(f'Diffusion evaluation {start}/{len(data["target"])}',flush=True)
        rows=slice(start,start+256);features={key:data[key][rows] for key in ['rgb','audio']}
        if isinstance(model,GasAE):prediction=model(data['target'][rows])
        elif model.method=='diffusion':
            repeated={key:values.repeat_interleave(8,dim=0) for key,values in features.items()}
            noisy=torch.randn((len(repeated['rgb']),11),device=data['target'].device,generator=generator)
            schedule=np.linspace(63,0,16).round().astype(int)
            for index,step in enumerate(schedule):
                steps=torch.full((len(noisy),),int(step),device=noisy.device,dtype=torch.long)
                velocity,_=model(repeated,noisy,steps);alpha=model.alpha[step]
                clean=alpha.sqrt()*noisy-(1-alpha).sqrt()*velocity
                epsilon=(1-alpha).sqrt()*noisy+alpha.sqrt()*velocity
                if index==len(schedule)-1:noisy=clean
                else:
                    previous=model.alpha[schedule[index+1]];noisy=previous.sqrt()*clean+(1-previous).sqrt()*epsilon
            prediction=noisy.reshape(-1,8,11).cpu().median(1).values
        else:prediction,_=model(features)
        outputs.append(prediction.detach().cpu().numpy())
    predicted=np.concatenate(outputs).astype(float);truth=data['target'].detach().cpu().numpy().astype(float)
    assert np.isfinite(predicted).all()
    frame=data['frame'].copy()
    for channel in range(11):
        frame[f'target_{channel+1}']=truth[:,channel];frame[f'prediction_{channel+1}']=predicted[:,channel]
    difference=predicted-truth
    frame['ae']=abs(difference).mean(1);frame['se']=(difference**2).mean(1)
    frame['voltage_ae']=abs(difference*data['scale']).mean(1)
    error=frame.groupby(['food','run_id','view_id'])[['ae','se','voltage_ae']].mean().groupby(['food','run_id']).mean().groupby('food').mean().mean()
    return dict(mae=float(error.ae),rmse=float(np.sqrt(error.se)),voltage_mae=float(error.voltage_ae)),frame
