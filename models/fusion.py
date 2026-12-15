"""Shared fixed-slot RGB, audio and olfactory fusion used by the primary tasks."""
import numpy as np
import torch
from torch import nn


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
        if 'O' in mode:
            self.voc_projection=nn.Linear(11,128)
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
        if 'O' in self.mode:
            valid=torch.arange(voc.shape[1],device=voc.device)[None,:]<length[:,None]
            output=self.voc_sequence(self.voc_projection(voc)+self.voc_position[None,:voc.shape[1]],src_key_padding_mask=~valid)
            features.append((output*valid[:,:,None]).sum(1)/length[:,None])
        else:
            features.append(torch.zeros(len(voc),128,device=voc.device))
        output=self.head(torch.cat(features,1))
        return output[:,0] if self.outputs==1 else output

