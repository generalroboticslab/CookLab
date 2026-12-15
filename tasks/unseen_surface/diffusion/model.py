"""Pretrained SD1.5 with attention LoRA and learned multimodal conditioning."""
import json
import os
from pathlib import Path
import sys

os.environ['USE_TF']='0'
ROOT=Path(__file__).resolve().parent
SPATIAL=ROOT.parents[2]/'tasks/unseen_surface/spatial'
sys.path[:0]=[str(ROOT/'dependencies'),str(SPATIAL/'dependencies')]
import torch
from torch import nn
from diffusers import UNet2DConditionModel,DDIMScheduler,DDPMScheduler
from peft import LoraConfig


class PretrainedGenerator(nn.Module):
    def __init__(self, setting, assets=ROOT/'models/sd15'):
        super().__init__(); assert setting in ['V','AO','VAO']
        self.setting=setting
        self.unet=UNet2DConditionModel.from_pretrained(assets,subfolder='unet',variant='fp16',
            torch_dtype=torch.bfloat16,local_files_only=True).requires_grad_(False)
        self.unet.add_adapter(LoraConfig(r=8,lora_alpha=8,init_lora_weights='gaussian',
            target_modules=['to_q','to_k','to_v','to_out.0']))
        original=self.unet.conv_in
        self.unet.conv_in=nn.Conv2d(8,original.out_channels,original.kernel_size,padding=original.padding)
        self.unet.conv_in.weight.data.zero_(); self.unet.conv_in.bias.data.copy_(original.bias.float())
        self.unet.conv_in.weight.data[:,:4].copy_(original.weight.float())
        self.projections=nn.ModuleDict()
        if setting in ['V','VAO']: self.projections['rgb']=nn.Linear(384,768)
        if setting in ['AO','VAO']:
            self.projections['audio']=nn.Linear(768,768); self.projections['gas']=nn.Linear(22,768)
        for parameter in self.unet.parameters():
            if parameter.requires_grad: parameter.data=parameter.data.float()
        self.unet.register_to_config(in_channels=8)
        self.scheduler=DDPMScheduler.from_pretrained(assets,subfolder='scheduler',local_files_only=True)
        assert self.scheduler.config.prediction_type=='epsilon'

    def forward(self, noisy, steps, features, visible):
        assert set(features)==set(self.projections)
        tokens=[]
        if self.setting in ['V','VAO']:
            assert visible is not None
            tokens.append(self.projections['rgb'](features['rgb'].reshape(-1,3,384)))
        else:
            assert visible is None
            visible=torch.zeros_like(noisy)
        if self.setting in ['AO','VAO']:
            tokens.extend([self.projections['audio'](features['audio'])[:,None],self.projections['gas'](features['gas'])[:,None]])
        context=torch.cat(tokens,1)
        precision=torch.autocast(device_type='cuda',dtype=torch.bfloat16,cache_enabled=False)
        precision.__enter__()
        prediction=self.unet(torch.cat([noisy,visible],1),steps,encoder_hidden_states=context).sample
        precision.__exit__(None,None,None)
        return prediction.float()

    def sample(self, features, visible, noise):
        schedule=DDIMScheduler.from_config(self.scheduler.config)
        schedule.set_timesteps(20,device=noise.device)
        values=noise
        for step in schedule.timesteps:
            steps=step.expand(len(values))
            prediction=self(values,steps,features,visible)
            values=schedule.step(prediction,step,values,eta=0).prev_sample
        return values
