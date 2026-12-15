"""Five historical gas encoders sharing the original fixed-slot head."""
import math
import torch
from torch import nn

ARCHITECTURES = ['clip','dinov2','dinov3','mel','beats','ast','voc_cnn','voc_gru','voc_transformer','voc_tcn','voc_lstm']


class Baseline(nn.Module):
    def __init__(self, architecture, outputs, feature_width):
        super().__init__()
        assert architecture in ARCHITECTURES
        self.architecture = architecture
        self.outputs = outputs
        if architecture in ['clip','dinov2','dinov3']:
            self.projection=nn.Linear(feature_width,128);self.sequence=nn.GRU(128,128,batch_first=True)
        elif architecture in ['beats','ast']:self.projection=nn.Linear(feature_width,128)
        elif architecture=='mel':
            self.layers=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.BatchNorm2d(16),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,128))
        elif architecture == 'voc_cnn':
            self.layers = nn.ModuleList([nn.Conv1d(11,128,3,padding=1),nn.Conv1d(128,128,3,padding=1)])
        elif architecture in ['voc_gru','voc_lstm']:
            self.projection = nn.Linear(11,128)
            self.sequence = (nn.GRU if architecture == 'voc_gru' else nn.LSTM)(128,128,num_layers=2,dropout=.1,batch_first=True)
        elif architecture == 'voc_tcn':
            self.projection = nn.Conv1d(11,128,1)
            self.blocks = nn.ModuleList([nn.Sequential(
                nn.ConstantPad1d((2*d,0),0),nn.Conv1d(128,128,3,dilation=d),nn.ReLU(),nn.Dropout(.1),
                nn.ConstantPad1d((2*d,0),0),nn.Conv1d(128,128,3,dilation=d),nn.ReLU(),nn.Dropout(.1)) for d in [1,2,4]])
        else:
            self.voc_projection = nn.Linear(11,128)
            position = torch.arange(16).float()[:,None]*torch.exp(torch.arange(0,128,2).float()*(-math.log(10000.)/128))
            encoding = torch.zeros(16,128)
            encoding[:,0::2] = position.sin(); encoding[:,1::2] = position.cos()
            self.register_buffer('voc_position',encoding)
            self.voc_sequence = nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,.1,activation='gelu',batch_first=True),2,enable_nested_tensor=False)
            for layer in self.voc_sequence.layers:
                nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
                nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
                nn.init.xavier_uniform_(layer.linear1.weight)
                nn.init.xavier_uniform_(layer.linear2.weight)
        self.head = nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,outputs))

    def forward(self, values, lengths):
        if not self.architecture.startswith('voc_'):
            if self.architecture in ['clip','dinov2','dinov3']:
                result,_=self.sequence(self.projection(values));features=result[:,-1]
            elif self.architecture in ['beats','ast']:features=self.projection(values)
            else:features=self.layers(values[:,None])
            slots=torch.zeros(len(values),384,device=values.device)
            if self.architecture in ['clip','dinov2','dinov3']:slots[:,:128]=features
            else:slots[:,128:256]=features
            output=self.head(slots)
            return output[:,0] if self.outputs==1 else output
        valid = torch.arange(values.shape[1],device=values.device)[None,:] < lengths[:,None]
        values = values*valid[:,:,None]
        if self.architecture == 'voc_cnn':
            output = values.transpose(1,2)
            for layer in self.layers:
                output = layer(output).relu()*valid[:,None,:]
            features = output.sum(2)/lengths[:,None]
        elif self.architecture in ['voc_gru','voc_lstm']:
            packed = nn.utils.rnn.pack_padded_sequence(self.projection(values),lengths.cpu(),batch_first=True,enforce_sorted=False)
            _, hidden = self.sequence(packed)
            features = hidden[0][-1] if self.architecture == 'voc_lstm' else hidden[-1]
        elif self.architecture == 'voc_tcn':
            output = self.projection(values.transpose(1,2))*valid[:,None,:]
            for block in self.blocks:
                residual = output
                for layer in block:
                    output = layer(output)
                    if isinstance(layer,nn.Conv1d):
                        output = output*valid[:,None,:]
                output = (output+residual).relu()*valid[:,None,:]
            features = output.sum(2)/lengths[:,None]
        else:
            output = self.voc_sequence(self.voc_projection(values)+self.voc_position[None,:values.shape[1]],src_key_padding_mask=~valid)
            features = (output*valid[:,:,None]).sum(1)/lengths[:,None]
        slots = torch.zeros(len(values),384,device=values.device)
        slots[:,256:] = features
        output = self.head(slots)
        return output[:,0] if self.outputs == 1 else output
