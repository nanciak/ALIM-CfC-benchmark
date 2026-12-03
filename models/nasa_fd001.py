"""ALIM-CfC for NASA C-MAPSS FD001 remaining useful life estimation.

Historical benchmark implementation with masked observation windows.
The adaptive model uses shared endpoint encoding, bounded latent forcing,
context-dependent positive decay, exact conditional FOH propagation,
memory-conditioned candidate interpolation, and a gated bounded readout.
The output is a normalized RUL prediction; target scaling is handled by
the experimental pipeline. LIMCell is the original fixed-rate base.
Parameter names, numerical branches and forward computations are preserved.
"""
import torch
from torch import nn
from torch.nn import functional as F

CFG = {'dataset': 'NASA_CMAPSS_FD001', 'split_seed': 20261119, 'retention_seed': 90731, 'train_fraction': 0.8, 'window_length': 50, 'window_stride': 5, 'retention': 0.9, 'rul_cap': 125.0, 'cycle_scale': 10.0, 'hidden': 64, 'backbone_width': 256, 'backbone_layers': 2, 'backbone_dropout': 0.1, 'max_epochs': 50, 'patience': 12, 'min_delta_rmse': 0.02, 'gradient_clip': 1.0, 'seeds': [0, 1, 2, 3, 4], 'model_hparams': {'ALIM_CfC': {'lr': 0.001, 'decay': 0.97, 'weight_decay': 1e-05, 'batch': 64, 'micro': 16}, 'CfC': {'lr': 0.001, 'decay': 0.97, 'weight_decay': 1e-05, 'batch': 64, 'micro': 16}, 'LTC': {'lr': 0.0003, 'decay': 0.97, 'weight_decay': 1e-05, 'batch': 32, 'micro': 8}, 'LSTM': {'lr': 0.001, 'decay': 0.97, 'weight_decay': 1e-05, 'batch': 64, 'micro': 32}}}
INPUT_DIM = 17


class ExponentialLagrangeIntegral:
    @staticmethod
    def coefficients(dt,rate):
        z=dt*rate
        small=torch.abs(z)<1e-3
        safe=torch.where(small,torch.ones_like(z),z)
        a=(-torch.expm1(-z)-z*torch.exp(-z))/safe.square()
        b=(z+torch.expm1(-z))/safe.square()
        a_s=0.5-z/3+z.square()/8-z.pow(3)/30+z.pow(4)/144
        b_s=0.5-z/6+z.square()/24-z.pow(3)/120+z.pow(4)/720
        return torch.where(small,a_s,a),torch.where(small,b_s,b)
    @staticmethod
    def foh(m,u_prev,u_now,dt,rate):
        a,b=ExponentialLagrangeIntegral.coefficients(dt,rate)
        return torch.exp(-rate*dt)*m+dt*(a*u_prev+b*u_now)

class LIMCell(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(d+h,CFG['backbone_width']),nn.SiLU(),nn.Dropout(CFG['backbone_dropout']),
                                    nn.Linear(CFG['backbone_width'],CFG['backbone_width']),nn.SiLU())
        W=CFG['backbone_width']
        self.candidate_a=nn.Linear(W,h);self.candidate_b=nn.Linear(W,h)
        self.time_a=nn.Linear(W,h);self.time_b=nn.Linear(W,h)
        self.log_rate=nn.Parameter(torch.zeros(h))
    def forward(self,x_now,x_prev,dt,h,m):
        features_now=self.backbone(torch.cat([x_now,h],dim=-1))
        features_prev=self.backbone(torch.cat([x_prev,h],dim=-1))
        a=torch.tanh(self.candidate_a(features_now))
        b=torch.tanh(self.candidate_b(features_now))
        u_now=torch.tanh(self.time_a(features_now))
        u_prev=torch.tanh(self.time_a(features_prev))
        rate=(F.softplus(self.log_rate)+1e-5).view(1,-1)
        new_m=ExponentialLagrangeIntegral.foh(m,u_prev,u_now,dt,rate)
        gate=torch.sigmoid(new_m+self.time_b(features_now))
        new_h=(1-gate)*a+gate*b
        return new_h,new_m

class ALIMCfCRegressor(nn.Module):
    """Adaptive-rate first-order-hold memory, trainable initial state and gated output.

    Derived from the supplied LIM base; checkpoint-incompatible with LIM_CfC.
    Rate modulation is local in time, and output gate initializes to 1.
    """
    def __init__(self):
        super().__init__()
        h=CFG['hidden']
        self.cell=LIMCell(INPUT_DIM,h)
        self.initial_hidden=nn.Parameter(torch.zeros(1,h))
        self.initial_memory=nn.Parameter(torch.zeros(1,h))
        self.rate_adapter=nn.Linear(CFG['backbone_width'],h)
        self.hidden_head=nn.Linear(h,1)
        self.memory_head=nn.Linear(h,1)
        self.correction_gate=nn.Linear(INPUT_DIM+h+1,1)
        nn.init.zeros_(self.rate_adapter.weight);nn.init.zeros_(self.rate_adapter.bias)
        nn.init.zeros_(self.correction_gate.weight);nn.init.zeros_(self.correction_gate.bias)

    def forward(self,x,dt,mask):
        B,T,_=x.shape
        h=self.initial_hidden.expand(B,-1)
        m=self.initial_memory.expand(B,-1)
        previous=x.new_zeros((B,INPUT_DIM))
        ever=torch.zeros((B,1),dtype=torch.bool,device=x.device)
        for t in range(T):
            active=mask[:,t:t+1].bool();x_t=x[:,t,:];gap=dt[:,t,:]
            prior=torch.where(ever,previous,x_t)
            now_features=self.cell.backbone(torch.cat((x_t,h),dim=-1))
            prev_features=self.cell.backbone(torch.cat((prior,h),dim=-1))
            a=torch.tanh(self.cell.candidate_a(now_features))
            b=torch.tanh(self.cell.candidate_b(now_features))
            u_now=torch.tanh(self.cell.time_a(now_features))
            u_prev=torch.tanh(self.cell.time_a(prev_features))
            rate=F.softplus(self.cell.log_rate[None,:]+self.rate_adapter(now_features))+1e-5
            m2=ExponentialLagrangeIntegral.foh(m,u_prev,u_now,gap,rate)
            mix=torch.sigmoid(m2+self.cell.time_b(now_features))
            h2=(1-mix)*a+mix*b
            h=torch.where(active,h2,h)
            m=torch.where(active,m2,m)
            previous=torch.where(active,x_t,previous);ever=ever|active
        base=self.hidden_head(h)+self.memory_head(torch.tanh(m))
        output_features=torch.cat((previous,h,torch.log1p(dt.sum(dim=1))),dim=-1)
        gate=2.0*torch.sigmoid(self.correction_gate(output_features))
        return torch.sigmoid((gate*base).squeeze(-1))
