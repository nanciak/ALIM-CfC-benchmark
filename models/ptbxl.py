"""ALIM-CfC for PTB-XL multi-label ECG classification.

Historical benchmark implementation: a four-layer CNN encodes 12-lead
ECGs into temporal tokens; ALIMCore integrates bounded endpoint forcing
with context-dependent decay and conditions recurrent interpolation on
the resulting analytical memory. The gated readout returns five logits,
one per diagnostic superclass, before any sigmoid activation.
Parameter names, numerical branches and forward computations are preserved.
"""
import torch
from torch import nn
from torch.nn import functional as F

CFG = {'dataset': 'PTB_XL_1.0.3', 'model_protocol': 'V3_CNN100Hz_4Models_5Seeds_OfficialFastLTC', 'classes': ['NORM', 'MI', 'STTC', 'CD', 'HYP'], 'seeds': [0, 1, 2, 3, 4], 'sample_hz': 100, 'record_length': 1000, 'leads': 12, 'cnn_dim': 32, 'hidden': 64, 'backbone_units': 256, 'backbone_layers': 2, 'backbone_dropout': 0.1, 'max_epochs': 50, 'patience': 12, 'min_delta': 0.00025, 'batch_size': 64, 'micro_batch': 16, 'eval_batch': 64, 'grad_clip': 1.0, 'weight_decay': 1e-05, 'lr_alim': 0.0007, 'lr_cfc': 0.0005, 'lr_ltc': 0.0005, 'lr_lstm': 0.0005, 'lr_factor': 0.5, 'lr_patience': 4, 'min_lr': 1e-05, 'run_models': ['ALIM_CfC', 'Official_CfC', 'Fast_LTC', 'LSTM'], 'primary_metric': 'validation_macro_AUROC', 'test_locked': True, 'normalization': 'train_only_per_lead_zscore_clip8', 'augmentations': 'none'}
classes = CFG["classes"]


class ECGStem(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.Sequential(
   nn.Conv1d(12,32,9,stride=2,padding=4),nn.GELU(),
   nn.Conv1d(32,32,7,stride=2,padding=3),nn.GELU(),
   nn.Conv1d(32,32,5,stride=2,padding=2),nn.GELU(),
   nn.Conv1d(32,32,5,stride=2,padding=2),nn.GELU())
 def forward(self,x):return self.layers(x.transpose(1,2)).transpose(1,2).contiguous()

class ExponentialLagrangeIntegral:
 @staticmethod
 def coefficients(dt,rate):
  z=dt*rate;small=torch.abs(z)<1e-3
  safe=torch.where(small,torch.ones_like(z),z)
  a=(-torch.expm1(-z)-z*torch.exp(-z))/safe.square()
  b=(z+torch.expm1(-z))/safe.square()
  a_s=.5-z/3+z.square()/8-z.pow(3)/30+z.pow(4)/144
  b_s=.5-z/6+z.square()/24-z.pow(3)/120+z.pow(4)/720
  return torch.where(small,a_s,a),torch.where(small,b_s,b)
 @staticmethod
 def foh(m,u_prev,u_now,dt,rate):
  a,b=ExponentialLagrangeIntegral.coefficients(dt,rate)
  return torch.exp(-rate*dt)*m+dt*(a*u_prev+b*u_now)

class LIMCell(nn.Module):
 def __init__(self,d,h):
  super().__init__();w=CFG['backbone_units']
  self.backbone=nn.Sequential(nn.Linear(d+h,w),nn.SiLU(),nn.Dropout(CFG['backbone_dropout']),
                              nn.Linear(w,w),nn.SiLU())
  self.candidate_a=nn.Linear(w,h);self.candidate_b=nn.Linear(w,h)
  self.time_a=nn.Linear(w,h);self.time_b=nn.Linear(w,h)
  self.log_rate=nn.Parameter(torch.zeros(h))

class ALIMCore(nn.Module):
 """Adaptive FOH recurrence and memory-conditioned diagnostic logits."""
 def __init__(self):
  super().__init__();h=CFG['hidden'];d=CFG['cnn_dim'];c=len(classes)
  self.cell=LIMCell(d,h);self.initial_hidden=nn.Parameter(torch.zeros(1,h))
  self.initial_memory=nn.Parameter(torch.zeros(1,h))
  self.rate_adapter=nn.Linear(CFG['backbone_units'],h)
  self.hidden_head=nn.Linear(h,c);self.memory_head=nn.Linear(h,c)
  self.correction_gate=nn.Linear(d+h+1,c)
  nn.init.zeros_(self.rate_adapter.weight);nn.init.zeros_(self.rate_adapter.bias)
  nn.init.zeros_(self.correction_gate.weight);nn.init.zeros_(self.correction_gate.bias)
 def forward(self,x,dt):
  batch,steps,_=x.shape;h=self.initial_hidden.expand(batch,-1);m=self.initial_memory.expand(batch,-1)
  prior=x[:,0,:]
  for t in range(steps):
   now=x[:,t,:];gap=dt[:,t,:]
   nowf=self.cell.backbone(torch.cat((now,h),-1))
   prevf=self.cell.backbone(torch.cat((prior,h),-1))
   a=torch.tanh(self.cell.candidate_a(nowf));b=torch.tanh(self.cell.candidate_b(nowf))
   u_now=torch.tanh(self.cell.time_a(nowf));u_prev=torch.tanh(self.cell.time_a(prevf))
   rate=F.softplus(self.cell.log_rate[None,:]+self.rate_adapter(nowf))+1e-5
   m=ExponentialLagrangeIntegral.foh(m,u_prev,u_now,gap,rate)
   mix=torch.sigmoid(m+self.cell.time_b(nowf))
   h=(1-mix)*a+mix*b
   prior=now
  base=self.hidden_head(h)+self.memory_head(torch.tanh(m))
  feature=torch.cat((prior,h,torch.log1p(dt.sum(1))),-1)
  return 2*torch.sigmoid(self.correction_gate(feature))*base

class ALIMECGModel(nn.Module):
    """ALIM branch of the original ECGModel wrapper."""
    def __init__(self):
        super().__init__()
        self.stem = ECGStem()
        self.recurrence = ALIMCore()
    def forward(self, x):
        seq = self.stem(x)
        dt = seq.new_full((seq.shape[0], seq.shape[1], 1), 16.0 / CFG["sample_hz"])
        return self.recurrence(seq, dt)
