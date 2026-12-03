"""ALIM-CfC for Walker2D physical state prediction.

Historical benchmark implementation (17-dimensional observations).
The adaptive model encodes both endpoints with the shared backbone,
computes bounded forcing and positive contextual decay, integrates memory
using FOH, and conditions candidate interpolation on the integrated state.
Its gated residual readout combines the hidden and analytical states.
The LIM classes are retained as the fixed-rate base implementation.
Parameter names, numerical branches and forward computations are preserved.
"""
import torch
from torch import nn
from torch.nn import functional as F

INPUT_DIM = 17


class ExponentialLagrangeIntegral:
    @staticmethod
    def coefficients(dt, rate):
        z = dt * rate
        small = z.abs() < 0.05
        safe_z = torch.where(small, torch.ones_like(z), z)
        ez = torch.exp(-z)
        a_exact = (-torch.expm1(-z) - z * ez) / safe_z.square()
        b_exact = (z + torch.expm1(-z)) / safe_z.square()
        a_series = .5-z/3+z.square()/8-z.pow(3)/30+z.pow(4)/144
        b_series = .5-z/6+z.square()/24-z.pow(3)/120+z.pow(4)/720
        return torch.where(small, a_series, a_exact), torch.where(small, b_series, b_exact)

    @classmethod
    def first_order_hold(cls, memory, u_prev, u_now, dt, rate):
        alpha, beta = cls.coefficients(dt, rate)
        return torch.exp(-rate*dt)*memory + dt*(alpha*u_prev+beta*u_now)

class LIMCfCCell(nn.Module):
    # FROZEN former QIMCfCCell architecture; only its public-facing name is changed.
    def __init__(self):
        super().__init__()
        layers=[]; d=INPUT_DIM+64
        for i in range(2):
            layers += [nn.Linear(d,256),nn.SiLU(),nn.Dropout(.10)]
            d=256
        self.backbone=nn.Sequential(*layers)
        self.ff1=nn.Linear(256,64)
        self.ff2=nn.Linear(256,64)
        self.time_a=nn.Linear(256,64)
        self.time_b=nn.Linear(256,64)
        self.log_rate=nn.Parameter(torch.full((64,),-1.))
        nn.init.normal_(self.time_a.weight,std=.02)
        nn.init.zeros_(self.time_a.bias)
        nn.init.zeros_(self.time_b.bias)

    def features(self,x,h):
        return self.backbone(torch.cat((x,h),dim=-1))

    def forward(self,x_now,x_prev,dt,h,m):
        now=self.features(x_now,h)
        prev=self.features(x_prev,h)
        c1=torch.tanh(self.ff1(now))
        c2=torch.tanh(self.ff2(now))
        u_now=torch.tanh(self.time_a(now))
        u_prev=torch.tanh(self.time_a(prev))
        rate=(F.softplus(self.log_rate)+1e-5)[None,:]
        next_m=ExponentialLagrangeIntegral.first_order_hold(m,u_prev,u_now,dt,rate)
        gate=torch.sigmoid(next_m+self.time_b(now))
        next_h=(1-gate)*c1+gate*c2
        return next_h,next_m

class LIMCfCWalker(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=LIMCfCCell()
        self.hidden_head=nn.Linear(64,INPUT_DIM)
        self.memory_head=nn.Linear(64,INPUT_DIM)
        for head in (self.hidden_head,self.memory_head):
            nn.init.normal_(head.weight,mean=0.,std=.01)
            nn.init.zeros_(head.bias)

    def forward(self,x,dt):
        b,t,d=x.shape
        assert d==INPUT_DIM and dt.shape==(b,t,1)
        h=x.new_zeros(b,64);m=x.new_zeros(b,64)
        out=[]
        for k in range(t):
            now=x[:,k,:];prev=x[:,k-1,:] if k else now
            h,m=self.cell(now,prev,dt[:,k,:],h,m)
            out.append(now+self.hidden_head(h)+self.memory_head(torch.tanh(m)))
        return torch.stack(out,dim=1)

class ALIMCfCWalker(LIMCfCWalker):
    """Adaptive analytical memory with gated residual next-state prediction."""
    def __init__(self):
        super().__init__()
        hidden = self.hidden_head.in_features
        outputs = self.hidden_head.out_features
        self.initial_hidden = nn.Parameter(torch.zeros(1, hidden))
        self.initial_memory = nn.Parameter(torch.zeros(1, hidden))
        self.correction_gate = nn.Linear(outputs + hidden + 1, outputs)
        nn.init.zeros_(self.correction_gate.weight)
        nn.init.zeros_(self.correction_gate.bias)
        with torch.random.fork_rng(devices=[]):
            self.rate_adapter = nn.Linear(self.cell.time_a.in_features, hidden)
        nn.init.zeros_(self.rate_adapter.weight)
        nn.init.zeros_(self.rate_adapter.bias)

    def forward(self, x, dt):
        h = self.initial_hidden.expand(x.shape[0], -1)
        m = self.initial_memory.expand(x.shape[0], -1)
        outputs = []
        for t in range(x.shape[1]):
            now = x[:, t, :]
            previous = x[:, t - 1, :] if t else now
            gap = dt[:, t, :]
            now_features = self.cell.features(now, h)
            previous_features = self.cell.features(previous, h)
            c1 = torch.tanh(self.cell.ff1(now_features))
            c2 = torch.tanh(self.cell.ff2(now_features))
            u_now = torch.tanh(self.cell.time_a(now_features))
            u_previous = torch.tanh(self.cell.time_a(previous_features))
            rate = F.softplus(
                self.cell.log_rate.unsqueeze(0) + self.rate_adapter(now_features)
            ) + 1e-5
            m = ExponentialLagrangeIntegral.first_order_hold(
                m, u_previous, u_now, gap, rate
            )
            mixing_gate = torch.sigmoid(m + self.cell.time_b(now_features))
            h = (1 - mixing_gate) * c1 + mixing_gate * c2
            correction = self.hidden_head(h) + self.memory_head(torch.tanh(m))
            gate_features = torch.cat([now, h, torch.log1p(gap)], dim=-1)
            output_gate = 2 * torch.sigmoid(self.correction_gate(gate_features))
            outputs.append(now + output_gate * correction)
        return torch.stack(outputs, dim=1)
