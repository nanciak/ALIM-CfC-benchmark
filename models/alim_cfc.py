"""ALIM-CfC: Adaptive Analytical Memory Integration.

Reusable implementation of the thesis memory-conditioned recurrent transition.
The original benchmark-specific classes remain available below, unchanged,
for historical experiments and their task-specific prediction heads.
This generic implementation is not a replacement for historical checkpoints.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .walker2d import ALIMCfCWalker
from .nasa_fd001 import ALIMCfCRegressor
from .ptbxl import ALIMECGModel

__all__ = ["foh_coefficients", "ALIMCfCCell", "ALIMCfC",
           "ALIMCfCWalker", "ALIMCfCRegressor", "ALIMECGModel"]


def foh_coefficients(z):
    """Exact FOH coefficients with Taylor expansions near zero."""
    small = z.abs() < 0.05
    safe = torch.where(small, torch.ones_like(z), z)
    a = (-torch.expm1(-z) - z * torch.exp(-z)) / safe.square()
    b = (z + torch.expm1(-z)) / safe.square()
    a_series = 0.5 - z/3 + z.square()/8 - z.pow(3)/30 + z.pow(4)/144
    b_series = 0.5 - z/6 + z.square()/24 - z.pow(3)/120 + z.pow(4)/720
    return torch.where(small, a_series, a), torch.where(small, b_series, b)


class ALIMCfCCell(nn.Module):
    """Solver-free recurrent cell with a dedicated analytical memory.

    Inputs: current and previous observations (B, input_size),
    elapsed duration (B, 1), hidden and memory states (B, hidden_size).
    Returns the updated hidden and analytical memory states.
    Durations must be nonnegative and expressed in consistent time units.
    """

    def __init__(self, input_size, hidden_size=64, backbone_width=256,
                 backbone_layers=2, dropout=0.1, decay_floor=1e-5):
        super().__init__()
        if min(input_size, hidden_size, backbone_width, backbone_layers) < 1:
            raise ValueError("Dimensions and backbone_layers must be positive.")
        if decay_floor <= 0:
            raise ValueError("decay_floor must be positive.")
        self.hidden_size = hidden_size
        self.decay_floor = decay_floor
        layers = []
        width = input_size + hidden_size
        for _ in range(backbone_layers):
            layers.extend([nn.Linear(width, backbone_width), nn.SiLU(),
                           nn.Dropout(dropout)])
            width = backbone_width
        self.backbone = nn.Sequential(*layers)
        self.candidate_a = nn.Linear(width, hidden_size)
        self.candidate_b = nn.Linear(width, hidden_size)
        self.forcing = nn.Linear(width, hidden_size)
        self.gate_bias = nn.Linear(width, hidden_size)
        self.log_rate = nn.Parameter(torch.zeros(hidden_size))
        self.rate_adapter = nn.Linear(width, hidden_size)
        nn.init.zeros_(self.rate_adapter.weight)
        nn.init.zeros_(self.rate_adapter.bias)

    def forward(self, x_now, x_prev, dt, h, m):
        # Shared contextual encoding at both interval endpoints.
        z_now = self.backbone(torch.cat((x_now, h), dim=-1))
        z_prev = self.backbone(torch.cat((x_prev, h), dim=-1))
        u_now = torch.tanh(self.forcing(z_now))
        u_prev = torch.tanh(self.forcing(z_prev))

        # Positive, context-dependent decay, fixed within this interval.
        rate = F.softplus(self.log_rate + self.rate_adapter(z_now))
        rate = rate + self.decay_floor

        # Exact interval solution for affine forcing and constant decay.
        xi = rate * dt
        alpha, beta = foh_coefficients(xi)
        m_next = torch.exp(-xi) * m + dt * (alpha*u_prev + beta*u_now)

        # Analytical memory replaces the affine elapsed-time gate term.
        c1 = torch.tanh(self.candidate_a(z_now))
        c2 = torch.tanh(self.candidate_b(z_now))
        gate = torch.sigmoid(m_next + self.gate_bias(z_now))
        h_next = (1 - gate)*c1 + gate*c2
        return h_next, m_next


class ALIMCfC(nn.Module):
    """Generic sequence model with trainable initial states.

    x: (batch, steps, input_size)
    dt: (batch, steps, 1), nonnegative elapsed durations
    mask: optional (batch, steps), True for valid observations
    Returns raw predictions (batch, steps, output_size).
    Use a task-specific activation or loss as appropriate.
    """

    def __init__(self, input_size, hidden_size=64, output_size=1,
                 backbone_width=256, backbone_layers=2, dropout=0.1,
                 decay_floor=1e-5):
        super().__init__()
        self.cell = ALIMCfCCell(input_size, hidden_size, backbone_width,
                                backbone_layers, dropout, decay_floor)
        self.initial_hidden = nn.Parameter(torch.zeros(1, hidden_size))
        self.initial_memory = nn.Parameter(torch.zeros(1, hidden_size))
        self.readout = nn.Linear(2*hidden_size, output_size)

    def forward(self, x, dt, mask=None):
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError("x must have shape (batch, nonempty steps, features).")
        if dt.shape != (*x.shape[:2], 1):
            raise ValueError("dt must have shape (batch, steps, 1).")
        if mask is not None and mask.shape != x.shape[:2]:
            raise ValueError("mask must have shape (batch, steps).")
        h = self.initial_hidden.expand(x.shape[0], -1)
        m = self.initial_memory.expand(x.shape[0], -1)
        previous = torch.zeros_like(x[:, 0])
        seen = torch.zeros_like(dt[:, 0], dtype=torch.bool)
        outputs = []
        for k in range(x.shape[1]):
            active = (torch.ones_like(seen) if mask is None
                      else mask[:, k:k+1].bool())
            now = torch.where(active, x[:, k], previous)
            gap = torch.where(active, dt[:, k], torch.zeros_like(dt[:, k]))
            prior = torch.where(seen, previous, now)
            h_next, m_next = self.cell(now, prior, gap, h, m)
            h = torch.where(active, h_next, h)
            m = torch.where(active, m_next, m)
            previous = torch.where(active, now, previous)
            seen = seen | active
            outputs.append(self.readout(torch.cat((h, torch.tanh(m)), dim=-1)))
        return torch.stack(outputs, dim=1)
