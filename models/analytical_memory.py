"""Analytical memory operator for ALIM-CfC.

For affine forcing and interval-wise constant positive decay, FOH gives
m_next = exp(-rate*dt)*m + dt*(alpha*u_prev + beta*u_now).
The generic operator below uses the reusable model's coefficient function.
Historical benchmark operators remain exported with their original thresholds.
"""
import torch
from .alim_cfc import foh_coefficients
from .walker2d import ExponentialLagrangeIntegral as WalkerFOH
from .nasa_fd001 import ExponentialLagrangeIntegral as FD001FOH
from .ptbxl import ExponentialLagrangeIntegral as PTBXLFOH

__all__ = ["foh_coefficients", "first_order_hold", "WalkerFOH", "FD001FOH", "PTBXLFOH"]


def first_order_hold(memory, u_prev, u_now, dt, rate):
    """Propagate memory over a nonnegative elapsed interval.

    Inputs are broadcast-compatible tensors; rate is positive.
    Exact for prescribed affine forcing and fixed interval decay, up to
    floating-point error and the near-zero Taylor approximation.
    """
    z = rate * dt
    alpha, beta = foh_coefficients(z)
    return torch.exp(-z) * memory + dt * (alpha*u_prev + beta*u_now)
