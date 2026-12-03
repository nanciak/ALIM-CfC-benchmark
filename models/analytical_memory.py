"""Original FOH operators; preserve benchmark-specific numerical thresholds."""
from .walker2d import ExponentialLagrangeIntegral as WalkerFOH
from .nasa_fd001 import ExponentialLagrangeIntegral as FD001FOH
from .ptbxl import ExponentialLagrangeIntegral as PTBXLFOH
