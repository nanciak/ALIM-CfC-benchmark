# ALIM-CfC

**Adaptive Analytical Memory Integration for Closed-Form Continuous-Time Neural Networks**

Nancy Akoum · Lebanese American University

ALIM-CfC couples nonlinear CfC recurrence with an analytically integrated memory governed by context-dependent exponential relaxation and first-order-hold latent forcing. The memory conditions recurrent interpolation and predictive readout while preserving solver-free computation.

## Mathematical formulation

$$
\dot{\mathbf m}(t)=-\boldsymbol\lambda(t)\odot\mathbf m(t)+\mathbf u(t).
$$

For prescribed interval-wise constant decay and affine forcing, the memory transition is exact. The operator admits boundedness, conditional contraction, compatible subdivision consistency, and second-order FOH approximation for smooth prescribed forcing.


