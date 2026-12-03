# ALIM-CfC

**Adaptive Analytical Memory Integration for Closed-Form Continuous-Time Neural Networks**

Nancy Akoum · Lebanese American University

ALIM-CfC couples nonlinear CfC recurrence with an analytically integrated memory governed by context-dependent exponential relaxation and first-order-hold latent forcing. The memory conditions recurrent interpolation and predictive readout while preserving solver-free computation.

## Mathematical formulation

$$
\dot{\mathbf m}(t)=-\boldsymbol\lambda(t)\odot\mathbf m(t)+\mathbf u(t).
$$

For prescribed interval-wise constant decay and affine forcing, the memory transition is exact. The operator admits boundedness, conditional contraction, compatible subdivision consistency, and second-order FOH approximation for smooth prescribed forcing.

## Reported research results

| Benchmark | Metric | CfC | ALIM-CfC |
|---|---|---:|---:|
| Walker2D | Test MAE | 0.350025 | **0.293408** |
| FD001 | Mean test RMSE | 17.395 | **14.897** |
| PTB-XL | Macro-AUROC | 0.8844 | **0.9112** |
| PTB-XL | Macro-AUPRC | 0.7430 | **0.7904** |

These are manuscript-reported results, not results reproduced by this release. The overall FD001 interval includes zero. Matched residual Walker2D comparisons are validation results.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

```python
import torch
from models import ALIMCfCWalker
model = ALIMCfCWalker().eval()
x = torch.randn(2, 64, 17)
dt = torch.ones(2, 64, 1)
with torch.no_grad():
    predictions = model(x, dt)
```

The three benchmark-specific model implementations preserve original parameter names and numerical branches. Random-input tests check numerical behavior and parameter counts, not trained predictive accuracy.

## Repository layout

| Directory | Contents |
|---|---|
| `models/` | Extracted original ALIM architectures and FOH operators |
| `notebooks/` | Original experimental notebooks, outputs cleared |
| `configs/` | Recovered benchmark settings |
| `experiments/` | Benchmark instructions and controlled-study staging |
| `tests/` | Operator and model smoke tests |
| `docs/` | Thesis and article LaTeX sources |
| `assets/` | Corrected historical gradient figure |
| `results/`, `analysis/` | Reserved for verified results and analysis code |

## Reproducibility status

This is a starter research release. The original notebooks contain historical Google Colab paths, test-lock controls, and earlier experiment versions (including the two-unfold PTB-XL LTC). Review these before execution. Final checkpoints, final baseline/control scripts, dataset hashes, controlled-study notebooks, and numerical result archives are not bundled. The model modules are not yet verified against final saved checkpoints. The LaTeX sources require the original bibliography and figure assets to compile fully.

## Citation and license

See `CITATION.cff`. Manuscript publication status and license remain to be finalized before public release. Datasets and model checkpoints are not redistributed.
