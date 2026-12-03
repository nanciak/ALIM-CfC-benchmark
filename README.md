# ALIM-CfC

### Adaptive Analytical Memory Integration for Closed-Form Continuous-Time Neural Networks

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)
![Research](https://img.shields.io/badge/Research-Continuous--Time%20Learning-174A7E)
![Architecture](https://img.shields.io/badge/Architecture-Solver--Free-16856B)
![Status](https://img.shields.io/badge/Status-Research%20Manuscript-orange)

**Nancy Akoum**  
Department of Computer Science and Mathematics  
Lebanese American University, Beirut, Lebanon

---

## Overview

ALIM-CfC (Adaptive Analytical Memory Integration for 
Closed-Form Continuous-Time Neural Networks) introduces 
an explicitly integrated continuous-time memory into 
closed-form recurrent neural architectures.

The proposed architecture combines nonlinear CfC recurrence 
with a dedicated analytical memory governed by context-dependent 
exponential relaxation and exact interval-wise integration 
of latent forcing.

Unlike conventional observation-indexed gated memory, 
ALIM-CfC accumulates historical information over elapsed 
physical time while preserving solver-free computation.

The framework is mathematically characterized and empirically 
evaluated through controlled temporal experiments and three 
application domains:

- Physical state prediction — Walker2D
- Industrial prognostics — NASA C-MAPSS FD001
- Biomedical signal classification — PTB-XL

---

## Architecture

<p align="center">
  <img src="assets/alim_cell.png" width="90%"
       alt="ALIM-CfC Architecture">
</p>

<p align="center">
  <em>ALIM-CfC couples analytical memory propagation with
  nonlinear recurrent interpolation and predictive readout.</em>
</p>

The architecture introduces four complementary mechanisms:

| Mechanism | Function |
|:---|:---|
| Analytical memory | Explicit continuous-time historical accumulation |
| Adaptive decay | Context-dependent retention and forgetting |
| First-order hold | Exact integration of affine latent forcing |
| Memory-conditioned recurrence | Integration of analytical memory into nonlinear prediction |

The analytical memory evolves according to

$$
\frac{d\mathbf{m}(t)}{dt}
=
-\boldsymbol{\lambda}(t)\odot\mathbf{m}(t)
+\mathbf{u}(t).
$$

For interval-wise constant decay and first-order-hold forcing,
the exact memory transition is

$$
\mathbf{m}_k =
\boldsymbol{\rho}_k\odot\mathbf{m}_{k-1}
+
\Delta t_k
\left[
\alpha(\boldsymbol{\xi}_k)\odot\mathbf{u}_k^-
+
\beta(\boldsymbol{\xi}_k)\odot\mathbf{u}_k^+
\right].
$$

where

$$
\boldsymbol{\xi}_k =
\boldsymbol{\lambda}_k\Delta t_k,
\qquad
\boldsymbol{\rho}_k =
e^{-\boldsymbol{\xi}_k}.
$$

The FOH coefficients are

$$
\alpha(z)=\frac{1-(1+z)e^{-z}}{z^2},
$$

$$
\beta(z)=\frac{z-1+e^{-z}}{z^2}.
$$

The resulting memory conditions both the recurrent 
interpolation gate and the predictive representation.

---

## Mathematical Foundations

The analytical memory operator is characterized through 
four principal mathematical properties.

| Property | Mathematical contribution |
|:---|:---|
| Boundedness | Uniform bounds under bounded forcing and strictly positive decay |
| Conditional contraction | Exponential contraction under shared prescribed dynamics |
| Temporal composition | Exact consistency under compatible interval subdivision |
| Forcing approximation | Second-order global FOH approximation for smooth prescribed forcing |

<p align="center">
  <img src="assets/memory_operator.png" width="85%"
       alt="Analytical Memory Operator">
</p>

The mathematical guarantees characterize the analytical
memory operator under the stated forcing and decay assumptions.

---

## Key Results

### Controlled Temporal Learning

ALIM-CfC is evaluated against parameter-matched Mixed-CfC 
to isolate the contribution of analytical accumulation.

| Experimental task | Mixed-CfC | ALIM-CfC | Reduction |
|:---|---:|---:|---:|
| Fixed-rate accumulation RMSE | 0.021111 | **0.007047** | **66.6%** |
| Switching-rate accumulation RMSE | 0.021190 | **0.008292** | **60.9%** |
| Affine forcing RMSE | 0.030272 | **0.013314** | **56.0%** |
| Eightfold refinement discrepancy | 0.288666 | **0.039823** | **86.2%** |

These results demonstrate the effectiveness of analytical
memory for continuous accumulation and temporal refinement.

---

### Cross-Domain Validation

The architecture is evaluated across physical, industrial,
and biomedical prediction tasks.

| Benchmark | Task | Metric | Standard CfC | ALIM-CfC |
|:---|:---|:---|---:|---:|
| Walker2D | Physical prediction | MSE ↓ | 0.578850 | **0.554565** |
| Walker2D | Physical prediction | MAE ↓ | 0.350025 | **0.293408** |
| FD001 | RUL estimation | RMSE ↓ | 17.395 | **14.897** |
| FD001 | Sparse-observation RUL | RMSE ↓ | 17.037 | **13.513** |
| PTB-XL | ECG classification | Macro-AUROC ↑ | 0.8844 | **0.9112** |
| PTB-XL | ECG classification | Macro-AUPRC ↑ | 0.7430 | **0.7904** |

All values are means across five training seeds.
The sparse-observation FD001 comparison uses matched
30% training and evaluation retention.

---

### Statistical Evidence

Application comparisons use crossed bootstrap confidence
intervals over training seeds and held-out experimental units.

| Benchmark | Metric | Improvement | 95% CI |
|:---|:---|---:|:---|
| Walker2D | MSE reduction | 0.0243 | [0.0164, 0.0326] |
| Walker2D | MAE reduction | 0.0566 | [0.0534, 0.0603] |
| FD001 | Overall RMSE reduction | 2.499 | [-0.277, 5.415] |
| FD001 | Sparse-sampling RMSE reduction | 3.524 | [1.172, 6.193] |
| PTB-XL | Macro-AUROC gain | 2.68 pp | [2.22, 3.17] |
| PTB-XL | Macro-AUPRC gain | 4.74 pp | [3.73, 5.76] |

Positive effects favor ALIM-CfC. Confidence intervals
are pointwise. The overall FD001 comparison shows a 
numerical improvement, while its interval includes zero.

---

## Architectural Validation

The experimental framework includes multiple architectural
controls to characterize the contribution of analytical memory.

- Standard CfC
- Capacity-matched CfC
- Residual-head CfC controls
- Mixed-CfC
- Time-aware LSTM
- Liquid Time-Constant Networks (LTC)
- Retrained component ablations
- Fixed and adaptive decay variants
- Zero-order-hold and first-order-hold variants

### Factorial Evaluation

| Integration | Retention | Walker2D MSE ↓ | FD001 RMSE ↓ | PTB-XL AUROC ↑ |
|:---|:---|---:|---:|---:|
| ZOH | Fixed | 0.558124 | 14.791 | 0.9088 |
| ZOH | Adaptive | 0.554932 | **14.501** | **0.9135** |
| FOH | Fixed | 0.561103 | 15.222 | 0.9091 |
| FOH (ALIM-CfC) | Adaptive | **0.554565** | 14.897 | 0.9112 |

Adaptive retention improves mean predictive performance
in all six within-scheme factorial comparisons.

---

## Experimental Benchmarks

### Walker2D — Physical State Prediction

- 400 simulation trajectories
- Trajectory-disjoint training, validation and test partitions
- Irregular observation intervals
- 17-dimensional physical state prediction
- Five independent training seeds

ALIM-CfC achieves:

- **16.18% reduction in test MAE** relative to standard CfC
- Lower trajectory-level MSE on 58 of 60 test trajectories
- **7.38% validation MSE reduction** against matched residual CfC
- Increased prediction accuracy within small absolute-error tolerances

### NASA C-MAPSS FD001 — Industrial Prognostics

- Aircraft engine run-to-failure sensor sequences
- Engine-disjoint training and validation partitions
- Independent official test engines
- Remaining useful life estimation
- Controlled observation-retention experiments

ALIM-CfC achieves:

- **14.4% reduction in mean test RMSE**
- **67.7% observed reduction in near-failure RMSE**
- **33.7% reduction in the asymmetric prognostic score**
- **20.7% statistically supported RMSE reduction**
  under matched 30% observation retention

### PTB-XL — Biomedical Classification

- Twelve-lead electrocardiographic recordings
- Five diagnostic superclasses
- Official patient-disjoint dataset folds
- Shared convolutional feature encoder
- Multi-label classification

ALIM-CfC achieves:

- **+2.68 pp macro-AUROC** over standard CfC
- **+4.74 pp macro-AUPRC** over standard CfC
- **+0.55 pp macro-AUROC** over parameter-matched Mixed-CfC
- **+0.79 pp macro-AUPRC** over parameter-matched Mixed-CfC

---

## Historical Memory Analysis

Beyond predictive performance, the research characterizes
the functional behavior of trained analytical memory through:

- Historical input-gradient propagation
- Learned retention timescales
- Memory-conditioned recurrent interpolation
- Frozen memory interventions
- Representation probes
- Analytical Jacobian verification
- Temporal refinement diagnostics

<p align="center">
  <img src="assets/nasa_historical_gradient.png" width="85%"
       alt="Historical Gradient Sensitivity">
</p>

These investigations characterize how analytical memory
influences historical sensitivity and predictive learning
across application domains.

---

## Computational Efficiency

ALIM-CfC preserves an explicit recurrent transition and does
not require an iterative differential-equation solver.

The analytical memory update requires element-wise exponential
evaluation and algebraic operations for each memory coordinate.

At the reported CPU evaluation batch sizes, ALIM-CfC achieves:

| Benchmark | Speedup relative to six-unfold LTC |
|:---|---:|
| Walker2D | **6.08×** |
| NASA FD001 | **2.88×** |

The additional analytical state introduces computational
overhead relative to standard CfC.

---

## Repository Structure

The following structure describes the planned research release.

```text
ALIM-CfC/
│
├── README.md
├── requirements.txt
├── CITATION.cff
│
├── assets/
│   ├── alim_cell.png
│   ├── memory_operator.png
│   └── nasa_historical_gradient.png
│
├── models/
│   ├── __init__.py
│   ├── alim_cfc.py
│   ├── analytical_memory.py
│   └── baselines.py
│
├── experiments/
│   ├── controlled/
│   ├── walker2d/
│   ├── nasa_fd001/
│   └── ptbxl/
│
├── notebooks/
│   ├── controlled_experiments.ipynb
│   ├── walker2d.ipynb
│   ├── nasa_fd001.ipynb
│   └── ptbxl.ipynb
│
├── configs/
│   ├── walker2d.yaml
│   ├── nasa_fd001.yaml
│   └── ptbxl.yaml
│
├── analysis/
│   ├── statistical_analysis.py
│   ├── historical_gradients.py
│   ├── memory_interventions.py
│   └── representation_probes.py
│
├── results/
│   ├── controlled/
│   ├── walker2d/
│   ├── nasa_fd001/
│   └── ptbxl/
│
├── tests/
│   └── test_analytical_memory.py
│
└── docs/
    ├── thesis.pdf
    └── manuscript.pdf
```

---

## Installation and Reproducibility

The experimental implementation is based on PyTorch.

The installation environment, standalone model implementation,
configuration files, and executable experiment instructions
will be documented as the repository is populated.

The research evaluation uses:

| Setting | Configuration |
|:---|:---|
| Hidden dimension | 64 |
| Analytical memory dimension | 64 |
| Backbone width | 256 |
| Backbone layers | 2 |
| Backbone dropout | 0.10 |
| Positive decay floor | 1e-5 |
| Maximum training epochs | 50 |
| Training seeds | 5 |

Benchmark-specific configurations will be provided in
the corresponding experiment directories.

---

## Datasets

The original datasets are maintained by their respective
providers and are not redistributed by this repository.

| Dataset | Application |
|:---|:---|
| Walker2D | Physical state prediction |
| NASA C-MAPSS FD001 | Aircraft engine prognostics |
| PTB-XL | Multi-label ECG classification |

Dataset preparation and access instructions will accompany
the corresponding experimental implementations.

---

## Research Documents

The project includes two complementary research documents:

- **Full Master's Thesis:** Mathematical development,
  comprehensive experimental evaluation, architectural
  attribution, and mechanistic analysis.

- **Research Manuscript:** Publication-oriented presentation
  of the principal mathematical and empirical contributions.

Document links will be activated when the files are released.

---

## Citation

If you use ALIM-CfC in your research, please cite the
associated master's thesis or research manuscript.

```bibtex
@mastersthesis{akoum2026alimcfc,
  author = {Akoum, Nancy},
  title  = {ALIM-CfC: Adaptive Analytical Memory Integration
            for Closed-Form Continuous-Time Neural Networks:
            Mathematical Foundations, Temporal Consistency,
            and Cross-Domain Validation},
  school = {Lebanese American University},
  year   = {2026}
}
```

Publication metadata will be updated upon formal publication.

---

## License

The repository license will be specified upon release.

---

## Acknowledgments

This research was conducted at the Lebanese American
University as part of the Master of Science in Data Science
program.

---

<p align="center">
  <strong>ALIM-CfC</strong><br>
  Analytical Memory · Adaptive Retention · Temporal Consistency
</p>
