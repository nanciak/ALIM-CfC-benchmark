# ALIM-CfC: Adaptive Lagrange-Integral Memory for Closed-form Continuous-time Neural Networks

**Research code and reproducible experiments — work in progress**

ALIM-CfC is a research architecture that augments a closed-form continuous-time recurrent model with an **adaptive, time-dependent integral memory state**. The goal is to investigate whether explicit memory integration helps sequence learning when observations are sparse, time intervals vary, or useful information must persist across many steps.

> **Research status:** Experiments, ablations, and independent test evaluations are ongoing. The repository does not yet establish that ALIM-CfC consistently outperforms the original CfC architecture. Results should be treated as preliminary until the final experimental protocol and held-out evaluations are released.

## Overview

Standard closed-form continuous-time neural networks (CfC) model temporal evolution without numerically solving an ODE at every step. ALIM-CfC investigates an additional mechanism: a learned memory that evolves as a function of elapsed time and integrates information from adjacent observations.

The proposed model combines:

- **Closed-form temporal updates** for sequence representation.
- **Lagrange-inspired memory integration** using previous and current learned inputs.
- **Adaptive decay rates** that determine how quickly stored information is forgotten.
- **Memory-conditioned predictions** that combine the hidden representation with the integral memory state.

The central research question is **when, why, and under what temporal conditions explicit adaptive memory improves continuous-time sequence models**.

## Model Formulation

Let $x_t$ denote an observation, $\Delta t_t \geq 0$ the elapsed time since the preceding observation, and $m_t$ the auxiliary memory state.

In the current implementation, the memory update takes the form:

$$
m_t = e^{-\lambda_t\Delta t_t}m_{t-1}
    + \Delta t_t\left[\alpha(z_t)u_{t-1}+\beta(z_t)u_t\right],
\qquad z_t=\lambda_t\Delta t_t,
$$

where:

- $u_{t-1}$ and $u_t$ are learned forcing representations.
- $\lambda_t>0$ is a learned, input-dependent decay rate.
- $\Delta t_t$ represents the elapsed time between consecutive observations.

The integration coefficients are:

$$
\alpha(z)=\frac{1-e^{-z}-ze^{-z}}{z^2},
$$

$$
\beta(z)=\frac{z-1+e^{-z}}{z^2}.
$$

Numerically stable small-$z$ expansions are used in the implementation.

A learned gate combines candidate hidden representations, while a prediction head incorporates both hidden and memory states.

**Scope of the claim:** This describes the implemented update rule. Theoretical properties, novelty relative to prior integral-memory methods, and the contribution of each architectural component are being evaluated.

The repository will include mathematical derivations and ablation studies as they are finalized.

## Benchmarks

ALIM-CfC is evaluated across distinct temporal learning settings.

| Benchmark | Primary Task | Research Focus | Status |
|---|---|---|---|
| **Lorenz-63** | Dynamical forecasting | Chaotic dynamics and sampling interval sensitivity | Extended 300-epoch validation study completed |
| **Walker2D** | Sequential regression | Continuous-control trajectories and temporal dynamics | Initial multi-seed validation completed |
| **NASA C-MAPSS FD001** | Remaining useful life estimation | Degradation modeling and historical information | Preliminary validation completed |
| **PhysioNet 2012** | Mortality classification | Sparse and missing clinical observations | Preliminary multi-seed validation completed |
| **Human Activity Recognition** | Activity classification | Sensor-based sequence representation | Preliminary multi-seed validation completed |
| **USHCN Climate** | Climate forecasting | Missing measurements and irregularly retained observations | Experiment in progress |

Results across different datasets are not directly comparable because evaluation metrics, forecasting horizons, preprocessing methods, and task definitions differ.

The USHCN experiment uses a **USHCN-derived forecasting task** and is not an exact reproduction of published USHCN interpolation protocols.

## Baselines

The proposed ALIM-CfC architecture is compared against established recurrent and continuous-time neural models.

### Closed-form Continuous-time Neural Networks (CfC)

Official implementation from the `ncps` library.

### Liquid Time-constant Networks (LTC)

Official implementation from the `ncps` library.

### Long Short-Term Memory (LSTM)

Standard recurrent neural network baseline.

All models are evaluated under dataset-specific experimental protocols designed to ensure comparable preprocessing, training, and evaluation procedures.

## Experimental Methodology

The research emphasizes reproducibility and controlled comparisons.

The evaluation protocol includes:

1. Identical training, validation, and test partitions across architectures.
2. Preprocessing statistics calculated exclusively from training data.
3. Documented model configurations and hyperparameter tuning procedures.
4. Multiple random seeds for measuring performance variability.
5. Independent test partitions reserved for final evaluation.
6. Checkpoint selection based on validation performance.
7. Reporting of model complexity and computational requirements.

Some earlier experiments use recovered checkpoints. Their compatibility with the final experimental protocols must be verified before reporting definitive baseline comparisons.

## Planned Ablation Studies

Controlled ablation experiments will investigate the contribution of the proposed architectural components.

| Ablation | Research Question |
|---|---|
| **Full ALIM-CfC** | Performance of the complete architecture |
| **Without Integral Memory** | Is the additional memory state necessary? |
| **Fixed Memory Decay** | Does adaptive decay improve performance? |
| **Without Memory-Conditioned Prediction** | Does memory contribute meaningfully to the output? |
| **Without Lagrange-Inspired Integration** | Does the proposed integration rule improve learning? |
| **Parameter-Matched CfC** | Are performance gains explained by increased model capacity? |

These experiments aim to distinguish improvements caused by the adaptive-memory mechanism from those attributable to additional parameters or optimization choices.

## Robustness Experiments

The following experiments are planned to investigate the behavior of ALIM-CfC under challenging temporal conditions.

### Irregular Sampling

Evaluate performance under progressively increasing variability in observation intervals.

### Missing Observations

Investigate predictive robustness as increasing proportions of observations are removed.

### Long-Range Temporal Dependencies

Examine whether adaptive memory improves the preservation of useful historical information.

### Extended Forecasting Horizons

Measure how predictive accuracy changes as forecasting horizons increase.

## Repository Structure

The planned repository organization is:

```text
ALIM-CfC/
├── README.md
├── requirements.txt
│
├── src/
│   └── alim_cfc/
│       └── # Core architecture implementation
│
├── notebooks/
│   ├── lorenz63/
│   ├── walker2d/
│   ├── cmapss_fd001/
│   ├── physionet2012/
│   ├── har/
│   └── ushcn_climate/
│
├── experiments/
│   └── # Experiment configurations and scripts
│
├── results/
│   └── # Verified experimental summaries
│
├── tests/
│   └── # Numerical and reproducibility tests
│
└── docs/
    └── # Mathematical derivations and protocols
```

This directory structure represents the intended organization of the repository.

Initial experiments are maintained as Google Colab notebooks. Reusable modules and standardized experiment scripts will be added as development progresses.

## Running the Experiments

The current experimental workflow uses **Google Colab**.

Once notebooks are uploaded to the repository:

1. Open the desired benchmark notebook in Google Colab.
2. Enable GPU acceleration if available.
3. Install the dependencies specified in the notebook.
4. Mount Google Drive when checkpoint recovery or data caching is required.
5. Review the dataset-specific experimental configuration.
6. Execute the training and validation cells.
7. Resume training from verified checkpoints when supported.

Some experiments download public datasets from official providers.

Dataset licenses, access requirements, and usage restrictions must be respected.

**Private clinical records and large raw datasets should not be committed to this repository.**

## Reproducibility

Final experiment reports will document:

- Dataset versions and sources.
- Training, validation, and test splits.
- Random seeds.
- Data preprocessing and normalization.
- Model hyperparameters.
- Training schedules.
- Checkpoint selection criteria.
- Parameter counts.
- Computational resources.
- Statistical summaries and confidence intervals.

Validation results will be clearly distinguished from independent test results.

For irregular-time-series experiments, the protocol will document how timestamps, observation gaps, and missing values are represented.

## Current Limitations

The research is ongoing, and several limitations remain:

- Final independent test evaluations are incomplete.
- Some baseline experiments are still running.
- Controlled architectural ablations are pending.
- Formal mathematical analysis requires further development.
- Model capacity and computational costs require systematic comparison.
- Performance improvements are not consistent across every benchmark.

These limitations will be investigated before finalizing publication claims.

## Citation

A manuscript and formal citation record are not yet available.

Citation information will be added following the release of a public preprint or publication.

## License

License selection is pending.

Until a license is explicitly added, this README does not grant open-source reuse permissions.

## Project Status

**Active Research — Under Development**

Current activities include:

- ALIM-CfC architecture development.
- Multi-seed benchmark evaluation.
- Continuous-time baseline comparisons.
- Mathematical analysis.
- Controlled architectural ablations.
- Robustness experiments.
- Reproducibility verification.

---

**ALIM-CfC — Investigating adaptive integral memory for continuous-time sequence learning.**
