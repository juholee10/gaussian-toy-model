# Modeling Diversity Decay in Synthetic Retraining: Gaussian Simulation

Code for the Gaussian simulation in **"Modeling Diversity Decay in Synthetic Retraining"** by Juho Lee.

**Status:** under review at the [Journal of Youth Impact](https://journaljyi.org).
**Paper:** [project page](https://juholee10.github.io/publication/2026-diversity-decay) · [PDF (LaTeX version)](https://juholee10.github.io/files/DiversityDecayTex.pdf) · [PDF (Word version)](https://juholee10.github.io/files/DiversityDecayWord.pdf)

The CVAE/MNIST experiments are in a separate repository, [diversity-decay-synthetic-retraining](https://github.com/juholee10/diversity-decay-synthetic-retraining).

## About the paper

When generative models are retrained on their own synthetic data, the outputs drift away from the real distribution over generations. This is known as model collapse. Most work on collapse measures fidelity (how realistic the samples are). This paper looks at **diversity** separately and asks whether it decays in a predictable way.

This repository covers the first of the paper's two settings. Each generation refits a 1-D Gaussian to samples drawn from the previous generation's fit. The estimated variance is a martingale, so its expected value stays at σ₀², but it still converges to zero almost surely (Doob's martingale convergence theorem plus the strong law of large numbers on log-variance). The simulations check this and then add a verifier and real-data mixing.

### Main findings from the simulation

All runs use μ₀ = 0, σ₀ = 1, 50 samples per generation, 200 generations and 500 trials.

- **Without a verifier, the median collapses while the mean stays near σ₀².** Most trials go to zero, and a few trials with large variance hold the average up.
- **A fixed-radius verifier makes the mean decay too.** Rejecting samples outside a fixed window shrinks the variance every generation, so the martingale property no longer holds.
- **Adding 10% real data each generation stops the collapse.** The mean and median both settle at about 0.28, which is stable but far below σ₀² = 1.

## Experiments

| Script | Paper setting | Training data for each generation |
|---|---|---|
| `scripts/unfiltered_simulation.py` | No verifier (Figure 1a) | 50 samples from the previous fit |
| `scripts/verifier_simulation.py` | Verifier (Figure 1b) | 50 samples from the previous fit, all inside [μ₀ − 1, μ₀ + 1] |
| `scripts/verifier_mixing_simulation.py` | Verifier + real-data mixing (Figure 1c) | 45 filtered samples + 5 fresh samples from N(μ₀, σ₀²) |

The verifier keeps only synthetic samples within a fixed distance r = 1 of the true mean μ₀. The window does not change with the current variance. Instead of drawing and rejecting, the code samples directly from the truncated normal, which gives the same distribution.

## Setup

```bash
pip install -r requirements.txt
```

Needs Python 3.9+. No GPU is needed.

## Running

```bash
python scripts/unfiltered_simulation.py
python scripts/verifier_simulation.py
python scripts/verifier_mixing_simulation.py
```

Each script finishes in a few seconds. Settings are the constants at the top of each script. All runs use seed 0.

Each script saves a plot of the mean and median variance across trials to `results/`:

- `figure1a_unfiltered.png`
- `figure1b_verifier.png`
- `figure1c_verifier_mixing.png`

## Code layout

```
scripts/   the three Figure 1 runs
src/
  gaussian.py   simulation loop and the mean/median plot
```

## Acknowledgements

The verifier setup follows Yi et al., [*Escaping Model Collapse via Synthetic Data Verification*](https://arxiv.org/abs/2510.16657). This work was done through the Seoul Research Program, mentored by Professor Haifeng Xu (University of Chicago), with guidance from TA Bin Yu.
