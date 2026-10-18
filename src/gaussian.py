"""Recursive retraining of a 1-D Gaussian with an optional verifier and real-data mixing."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import truncnorm

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def simulate(mu_0, sigma_0, n_samples, n_generations, n_trials,
             use_verifier=False, radius=1.0, real_frac=0.0, seed=0):
    """Returns (mus, sigmas2), each of shape (n_trials, n_generations + 1).

    Each generation fits a Gaussian to n_samples points: round(real_frac * n_samples)
    fresh draws from N(mu_0, sigma_0^2) and the rest drawn from the previous fit.
    With the verifier on, synthetic draws outside [mu_0 - radius, mu_0 + radius] are
    rejected. Sampling from the truncated normal gives the same result as rejection
    sampling without throwing draws away.
    """
    rng = np.random.default_rng(seed)
    n_real = round(real_frac * n_samples)
    n_synth = n_samples - n_real
    shape = (n_trials, n_synth)

    mus = np.empty((n_trials, n_generations + 1))
    sigmas2 = np.empty((n_trials, n_generations + 1))
    mus[:, 0] = mu_0
    sigmas2[:, 0] = sigma_0 ** 2
    lo, hi = mu_0 - radius, mu_0 + radius

    for t in range(n_generations):
        mu = mus[:, t, None]
        sigma = np.sqrt(sigmas2[:, t, None])

        if use_verifier:
            # truncnorm takes its bounds in standard units
            a = np.broadcast_to((lo - mu) / sigma, shape)
            b = np.broadcast_to((hi - mu) / sigma, shape)
            synth = truncnorm.rvs(a, b, loc=np.broadcast_to(mu, shape),
                                  scale=np.broadcast_to(sigma, shape), random_state=rng)
        else:
            synth = rng.normal(mu, sigma, size=shape)

        real = rng.normal(mu_0, sigma_0, size=(n_trials, n_real))
        batch = np.concatenate([synth, real], axis=1)

        mus[:, t + 1] = batch.mean(axis=1)
        sigmas2[:, t + 1] = batch.var(axis=1, ddof=1)

    return mus, sigmas2


def save_mean_median_plot(sigmas2, filename):
    gens = np.arange(sigmas2.shape[1])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(gens, sigmas2.mean(axis=0), color="C0", label="mean over trials")
    ax.plot(gens, np.median(sigmas2, axis=0), color="C1", label="median over trials")
    ax.set_yscale("log")
    ax.set_xlabel("generation")
    ax.set_ylabel(r"$\hat\sigma_t^2$ (log scale)")
    ax.legend()
    fig.tight_layout()

    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)
