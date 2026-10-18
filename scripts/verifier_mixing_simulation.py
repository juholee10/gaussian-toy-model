"""Figure 1c: fixed-radius verifier plus 10% fresh real data every generation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gaussian

MU_0 = 0.0
SIGMA_0 = 1.0
N_SAMPLES = 50
N_GENERATIONS = 200
N_TRIALS = 500
RADIUS = 1.0
REAL_FRAC = 0.1

_, sigmas2 = gaussian.simulate(MU_0, SIGMA_0, N_SAMPLES, N_GENERATIONS, N_TRIALS,
                               use_verifier=True, radius=RADIUS, real_frac=REAL_FRAC, seed=0)
gaussian.save_mean_median_plot(sigmas2, "figure1c_verifier_mixing.png")
