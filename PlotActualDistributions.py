"""
Plot exact configured distributions used by BCaSimulation.

This script does NOT use sampling or KDE. It draws closed-form distributions:
- Baseline: exact beta-mixture PDF
- Degradation: exact mixture PDF for continuous parts + exact point mass at 0
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, gamma

# Output settings for this plotting script
OUTPUT_FILENAME = "actual_configured_distributions.png"
SIM_N = 200_000
SIM_SEED = 42

def baseline_pdf(x, config):
    easy_fraction = config.get("EASY_FRACTION", 0.75)
    easy_beta = config.get("EASY_BETA", (18, 2))
    hard_beta = config.get("HARD_BETA", (1.3, 6))
    hard_fraction = 1.0 - easy_fraction
    return (
        easy_fraction * beta.pdf(x, *easy_beta)
        + hard_fraction * beta.pdf(x, *hard_beta)
    )

def degradation_continuous_pdf(x, config):
    """
    Exact continuous PDF for configured degradation mixture in fraction units.
    """
    improve_fraction = config.get("IMPROVE_FRACTION", 0.15)
    moderate_fraction = config.get("MODERATE_FRACTION", 0.43)
    extreme_fraction = config.get("EXTREME_FRACTION", 0.02)
    neg_shape = config.get("NEG_SHAPE", 2.0)
    neg_scale = config.get("NEG_SCALE", 5.0)
    pos_shape = config.get("POS_SHAPE", 1.5)
    pos_scale = config.get("POS_SCALE", 8.0)
    extreme_low_pp = config.get("EXTREME_LOW_PP", 35)
    extreme_high_pp = config.get("EXTREME_HIGH_PP", 60)

    x = np.asarray(x)
    pdf = np.zeros_like(x, dtype=float)

    # Improvement component
    neg_mask = x < 0
    y_neg = -100.0 * x[neg_mask]
    pdf[neg_mask] += improve_fraction * gamma.pdf(y_neg, a=neg_shape, scale=neg_scale) * 100.0

    # Moderate degradation component
    pos_mask = x > 0
    y_pos = 100.0 * x[pos_mask]
    pdf[pos_mask] += moderate_fraction * gamma.pdf(y_pos, a=pos_shape, scale=pos_scale) * 100.0

    # Extreme uniform component
    low = extreme_low_pp / 100.0
    high = extreme_high_pp / 100.0
    uni_mask = (x >= low) & (x <= high)
    if high > low:
        pdf[uni_mask] += extreme_fraction / (high - low)

    return pdf

def validate_configuration(config):
    zero_f = config.get("ZERO_FRACTION", 0.40)
    improve_f = config.get("IMPROVE_FRACTION", 0.15)
    moderate_f = config.get("MODERATE_FRACTION", 0.43)
    extreme_f = config.get("EXTREME_FRACTION", 0.02)
    frac_sum = zero_f + improve_f + moderate_f + extreme_f
    if not np.isclose(frac_sum, 1.0, atol=1e-9):
        raise ValueError(
            "Degradation fractions must sum to 1.0. "
            f"Got {frac_sum:.6f}."
        )

def simulate_from_configuration(config, n=SIM_N, seed=SIM_SEED):
    rng = np.random.default_rng(seed)
    
    easy_fraction = config.get("EASY_FRACTION", 0.75)
    easy_beta = config.get("EASY_BETA", (18, 2))
    hard_beta = config.get("HARD_BETA", (1.3, 6))
    zero_fraction = config.get("ZERO_FRACTION", 0.40)
    improve_fraction = config.get("IMPROVE_FRACTION", 0.15)
    moderate_fraction = config.get("MODERATE_FRACTION", 0.43)
    neg_shape = config.get("NEG_SHAPE", 2.0)
    neg_scale = config.get("NEG_SCALE", 5.0)
    pos_shape = config.get("POS_SHAPE", 1.5)
    pos_scale = config.get("POS_SCALE", 8.0)
    extreme_low_pp = config.get("EXTREME_LOW_PP", 35)
    extreme_high_pp = config.get("EXTREME_HIGH_PP", 60)

    is_easy = rng.random(n) < easy_fraction
    baseline = np.where(
        is_easy,
        rng.beta(*easy_beta, size=n),
        rng.beta(*hard_beta, size=n),
    )

    u = rng.random(n)
    degradation = np.zeros(n)

    t0 = zero_fraction
    t1 = t0 + improve_fraction
    t2 = t1 + moderate_fraction

    improve_mask = (u >= t0) & (u < t1)
    moderate_mask = (u >= t1) & (u < t2)
    extreme_mask = u >= t2

    degradation[improve_mask] = -rng.gamma(neg_shape, neg_scale, improve_mask.sum()) / 100.0
    degradation[moderate_mask] = rng.gamma(pos_shape, pos_scale, moderate_mask.sum()) / 100.0
    degradation[extreme_mask] = rng.uniform(
        extreme_low_pp,
        extreme_high_pp,
        extreme_mask.sum(),
    ) / 100.0

    return baseline, degradation

def plot_exact_distributions(config, output_dir, show_plot=False):
    validate_configuration(config)
    sim_baseline, sim_degradation = simulate_from_configuration(config)
    sim_deg_pp = sim_degradation * 100.0

    x_base = np.linspace(1e-6, 1 - 1e-6, 1200)
    y_base = baseline_pdf(x_base, config)

    x_deg = np.linspace(-0.30, 0.90, 1600)
    y_deg_pp = degradation_continuous_pdf(x_deg, config) / 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Baseline exact PDF
    ax = axes[0]
    ax.hist(
        sim_baseline,
        bins=50,
        density=True,
        color="lightskyblue",
        alpha=0.6,
        edgecolor="white",
        label=f"Simulated values (n={SIM_N:,})",
    )
    ax.plot(x_base, y_base, color="navy", linewidth=2.2, label="Exact mixture PDF")
    ax.set_xlim(0, 1)
    ax.set_title("Baseline Distribution (Exact)")
    ax.set_xlabel("Resolve Rate")
    ax.set_ylabel("Density")
    ax.legend()

    # Degradation exact mixture
    ax = axes[1]
    hist_density, _, _ = ax.hist(
        sim_deg_pp,
        bins=80,
        range=(-30, 90),
        density=True,
        color="mistyrose",
        alpha=0.8,
        edgecolor="white",
        label=f"Simulated values (n={SIM_N:,})",
    )
    hist_peak = float(np.max(hist_density)) if hist_density.size else 0.0
    line_cap = max(1.25 * hist_peak, 0.05)
    y_deg_display = np.clip(np.nan_to_num(y_deg_pp, posinf=line_cap, nan=0.0), 0.0, line_cap)
    ax.plot(
        x_deg * 100.0,
        y_deg_display,
        color="darkred",
        linewidth=2.2,
        label="Exact continuous PDF (clipped near 0)",
    )

    zero_fraction = config.get("ZERO_FRACTION", 0.40)
    ax.vlines(0.0, 0.0, line_cap, color="black", linewidth=2.0, label=f"Point mass at 0: {zero_fraction:.1%}")

    ax.set_xlim(-30, 90)
    ax.set_title("Degradation Distribution")
    ax.set_xlabel("Degradation (percentage points)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    output_path = Path(output_dir) / OUTPUT_FILENAME
    fig.savefig(output_path, dpi=170)
    print(f"Saved exact distribution plot: {output_path.resolve()}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return output_path

if __name__ == "__main__":
    # Example usage if run directly (using defaults)
    default_config = {
        "EASY_FRACTION": 0.75,
        "EASY_BETA": (18, 2),
        "HARD_BETA": (1.3, 6),
        "ZERO_FRACTION": 0.40,
        "IMPROVE_FRACTION": 0.15,
        "MODERATE_FRACTION": 0.43,
        "EXTREME_FRACTION": 0.02,
        "NEG_SHAPE": 2.0,
        "NEG_SCALE": 5.0,
        "POS_SHAPE": 1.5,
        "POS_SCALE": 8.0,
        "EXTREME_LOW_PP": 35,
        "EXTREME_HIGH_PP": 60,
    }
    plot_exact_distributions(default_config, ".", show_plot=True)
