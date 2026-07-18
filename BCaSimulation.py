"""
Coverage simulation for a hierarchical (issue + trial) BCa bootstrap CI,
applied to SWE-bench-style pass/fail degradation data.

WHAT THIS DOES
---------------
1. Builds a synthetic "ground truth" population of 500 issues, each with a
   true baseline resolve rate and a true post-transformation resolve rate.
   - Baseline rates are bimodal (mass near ~0.9, smaller mass near ~0),
     approximating a frontier coding agent's per-issue difficulty spread.
   - Degradation (baseline - post) is zero-inflated with a HEAVY right skew:
     most issues are unaffected, a moderate-skew group degrades some, and a
     small "catastrophic" tail (a handful of issues collapsing by 30-85pp)
     drives strong positive skew and kurtosis -- an intentionally more
     extreme version of the attached empirical distribution, to stress-test
     whether the hierarchical BCa method's advantage over simpler intervals
     becomes clearer once skew/heavy-tailedness is more severe.
2. Repeatedly draws random "evaluations" of 28 issues from that population,
   simulates 20 Bernoulli trials per issue per arm, and applies the exact
   CI procedure described in the paper:
     - resample 28 issues with replacement (between-issue variance)
     - for each resampled issue, resample its 20 trials
       (equivalent to Binomial(20, p_hat)) (within-issue variance)
     - 20,000 replications -> BCa-adjusted percentile interval
   For comparison, it also builds a naive per-issue t-interval and a fully
   pooled naive interval that ignores issue clustering entirely.
3. Checks how often each CI contains the population's TRUE mean degradation
   across a large number of independent simulated studies (N_STUDIES),
   i.e. empirical coverage. A well-calibrated 95% CI should cover the truth
   ~95% of the time. N_STUDIES is set high here specifically so the
   coverage estimates for different methods are precise enough to be
   meaningfully compared (not just within Monte Carlo noise of each other).

NOTE ON RUNTIME: with N_BOOT=20,000 (matching the paper's procedure) and
N_STUDIES=5,000, this does roughly 5,000 x 20,000 x 28 bootstrap draws for
the BCa method alone. Expect this to take a while (likely 10-20+ minutes
depending on hardware) -- there is no run here, this is the script only.
Reduce N_STUDIES and/or N_BOOT below if you want a faster, noisier pass.

Everything here is a simulation of what you already believe about the data
generating process (bimodal difficulty, zero-inflated heavy-tailed
degradation). Tune the parameters in `simulate_population` if your true
distribution looks different from this or the attached plot.
"""

import time
import json
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

try:
    from PlotActualDistributions import plot_exact_distributions
except ImportError:
    # If for some reason we can't import it, we define a stub or handle later
    plot_exact_distributions = None

# ----------------------------------------------------------------------
# Default Configuration (from the top of the original script)
# ----------------------------------------------------------------------
DEFAULT_CONFIG = {
    "N_POP": 500,
    "N_TRIALS": 20,
    "N_SAMPLE": 28,
    "N_BOOT": 20_000,
    "N_STUDIES": 20000,
    "ALPHA": 0.05,
    "SEED": 42,
    "OUTPUT_BASE_DIR": "C:/Users/natha/OneDrive/Desktop/BCaSimulation",
    "RUN_FOLDER_PREFIX": "run",
    "EASY_FRACTION": 0.75,
    "EASY_BETA": [18, 2],
    "HARD_BETA": [1.3, 6],
    "ZERO_FRACTION": 0.40,
    "IMPROVE_FRACTION": 0.15,
    "MODERATE_FRACTION": 0.43,
    "EXTREME_FRACTION": 0.02,
    "NEG_SHAPE": 2.0,
    "NEG_SCALE": 5.0,
    "POS_SHAPE": 1.5,
    "POS_SCALE": 8.0,
    "EXTREME_LOW_PP": 35,
    "EXTREME_HIGH_PP": 60
}

# ----------------------------------------------------------------------
# 1. Ground-truth population
# ----------------------------------------------------------------------
def simulate_population(config):
    """
    Returns (baseline_rate, post_rate, true_degradation) for n issues.
    """
    n = config["N_POP"]
    seed = config["SEED"]
    rng = np.random.default_rng(seed)

    zero_f = config["ZERO_FRACTION"]
    improve_f = config["IMPROVE_FRACTION"]
    moderate_f = config["MODERATE_FRACTION"]
    extreme_f = config["EXTREME_FRACTION"]

    frac_sum = zero_f + improve_f + moderate_f + extreme_f
    if not np.isclose(frac_sum, 1.0, atol=1e-9):
        raise ValueError(
            "Degradation fractions must sum to 1.0. "
            f"Got {frac_sum:.6f}."
        )

    # Baseline resolve rate
    is_easy = rng.random(n) < config["EASY_FRACTION"]
    baseline = np.where(
        is_easy,
        rng.beta(*config["EASY_BETA"], size=n),
        rng.beta(*config["HARD_BETA"], size=n),
    )
    baseline = np.clip(baseline, 0.0, 1.0)

    # Degradation distribution
    u = rng.random(n)
    degradation = np.zeros(n)

    t0 = zero_f
    t1 = t0 + improve_f
    t2 = t1 + moderate_f

    zero_mask = u < t0
    neg_mask = (u >= t0) & (u < t1)
    pos_mask = (u >= t1) & (u < t2)
    extreme_mask = u >= t2

    # Slight improvements
    degradation[neg_mask] = (
        -rng.gamma(shape=config["NEG_SHAPE"], scale=config["NEG_SCALE"], size=neg_mask.sum()) / 100
    )

    # Moderate degradations
    degradation[pos_mask] = (
        rng.gamma(shape=config["POS_SHAPE"], scale=config["POS_SCALE"], size=pos_mask.sum()) / 100
    )

    # Catastrophic degradations
    degradation[extreme_mask] = (
        rng.uniform(config["EXTREME_LOW_PP"], config["EXTREME_HIGH_PP"], size=extreme_mask.sum()) / 100
    )

    # Apply degradation
    post = np.clip(baseline - degradation, 0.0, 1.0)
    true_degradation = baseline - post

    return baseline, post, true_degradation


# ----------------------------------------------------------------------
# 2. Hierarchical BCa bootstrap CI
# ----------------------------------------------------------------------
def bca_ci(p_hat_pre, p_hat_post, n_trials, n_boot, alpha, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    n_issues = len(p_hat_pre)
    obs_stat = np.mean(p_hat_pre - p_hat_post)

    issue_idx = rng.integers(0, n_issues, size=(n_boot, n_issues))
    boot_p_pre = p_hat_pre[issue_idx]
    boot_p_post = p_hat_post[issue_idx]

    boot_k_pre = rng.binomial(n_trials, boot_p_pre)
    boot_k_post = rng.binomial(n_trials, boot_p_post)
    boot_stats = np.mean(boot_k_pre / n_trials - boot_k_post / n_trials, axis=1)

    prop_less = np.mean(boot_stats < obs_stat)
    prop_less = np.clip(prop_less, 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(prop_less)

    jack_stats = np.empty(n_issues)
    for i in range(n_issues):
        keep = np.ones(n_issues, dtype=bool)
        keep[i] = False
        jack_stats[i] = np.mean(p_hat_pre[keep] - p_hat_post[keep])
    
    jack_mean = jack_stats.mean()
    num = np.sum((jack_mean - jack_stats) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack_stats) ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)

    def adj(z):
        return stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))

    lo_pct = np.clip(adj(z_lo) * 100, 0.001, 99.999)
    hi_pct = np.clip(adj(z_hi) * 100, 0.001, 99.999)

    ci_lo, ci_hi = np.percentile(boot_stats, [lo_pct, hi_pct])
    return ci_lo, ci_hi, obs_stat


def naive_t_ci(p_hat_pre, p_hat_post, alpha):
    diffs = p_hat_pre - p_hat_post
    n = len(diffs)
    mean_diff = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return mean_diff - t_crit * se, mean_diff + t_crit * se


def pooled_naive_ci(k_pre, k_post, n_trials, alpha):
    n_issues = len(k_pre)
    total_n = n_issues * n_trials
    p_pool_pre = k_pre.sum() / total_n
    p_pool_post = k_post.sum() / total_n
    diff = p_pool_pre - p_pool_post
    se = np.sqrt(
        p_pool_pre * (1 - p_pool_pre) / total_n
        + p_pool_post * (1 - p_pool_post) / total_n
    )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return diff - z_crit * se, diff + z_crit * se


def create_run_output_dir(config):
    base_dir = Path(config["OUTPUT_BASE_DIR"]).expanduser()
    base_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime(f"{config['RUN_FOLDER_PREFIX']}_%Y%m%d_%H%M%S")
    out_dir = base_dir / run_stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def plot_population_distributions(baseline, true_degradation, output_dir):
    deg_pp = true_degradation * 100
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(baseline, bins=40, density=True, color="skyblue", alpha=0.7, edgecolor="white")
    x_base = np.linspace(0, 1, 500)
    base_kde = stats.gaussian_kde(baseline)
    ax.plot(x_base, base_kde(x_base), color="navy", linewidth=2.0, label="True dist (KDE)")
    ax.set_xlim(0, 1)
    ax.set_title("Baseline Distribution")
    ax.set_xlabel("Resolve Rate")
    ax.set_ylabel("Density")
    ax.legend()

    ax = axes[1]
    ax.hist(deg_pp, bins=50, range=(-10, 50), density=True, color="salmon", alpha=0.7, edgecolor="white")
    x_deg = np.linspace(-10, 50, 500)
    deg_kde = stats.gaussian_kde(deg_pp)
    ax.plot(x_deg, deg_kde(x_deg), color="darkred", linewidth=2.0, label="True dist (KDE)")
    ax.set_xlim(-10, 50)
    ax.set_title("Degradation Distribution")
    ax.set_xlabel("Degradation (percentage points)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    output_path = Path(output_dir) / "simulated_distributions.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def write_run_report(config, output_dir, true_theta, baseline_rate, true_degradation,
                     covered, widths,
                     naive_covered, naive_widths,
                     pooled_covered, pooled_widths):
    report_path = Path(output_dir) / "run_report.txt"
    deg_pp = true_degradation * 100
    n_studies = config["N_STUDIES"]

    bca_rate = covered.mean()
    bca_se = np.sqrt(bca_rate * (1 - bca_rate) / n_studies)
    naive_rate = naive_covered.mean()
    naive_se = np.sqrt(naive_rate * (1 - naive_rate) / n_studies)
    pooled_rate = pooled_covered.mean()
    pooled_se = np.sqrt(pooled_rate * (1 - pooled_rate) / n_studies)

    lines = [
        "BCa Simulation Run Report",
        "=" * 70,
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Configuration",
        "-" * 70
    ]
    for k, v in config.items():
        lines.append(f"{k}={v}")
    
    lines.extend([
        "",
        "Population Summary",
        "-" * 70,
        f"Baseline mean={baseline_rate.mean():.4f}",
        f"Baseline median={np.median(baseline_rate):.4f}",
        f"True mean degradation={true_theta:.4f} ({true_theta*100:.2f} pp)",
        f"Zero degradation share={(true_degradation == 0).mean():.4f}",
        f"Degradation mean={deg_pp.mean():.2f} pp",
        f"Degradation median={np.median(deg_pp):.2f} pp",
        f"Degradation std={deg_pp.std():.2f} pp",
        f"Degradation skew={stats.skew(deg_pp):.3f}",
        f"Degradation kurtosis={stats.kurtosis(deg_pp):.3f}",
        "",
        "Coverage Results",
        "-" * 70,
        f"BCa coverage={bca_rate*100:.2f}% (+/- {1.96*bca_se*100:.2f} pp)",
        f"BCa mean width={widths.mean()*100:.2f} pp",
        f"Naive-t coverage={naive_rate*100:.2f}% (+/- {1.96*naive_se*100:.2f} pp)",
        f"Naive-t mean width={naive_widths.mean()*100:.2f} pp",
        f"Pooled coverage={pooled_rate*100:.2f}% (+/- {1.96*pooled_se*100:.2f} pp)",
        f"Pooled mean width={pooled_widths.mean()*100:.2f} pp",
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_coverage_study(config, baseline_rate, post_rate, true_theta):
    n_studies = config["N_STUDIES"]
    n_sample = config["N_SAMPLE"]
    n_trials = config["N_TRIALS"]
    n_boot = config["N_BOOT"]
    alpha = config["ALPHA"]
    seed = config["SEED"] + 1

    rng = np.random.default_rng(seed)
    n_pop = len(baseline_rate)

    covered = np.zeros(n_studies, dtype=bool)
    widths = np.empty(n_studies)
    naive_covered = np.zeros(n_studies, dtype=bool)
    naive_widths = np.empty(n_studies)
    pooled_covered = np.zeros(n_studies, dtype=bool)
    pooled_widths = np.empty(n_studies)

    t_start = time.time()
    report_every = max(1, n_studies // 50)

    for s in range(n_studies):
        idx = rng.choice(n_pop, size=n_sample, replace=False)
        b_i = baseline_rate[idx]
        p_i = post_rate[idx]

        k_pre = rng.binomial(n_trials, b_i)
        k_post = rng.binomial(n_trials, p_i)
        p_hat_pre = k_pre / n_trials
        p_hat_post = k_post / n_trials

        ci_lo, ci_hi, obs = bca_ci(p_hat_pre, p_hat_post, n_trials, n_boot, alpha, rng)
        widths[s] = ci_hi - ci_lo
        covered[s] = ci_lo <= true_theta <= ci_hi

        nt_lo, nt_hi = naive_t_ci(p_hat_pre, p_hat_post, alpha)
        naive_widths[s] = nt_hi - nt_lo
        naive_covered[s] = nt_lo <= true_theta <= nt_hi

        pl_lo, pl_hi = pooled_naive_ci(k_pre, k_post, n_trials, alpha)
        pooled_widths[s] = pl_hi - pl_lo
        pooled_covered[s] = pl_lo <= true_theta <= pl_hi

        if (s + 1) % report_every == 0:
            elapsed = time.time() - t_start
            rate = (s + 1) / elapsed
            eta = (n_studies - (s + 1)) / rate if rate > 0 else float("nan")
            print(f"  ... {s + 1}/{n_studies} studies done "
                  f"(BCa: {covered[:s+1].mean():.3f}, "
                  f"naive-t: {naive_covered[:s+1].mean():.3f}, "
                  f"pooled-naive: {pooled_covered[:s+1].mean():.3f}) "
                  f"[elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min]")

    return (covered, widths, naive_covered, naive_widths, pooled_covered, pooled_widths)


def main():
    parser = argparse.ArgumentParser(description="Run BCa Coverage Simulation")
    parser.add_argument("--config", type=str, help="Path to JSON config file")
    parser.add_argument("--output_name", type=str, help="Override output directory name prefix")
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    if args.config:
        with open(args.config, "r") as f:
            user_config = json.load(f)
            config.update(user_config)
    
    if args.output_name:
        config["RUN_FOLDER_PREFIX"] = args.output_name

    rng = np.random.default_rng(config["SEED"])
    out_dir = create_run_output_dir(config)
    
    print(f"Starting simulation. Results will be saved to: {out_dir.resolve()}")

    baseline_rate, post_rate, true_degradation = simulate_population(config)
    TRUE_THETA = true_degradation.mean()
    
    # Plotting 1: Basic distributions from simulation
    plot_path = plot_population_distributions(baseline_rate, true_degradation, out_dir)
    print(f"Saved simulated distribution plot: {plot_path.name}")

    # Plotting 2: Exact distributions (calling the other script)
    if plot_exact_distributions:
        exact_plot_path = plot_exact_distributions(config, out_dir)
        print(f"Saved exact distribution plot: {exact_plot_path.name}")

    print("=" * 70)
    print(f"POPULATION SUMMARY (n={config['N_POP']} issues)")
    print("=" * 70)
    print(f"Baseline resolve rate: mean={baseline_rate.mean():.3f}, median={np.median(baseline_rate):.3f}")
    print(f"True population mean degradation: {TRUE_THETA:.4f} ({TRUE_THETA*100:.2f} pp)")
    print(f"Share of issues with zero degradation: {np.mean(true_degradation == 0):.3f}")
    print()

    print(f"Running {config['N_STUDIES']} simulated studies...")
    res = run_coverage_study(config, baseline_rate, post_rate, TRUE_THETA)
    
    covered, widths, naive_covered, naive_widths, pooled_covered, pooled_widths = res

    report_path = write_run_report(
        config, out_dir, TRUE_THETA, baseline_rate, true_degradation,
        covered, widths, naive_covered, naive_widths, pooled_covered, pooled_widths
    )
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"BCa coverage: {covered.mean()*100:.2f}%")
    print(f"Naive-t coverage: {naive_covered.mean()*100:.2f}%")
    print(f"Pooled coverage: {pooled_covered.mean()*100:.2f}%")
    print(f"\nFull report saved to: {report_path.resolve()}")

if __name__ == "__main__":
    main()
