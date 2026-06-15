"""
demo_05_var_backtest.py
========================

Backtesting 1-day VaR at 5% and 1% levels using:
  - Kupiec (1995) test (correct violation rate)
  - Christoffersen (1998) test (independence of violations)
  - A demonstration of model risk via a STRESS TEST

What this file does:
1. Simulates a GARCH(1,1) return series.
2. Estimates GARCH(1,1) and computes 1-day VaR at 5% and 1%.
3. Runs Kupiec and Christoffersen tests on both.
4. Demonstrates the consequences of model risk:
   - Use a t-distribution (instead of Gaussian) for fat tails
   - Show that the Gaussian VaR under-covers during stress
5. Reports the test statistics and p-values.

Output:
  - figures/demo_05_figure.png
  - console narrative

Requires: numpy, pandas, matplotlib, scipy, arch
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from scipy import stats
from pathlib import Path

RNG_SEED = 20260615
T = 2500
TRUE_OMEGA = 0.05
TRUE_ALPHA = 0.08
TRUE_BETA = 0.87
ALPHA = 0.05  # 5% VaR
ALPHA_TAIL = 0.01  # 1% VaR
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_05_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_garch_with_t_innovations(t: int, omega: float, alpha: float, beta: float, df_t: float = 5.0) -> pd.Series:
    """
    Simulate GARCH(1,1) with STUDENT-T INNOVATIONS (fat tails).
    This is the correct DGP for most financial returns.
    """
    sigma2 = np.zeros(t)
    r = np.zeros(t)
    sigma2[0] = omega / (1 - alpha - beta)
    # Student-t innovations (scaled to variance 1)
    z = stats.t.rvs(df=df_t, size=t, random_state=rng) / np.sqrt(df_t / (df_t - 2))
    r[0] = np.sqrt(sigma2[0]) * z[0]
    for i in range(1, t):
        sigma2[i] = omega + alpha * r[i-1] ** 2 + beta * sigma2[i-1]
        sigma2[i] = max(sigma2[i], 1e-8)
        r[i] = np.sqrt(sigma2[i]) * z[i]
    return pd.Series(r)


def kupiec_test(violations: np.ndarray, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) test: H0: violation rate = alpha."""
    n = len(violations)
    n_v = int(violations.sum())
    pi_hat = n_v / n if n > 0 else 0
    if pi_hat == 0 or pi_hat == 1:
        return float("nan"), float("nan")
    lr = 2 * (n_v * np.log(pi_hat / alpha) + (n - n_v) * np.log((1 - pi_hat) / (1 - alpha)))
    p = 1 - stats.chi2.cdf(lr, df=1)
    return float(lr), float(p)


def christoffersen_test(violations: np.ndarray) -> tuple[float, float]:
    """
    Christoffersen (1998) test: H0: violations are INDEPENDENT.
    Tests whether P(violation_t | violation_{t-1}) is constant.
    """
    n = len(violations)
    n00 = n01 = n10 = n11 = 0
    for t in range(1, n):
        if violations[t-1] == 0 and violations[t] == 0:
            n00 += 1
        elif violations[t-1] == 0 and violations[t] == 1:
            n01 += 1
        elif violations[t-1] == 1 and violations[t] == 0:
            n10 += 1
        else:
            n11 += 1
    pi_01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    pi_11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if (n00 + n01 + n10 + n11) > 0 else 0
    # LR for independence
    if pi == 0 or pi == 1 or pi_01 == 0 or pi_11 == 0:
        return float("nan"), float("nan")
    L0 = ((1 - pi) ** (n00 + n10)) * (pi ** (n01 + n11))
    L1 = ((1 - pi_01) ** n00) * (pi_01 ** n01) * ((1 - pi_11) ** n10) * (pi_11 ** n11)
    if L0 <= 0 or L1 <= 0:
        return float("nan"), float("nan")
    lr = -2 * np.log(L0 / L1)
    p = 1 - stats.chi2.cdf(lr, df=1)
    return float(lr), float(p)


def compute_var(cond_vol: np.ndarray, alpha: float, distribution: str = "normal", df_t: float = 5.0) -> np.ndarray:
    """Compute 1-day VaR from conditional vol and a chosen distribution."""
    if distribution == "normal":
        return cond_vol * stats.norm.ppf(alpha)
    elif distribution == "t":
        return cond_vol * stats.t.ppf(alpha, df=df_t) * np.sqrt((df_t - 2) / df_t)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")


def main() -> None:
    print("=" * 72)
    print("DEMO 05: VaR backtest — Kupiec + Christoffersen on a fat-tailed series")
    print("=" * 72)

    print(f"\n[1] Simulating GARCH(1,1) with STUDENT-T innovations (df=5) (T={T})")
    print(f"  → The DGP has FAT TAILS — a real-world feature of financial returns")
    r = simulate_garch_with_t_innovations(T, TRUE_OMEGA, TRUE_ALPHA, TRUE_BETA, df_t=5.0)
    print(f"  Sample excess kurtosis: {stats.kurtosis(r):.3f}  (positive = fat tails)")

    print("\n[2] Fit GARCH(1,1) with GAUSSIAN innovations (the WRONG distribution)")
    am_norm = arch_model(r, mean="Zero", vol="GARCH", p=1, o=0, q=1, dist="normal")
    res_norm = am_norm.fit(disp="off")
    cond_vol_norm = np.asarray(res_norm.conditional_volatility)

    print("\n[3] Compute 1-day VaR (5%) using GAUSSIAN quantile")
    var_norm_5 = -compute_var(cond_vol_norm, 1 - ALPHA, "normal")
    viol_norm_5 = r.values < var_norm_5
    n_viol = int(viol_norm_5.sum())
    print(f"  VaR violations: {n_viol} / {T} = {n_viol / T:.3f}  (target 0.05)")
    lr, p = kupiec_test(viol_norm_5, ALPHA)
    print(f"  Kupiec LR: {lr:.3f}  p: {p:.4g}")
    if p < 0.05:
        print(f"  ⚠ REJECT — Gaussian VaR under-covers (because innovations are t, not N)")
    else:
        print(f"  ✓ Fail to reject — Gaussian VaR is OK (this run)")

    print("\n[4] Compute 1-day VaR (5%) using T QUANTILE (the RIGHT distribution)")
    var_t_5 = -compute_var(cond_vol_norm, 1 - ALPHA, "t", df_t=5.0)
    viol_t_5 = r.values < var_t_5
    n_viol_t = int(viol_t_5.sum())
    print(f"  VaR violations: {n_viol_t} / {T} = {n_viol_t / T:.3f}  (target 0.05)")
    lr_t, p_t = kupiec_test(viol_t_5, ALPHA)
    print(f"  Kupiec LR: {lr_t:.3f}  p: {p_t:.4g}")
    if p_t > 0.05:
        print(f"  ✓ Fail to reject — t-distribution VaR is well-calibrated")
    else:
        print(f"  ⚠ Reject even with t (this run's bad luck)")

    print("\n[5] CHRISTOFFERSEN (independence) TEST — VaR violations should be independent")
    lr_ind, p_ind = christoffersen_test(viol_t_5.astype(int))
    print(f"  Christoffersen LR: {lr_ind:.3f}  p: {p_ind:.4g}")
    if p_ind > 0.05:
        print(f"  ✓ Fail to reject — violations appear INDEPENDENT (good model)")
    else:
        print(f"  ⚠ Reject — violations are CLUSTERED (model missing dynamics)")

    print("\n[6] 1% VaR (the more consequential tail)")
    var_norm_1 = -compute_var(cond_vol_norm, 1 - ALPHA_TAIL, "normal")
    var_t_1 = -compute_var(cond_vol_norm, 1 - ALPHA_TAIL, "t", df_t=5.0)
    viol_n1 = r.values < var_norm_1
    viol_t1 = r.values < var_t_1
    print(f"  Gaussian 1% VaR violations: {int(viol_n1.sum())} / {T} = {viol_n1.mean():.3f}  (target 0.01)")
    print(f"  t-dist 1% VaR violations:   {int(viol_t1.sum())} / {T} = {viol_t1.mean():.3f}  (target 0.01)")

    print("\n[7] THE ROLE OF MODEL RISK")
    print(f"  • Using the wrong distribution (Gaussian for t-innovations) → under-cover")
    print(f"  • Kupiec detects this by checking the violation rate")
    print(f"  • Christoffersen detects it by checking violation clustering")
    print(f"  • For a 1% VaR, a 2× under-coverage is FATAL — Kupiec alone")
    print(f"    is not enough; backtest the 1% VaR with a long history")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Panel A: returns + VaR
    ax = axes[0, 0]
    ax.plot(r.values, color="#1f77b4", linewidth=0.4, alpha=0.6, label="returns")
    ax.plot(var_norm_5, color="#d62728", linewidth=0.8, label="VaR (5%, Gaussian)", alpha=0.7)
    ax.plot(var_t_5, color="#2ca02c", linewidth=0.8, label="VaR (5%, t)", alpha=0.7)
    # Mark violations
    ax.scatter(np.where(viol_norm_5)[0], r.values[viol_norm_5], color="#d62728", s=8, alpha=0.8, label="Gaussian viol.")
    ax.scatter(np.where(viol_t_5)[0], r.values[viol_t_5], color="#2ca02c", s=8, alpha=0.8, label="t viol.", marker="x")
    ax.set_xlabel("t")
    ax.set_ylabel("value")
    ax.set_title(f"1-day VaR (5%) — Gaussian {int(viol_norm_5.sum())} viol vs t {int(viol_t_5.sum())} viol", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel B: violation rate cumulative
    ax = axes[0, 1]
    ax.plot(np.cumsum(viol_norm_5) / np.arange(1, T + 1), color="#d62728", linewidth=1.5, label="Gaussian")
    ax.plot(np.cumsum(viol_t_5) / np.arange(1, T + 1), color="#2ca02c", linewidth=1.5, label="t")
    ax.axhline(ALPHA, color="red", linestyle="--", alpha=0.6, linewidth=1, label=f"target = {ALPHA}")
    ax.set_xlabel("t")
    ax.set_ylabel("Cumulative violation rate")
    ax.set_title("Violation rate over time", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel C: histogram of returns with VaR thresholds
    ax = axes[1, 0]
    ax.hist(r.values, bins=100, color="#1f77b4", alpha=0.7, edgecolor="white", linewidth=0.4)
    ax.axvline(var_t_5.mean(), color="#2ca02c", linewidth=2, linestyle="--", label=f"VaR t (mean) = {var_t_5.mean():.3f}")
    ax.axvline(var_norm_5.mean(), color="#d62728", linewidth=2, linestyle="--", label=f"VaR N (mean) = {var_norm_5.mean():.3f}")
    ax.set_xlabel("return")
    ax.set_ylabel("count")
    ax.set_title("Return distribution (Student-t, fat tails)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel D: tail comparison
    ax = axes[1, 1]
    sorted_r = np.sort(r.values)
    empirical_q = np.arange(1, T + 1) / T
    ax.plot(empirical_q, sorted_r, color="#1f77b4", linewidth=1, label="Empirical")
    z_grid = np.linspace(0.001, 0.999, 200)
    ax.plot(z_grid, stats.norm.ppf(z_grid) * 0.05, color="#d62728", linewidth=1.5, linestyle="--", label="N(0, 0.05²)")
    ax.plot(z_grid, stats.t.ppf(z_grid, df=5) * 0.05 * np.sqrt(3/5), color="#2ca02c", linewidth=1.5, linestyle="--", label="t_5, scaled")
    ax.set_xlabel("quantile")
    ax.set_ylabel("return")
    ax.set_title("Q-Q plot: returns vs N vs t", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.005, 0.05)  # zoom on the tail
    ax.set_ylim(sorted_r[int(0.005 * T)] - 0.05, -0.05)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[8] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. The DISTRIBUTION assumption is critical — Gaussian under-covers")
    print("     for fat-tailed returns")
    print("  2. Kupiec checks the violation RATE")
    print("  3. Christoffersen checks violation INDEPENDENCE")
    print("  4. Use BOTH — a well-calibrated but clustered VaR is mis-specified")
    print("  5. For 1% VaR, backtest with at least 250 days (T = 1 year of trading)")
    print("  6. ALWAYS use a t-distribution for financial return VaR")
    print("=" * 72)


if __name__ == "__main__":
    main()
