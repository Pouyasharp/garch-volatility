"""
demo_01_garch_basics.py — SCAFFOLD

A runnable demonstration of GARCH(1,1) on synthetic data.

What this file does:
1. Simulates a GARCH(1,1) return series with a planted persistence
   (α + β = 0.95)
2. Estimates GARCH(1,1) via the `arch` package's QMLE
3. Reports the fitted parameters, the implied persistence, and the
   half-life of a variance shock
4. Computes 1-step-ahead conditional volatility and 1-day VaR
5. Runs a basic VaR backtest (Kupiec)

Output:
  - figures/demo_01_figure.png
  - console narrative

This is a SCAFFOLD demo. v0.2.0 will add:
  - GJR-GARCH (asymmetry) demo
  - Multivariate DCC demo
  - Real-data demo on a daily equity index

Requires: numpy, pandas, matplotlib, scipy, arch
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from arch import arch_model
from pathlib import Path

RNG_SEED = 20260615
T = 2000
TRUE_OMEGA = 0.05
TRUE_ALPHA = 0.08
TRUE_BETA = 0.87
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_01_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_garch11(t: int, omega: float, alpha: float, beta: float) -> pd.Series:
    """
    Simulate a GARCH(1,1) process:
        r_t = σ_t * z_t,    z_t ~ N(0, 1)
        σ²_t = ω + α * r²_{t-1} + β * σ²_{t-1}
    """
    sigma2 = np.zeros(t)
    r = np.zeros(t)
    sigma2[0] = omega / (1 - alpha - beta)  # unconditional variance
    r[0] = np.sqrt(sigma2[0]) * rng.normal()
    for i in range(1, t):
        sigma2[i] = omega + alpha * r[i-1] ** 2 + beta * sigma2[i-1]
        r[i] = np.sqrt(sigma2[i]) * rng.normal()
    return pd.Series(r), pd.Series(sigma2)


def fit_garch11(returns: pd.Series) -> dict:
    """Fit GARCH(1,1) with Gaussian innovations via QMLE."""
    am = arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
    res = am.fit(disp="off")
    return {
        "omega": float(res.params["omega"]),
        "alpha": float(res.params["alpha[1]"]),
        "beta": float(res.params["beta[1]"]),
        "persistence": float(res.params["alpha[1]"] + res.params["beta[1]"]),
        "uncond_var": float(res.params["omega"] / (1 - res.params["alpha[1]"] - res.params["beta[1]"])),
        "result": res,
    }


def half_life(persistence: float) -> float:
    """Half-life of a variance shock: log(0.5) / log(persistence)."""
    if persistence <= 0 or persistence >= 1:
        return float("inf")
    return float(np.log(0.5) / np.log(persistence))


def var_1d(returns: pd.Series, cond_vol: pd.Series, alpha: float = 0.05) -> pd.Series:
    """One-day-ahead VaR at the alpha level (return quantile)."""
    return -cond_vol * stats.norm.ppf(alpha)


def kupiec_test(violations: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    """
    Kupiec (1995) test: H0 is that the violation rate equals alpha.
    Returns (LR statistic, p-value).
    """
    n = len(violations)
    n_violations = violations.sum()
    pi_hat = n_violations / n if n > 0 else 0
    if pi_hat == 0 or pi_hat == 1:
        return float("nan"), float("nan")
    lr = 2 * (n_violations * np.log(pi_hat / alpha) +
             (n - n_violations) * np.log((1 - pi_hat) / (1 - alpha)))
    p = 1 - stats.chi2.cdf(lr, df=1)
    return float(lr), float(p)


def main() -> None:
    print("=" * 72)
    print("DEMO 01 (SCAFFOLD): GARCH(1,1) on synthetic data")
    print("=" * 72)

    print(f"\n[1] Simulating GARCH(1,1) (T={T})")
    print(f"  True params: ω={TRUE_OMEGA}, α={TRUE_ALPHA}, β={TRUE_BETA}")
    print(f"  True persistence: α + β = {TRUE_ALPHA + TRUE_BETA:.3f}")
    print(f"  True uncond variance: ω / (1-α-β) = {TRUE_OMEGA / (1 - TRUE_ALPHA - TRUE_BETA):.4f}")
    r, sigma2 = simulate_garch11(T, TRUE_OMEGA, TRUE_ALPHA, TRUE_BETA)
    print(f"  Sample mean: {r.mean():.4f}, sample variance: {r.var():.4f}")
    print(f"  Sample excess kurtosis: {stats.kurtosis(r):.3f}  (GARCH should be > 0)")

    print("\n[2] Estimating GARCH(1,1) via QMLE")
    fit = fit_garch11(r)
    print(f"  Fitted: ω̂ = {fit['omega']:.4f}  (true {TRUE_OMEGA})")
    print(f"          α̂ = {fit['alpha']:.4f}  (true {TRUE_ALPHA})")
    print(f"          β̂ = {fit['beta']:.4f}  (true {TRUE_BETA})")
    print(f"  Implied persistence:  α̂ + β̂ = {fit['persistence']:.3f}  (true {TRUE_ALPHA + TRUE_BETA:.3f})")
    print(f"  Implied uncond var:   {fit['uncond_var']:.4f}  (true {TRUE_OMEGA / (1 - TRUE_ALPHA - TRUE_BETA):.4f})")
    hl = half_life(fit["persistence"])
    print(f"  Half-life of variance shock: {hl:.1f} periods  (true {half_life(TRUE_ALPHA + TRUE_BETA):.1f})")

    print("\n[3] 1-day VaR (5%) and backtest")
    cond_vol = pd.Series(fit["result"].conditional_volatility)
    var = var_1d(r, cond_vol, alpha=0.05)
    violations = r < -var  # actual loss exceeds VaR
    n_viol = int(violations.sum())
    print(f"  VaR violations: {n_viol} / {T} = {n_viol / T:.3f}  (target 0.05)")
    lr, p = kupiec_test(violations, alpha=0.05)
    print(f"  Kupiec LR: {lr:.3f}  p-value: {p:.4g}")
    if p > 0.05:
        print("  ✓ Fail to reject — VaR model is well-calibrated (at the α-level)")
    else:
        print("  ⚠ Reject — VaR model is miscalibrated")

    print("\n[4] WHAT'S NEXT (v0.2.0+)")
    print("  ⟳ GJR-GARCH (asymmetric response to negative returns)")
    print("  ⟳ EGARCH (log-volatility, no positivity constraint)")
    print("  ⟳ Multivariate DCC (time-varying correlations)")
    print("  ⟳ VaR backtest extensions (Christoffersen independence test)")
    print("  ⟳ Real-data demo on a daily equity index")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Panel A: returns
    ax = axes[0, 0]
    ax.plot(r.values, color="#1f77b4", linewidth=0.6)
    ax.set_xlabel("t")
    ax.set_ylabel("r_t")
    ax.set_title("Simulated GARCH(1,1) returns", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel B: true and estimated conditional volatility
    ax = axes[0, 1]
    ax.plot(np.sqrt(sigma2.values), color="#1f77b4", linewidth=1, alpha=0.6, label="True σ_t")
    ax.plot(cond_vol.values, color="#d62728", linewidth=1.2, label="Estimated σ̂_t")
    ax.set_xlabel("t")
    ax.set_ylabel("σ_t")
    ax.set_title("Conditional volatility: true vs estimated", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel C: VaR
    ax = axes[1, 0]
    ax.plot(r.values, color="#1f77b4", linewidth=0.4, alpha=0.6, label="returns")
    ax.plot(-var.values, color="#d62728", linewidth=0.8, label="VaR(5%)")
    ax.fill_between(range(T), -var.values, -5, color="#d62728", alpha=0.1)
    ax.set_xlabel("t")
    ax.set_ylabel("value")
    ax.set_title(f"1-day VaR (5%) — {n_viol} violations ({n_viol/T:.2%})", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel D: violation count over time
    ax = axes[1, 1]
    ax.plot(violations.cumsum().values / np.arange(1, T + 1), color="#2ca02c", linewidth=1.5)
    ax.axhline(0.05, color="red", linestyle="--", alpha=0.7, label="Target 5%")
    ax.set_xlabel("t")
    ax.set_ylabel("Cumulative violation rate")
    ax.set_title(f"VaR backtest — Kupiec LR = {lr:.2f} (p = {p:.3f})", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[5] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. GARCH(1,1) has a small set of params: ω (long-run), α (shock), β (smoothing)")
    print("  2. Persistence (α + β) close to 1 means long memory in volatility")
    print("  3. Half-life of variance shock = log(0.5) / log(α + β) periods")
    print("  4. 1-day VaR = -σ_t * Φ⁻¹(α); backtest with Kupiec test")
    print("  5. QMLE is consistent even if the innovation distribution is misspecified")
    print("  ⟳ v0.2.0 will cover asymmetric (GJR, EGARCH) and multivariate (DCC) models")
    print("=" * 72)


if __name__ == "__main__":
    main()
