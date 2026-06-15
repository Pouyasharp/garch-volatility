"""
demo_03_egarch.py
=================

EGARCH (Nelson 1991) — the exponential GARCH model that uses
log(σ²) so the conditional variance is automatically positive
without parameter constraints. Also captures leverage via the
asymmetry term γ (no indicator function needed).

What this file does:
1. Simulates an EGARCH(1,1) return series with a planted
   leverage coefficient.
2. Estimates EGARCH(1,1) and reports the parameters.
3. Demonstrates the log-volatility dynamics: shocks affect
   log(σ²) directly, allowing both positive (σ increases) and
   negative (σ decreases) effects from a single shock.
4. Compares the leverage term across GARCH, GJR, and EGARCH.
5. Shows the news impact curve for EGARCH.

Output:
  - figures/demo_03_figure.png
  - console narrative

Requires: numpy, pandas, matplotlib, scipy, arch
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from pathlib import Path

RNG_SEED = 20260615
T = 2000
TRUE_OMEGA = 0.0
TRUE_ALPHA = 0.10
TRUE_GAMMA = -0.15  # negative = leverage (negative shocks raise vol)
TRUE_BETA = 0.95
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_03_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_egarch11(t: int, omega: float, alpha: float, gamma: float, beta: float) -> pd.Series:
    """
    Simulate an EGARCH(1,1) process:
        log(σ²_t) = ω + α * (|z_{t-1}| - E|z|) + γ * z_{t-1} + β * log(σ²_{t-1})
        r_t = σ_t * z_t,  z_t ~ N(0, 1)
    E|z| = sqrt(2/π) ≈ 0.7979 for standard normal.
    """
    E_abs_z = np.sqrt(2 / np.pi)
    log_sigma2 = np.zeros(t)
    sigma2 = np.zeros(t)
    r = np.zeros(t)
    log_sigma2[0] = omega / (1 - beta) if abs(beta) < 1 else 0
    sigma2[0] = np.exp(log_sigma2[0])
    r[0] = np.sqrt(sigma2[0]) * rng.normal()
    for i in range(1, t):
        z_prev = r[i-1] / np.sqrt(sigma2[i-1]) if sigma2[i-1] > 0 else 0
        log_sigma2[i] = omega + alpha * (abs(z_prev) - E_abs_z) + gamma * z_prev + beta * log_sigma2[i-1]
        sigma2[i] = np.exp(log_sigma2[i])
        r[i] = np.sqrt(sigma2[i]) * rng.normal()
    return pd.Series(r)


def fit_egarch(returns: pd.Series) -> dict:
    """Fit EGARCH(1,1) via QMLE."""
    am = arch_model(returns, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="normal")
    res = am.fit(disp="off")
    return {
        "omega": float(res.params["omega"]),
        "alpha": float(res.params["alpha[1]"]),
        "gamma": float(res.params["gamma[1]"]),
        "beta": float(res.params["beta[1]"]),
        "result": res,
    }


def main() -> None:
    print("=" * 72)
    print("DEMO 03: EGARCH — log-volatility, automatic positivity, leverage")
    print("=" * 72)

    print(f"\n[1] Simulating EGARCH(1,1) (T={T})")
    print(f"  True params: ω={TRUE_OMEGA}, α={TRUE_ALPHA}, γ={TRUE_GAMMA}, β={TRUE_BETA}")
    print(f"  Note: γ < 0 means LEVERAGE (negative shocks raise log-vol more)")
    r = simulate_egarch11(T, TRUE_OMEGA, TRUE_ALPHA, TRUE_GAMMA, TRUE_BETA)
    print(f"  Sample mean: {r.mean():.4f}, sample variance: {r.var():.4f}")

    print("\n[2] Fit EGARCH(1,1) via QMLE")
    fit = fit_egarch(r)
    print(f"  Fitted: ω̂ = {fit['omega']:+.4f}  (true {TRUE_OMEGA:+.4f})")
    print(f"          α̂ = {fit['alpha']:+.4f}  (true {TRUE_ALPHA:+.4f})")
    print(f"          γ̂ = {fit['gamma']:+.4f}  (true {TRUE_GAMMA:+.4f})")
    print(f"          β̂ = {fit['beta']:+.4f}  (true {TRUE_BETA:+.4f})")
    if fit["gamma"] < 0:
        print(f"  ✓ Negative γ̂ confirms LEVERAGE EFFECT (as planted)")
    else:
        print(f"  ⚠ γ̂ not negative — this run does not show leverage")

    print("\n[3] Why log(σ²) is nice")
    print(f"  • In GARCH, the parameters (ω, α, β) must be POSITIVE for σ² > 0.")
    print(f"    The constraint (α + β < 1) is a nonlinear, hard-to-evaluate.")
    print(f"  • In EGARCH, log(σ²) is unconstrained. NO parameter constraints")
    print(f"    are needed (except |β| < 1 for stationarity).")
    print(f"  • Stationarity condition: |β| < 1. Here β̂ = {fit['beta']:.4f}.")
    if abs(fit["beta"]) < 1:
        print(f"    ✓ |β̂| < 1 → stationarity holds")
    else:
        print(f"    ⚠ |β̂| >= 1 → non-stationary")

    print("\n[4] COMPARISON: GARCH vs GJR vs EGARCH")
    print(f"  • GARCH: symmetric, positivity-constrained")
    print(f"  • GJR:   asymmetric via γ·I[r<0]·r² term, positivity-constrained")
    print(f"  • EGARCH: log-vol, unconstrained, leverage via γ·z (no indicator)")
    print(f"  • EGARCH's α·(|z| - E|z|) is the MAGNITUDE effect (always positive)")
    print(f"  • EGARCH's γ·z is the SIGN effect (negative z → raises vol if γ<0)")

    print("\n[5] WHEN TO USE EGARCH")
    print(f"  • When you have many parameters to estimate (high-dim volatility)")
    print(f"  • When the leverage effect is hard to model with a single indicator")
    print(f"  • When you want to AVOID the positivity constraints (e.g., for MCMC)")
    print(f"  • For GMM estimation, the log transform makes moment conditions nicer")
    print(f"  • In-sample fit is often similar to GJR — pick by out-of-sample VaR")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Panel A: returns
    ax = axes[0, 0]
    ax.plot(r.values, color="#1f77b4", linewidth=0.6)
    ax.set_xlabel("t")
    ax.set_ylabel("r_t")
    ax.set_title("EGARCH(1,1) returns", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel B: log-vol + vol
    ax = axes[0, 1]
    cond_vol = pd.Series(fit["result"].conditional_volatility)
    log_vol = np.log(cond_vol ** 2)
    ax.plot(log_vol.values, color="#2ca02c", linewidth=1, label="log(σ²_t)")
    ax.plot(np.log(cond_vol.values), color="#1f77b4", linewidth=0.8, alpha=0.5, label="log(σ_t)")
    ax.set_xlabel("t")
    ax.set_ylabel("log-vol")
    ax.set_title("Log-conditional variance (EGARCH)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel C: shock vs log-vol response
    ax = axes[1, 0]
    z_grid = np.linspace(-3, 3, 100)
    E_abs_z = np.sqrt(2 / np.pi)
    # h(z) = α * (|z| - E|z|) + γ * z
    h = fit["alpha"] * (np.abs(z_grid) - E_abs_z) + fit["gamma"] * z_grid
    ax.plot(z_grid, h, color="#1f77b4", linewidth=2, label="h(z) (fitted)")
    # true
    h_true = TRUE_ALPHA * (np.abs(z_grid) - E_abs_z) + TRUE_GAMMA * z_grid
    ax.plot(z_grid, h_true, color="#2ca02c", linewidth=1.5, linestyle="--", label="h(z) (true)")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("z_{t-1} (standardized shock)")
    ax.set_ylabel("effect on log(σ²_t)")
    ax.set_title("EGARCH shock-to-vol response (asymmetric)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel D: parameter comparison
    ax = axes[1, 1]
    params = ["ω", "α", "γ", "β"]
    true_vals = [TRUE_OMEGA, TRUE_ALPHA, TRUE_GAMMA, TRUE_BETA]
    fit_vals = [fit["omega"], fit["alpha"], fit["gamma"], fit["beta"]]
    x = np.arange(len(params))
    width = 0.35
    ax.bar(x - width/2, true_vals, width, color="#2ca02c", edgecolor="black", linewidth=0.4, label="True")
    ax.bar(x + width/2, fit_vals, width, color="#1f77b4", edgecolor="black", linewidth=0.4, label="Fitted")
    for i, (t_val, f_val) in enumerate(zip(true_vals, fit_vals)):
        ax.text(i, max(t_val, f_val) + 0.02, f"{t_val:+.2f}\nvs\n{f_val:+.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(params)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("value")
    ax.set_title("EGARCH parameters: true vs fitted", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[6] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. EGARCH uses log(σ²) so the conditional variance is")
    print("     AUTOMATICALLY POSITIVE without parameter constraints")
    print("  2. Stationarity: |β| < 1 (NOT β < 1 as in GARCH)")
    print("  3. Leverage: γ < 0 means negative shocks raise vol more")
    print("  4. EGARCH's |z| - E|z| is the MAGNITUDE effect, γ·z is the SIGN effect")
    print("  5. EGARCH often fits similar to GJR in-sample; pick by out-of-sample")
    print("=" * 72)


if __name__ == "__main__":
    main()
