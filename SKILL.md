# GARCH and Volatility Modeling — A PhD-Level Deep Dive

> **A focused, runnable treatment of GARCH-family volatility models.**
> Standalone deep-dive of the volatility half of Stage 3 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum.
>
> The ARIMA / SARIMAX half of Stage 3 is in
> [`arimax-sarimax-tutorial`](https://github.com/Pouyasharp/arimax-sarimax-tutorial).
> The cointegration / VECM half is in
> [`cointegration-vecm`](https://github.com/Pouyasharp/cointegration-vecm).

---

## §0 — Meta, learning outcomes, and tool stack

### 0.1 What you should be able to do at the end

By the end, you can:

1. **Diagnose ARCH effects** in a residual series (Ljung-Box on
   squared residuals, Engle's ARCH-LM test).
2. **Fit a GARCH(p, q)** model and report the persistence and
   half-life of variance shocks.
3. **Fit asymmetric** volatility models (GJR-GARCH, EGARCH) and
   interpret the leverage effect.
4. **Compute the VaR and ES** from a fitted GARCH and backtest
   them (Kupiec, Christoffersen tests).
5. **Fit a multivariate GARCH** (DCC) and report the time-varying
   correlation structure.
6. **Defend the choice of distribution** (Gaussian vs Student-t) and
   the choice of model (GARCH vs GJR vs EGARCH).

### 0.2 Tool stack

| Layer | Python | R | Stata |
|---|---|---|---|
| ARCH-LM | `statsmodels.stats.diagnostic.het_arch` | `FinTS::ArchTest` | `archlm` |
| Univariate GARCH | `arch.arch.arch_model` (the `arch` package) | `rugarch::ugarchfit` | `arch` |
| Asymmetric (GJR) | `arch.arch.arch_model(o=1)` | `ugarchspec(model="gjrGARCH")` | `arch garch` |
| EGARCH | `arch.arch.arch_model(vol="EGARCH")` | `ugarchspec(model="eGARCH")` | — |
| Multivariate | `arch.arch` (limited) / `mgarch` | `rmgarch::dccfit` | `mgarch dcc` |
| VaR backtest | (manual, see `demo_05`) | `rugarch::VaRTest` | — |

The `arch` Python package is the standard tool. The `R` `rugarch` is
more feature-rich (especially for multivariate and custom
distributions). See `references/arch-package-quirks.md` for the
gotcha bank.

---

## §1 — Stylised facts of financial returns

Financial return series have several consistent features:

**1. Mean close to zero, but variance is NOT constant.** The
unconditional distribution of returns has excess kurtosis
(kurtosis > 3) and is symmetric around zero.

**2. Volatility clustering.** Large returns (positive or negative)
are followed by more large returns. The autocorrelation of squared
returns is positive and decays slowly.

**3. Fat tails.** The unconditional distribution is much more
fat-tailed than the normal. Student-t with df ≈ 4-8 fits much
better.

**4. Leverage effect.** Negative returns raise future volatility
more than positive returns of the same magnitude. (Black 1976,
Christie 1982)

**5. Slow mean reversion.** The autocorrelation of returns is
near zero (returns are unpredictable), but the autocorrelation of
volatility is high and persistent.

These facts → model features:
- Stylised fact 1 → ARCH (Engle 1982)
- Stylised fact 2 → GARCH (Bollerslev 1986)
- Stylised fact 3 → Student-t innovations, GED, skewed-t
- Stylised fact 4 → GJR-GARCH, EGARCH, Threshold-GARCH
- Stylised fact 5 → GARCH with high persistence (α + β close to 1)

**Demo 01** generates a GARCH(1,1) series and shows the volatility
clustering and the persistence.

---

## §2 — ARCH and GARCH

**ARCH(q) (Engle 1982):**
```
r_t = μ_t + ε_t
ε_t = σ_t * z_t,  z_t ~ iid(0, 1) (with E[z²] = 1)
σ²_t = ω + Σ_{i=1}^q α_i * ε²_{t-i}
```

**GARCH(p, q) (Bollerslev 1986):**
```
σ²_t = ω + Σ_{i=1}^q α_i * ε²_{t-i} + Σ_{j=1}^p β_j * σ²_{t-j}
```

**Properties:**
- **Positivity:** need `ω > 0`, `α_i ≥ 0`, `β_j ≥ 0`
- **Stationarity:** `Σ α_i + Σ β_j < 1`
- **Persistence:** `P = Σ α_i + Σ β_j` (close to 1 for most return
  series)
- **Half-life of a variance shock:** `log(0.5) / log(P)` periods

**"GARCH(1,1) is enough" folklore:** Bollerslev, Engle & Nelson
(1994) show that for most financial return series, GARCH(1,1) with
a constant conditional mean and Gaussian innovations is hard to
beat in terms of in-sample fit. Higher-order GARCHs and
asymmetric extensions sometimes help marginally. *But* Gaussian
innovations are a known misspecification — Student-t innovations
fit much better.

**Estimation: QMLE (Bollerslev & Wooldridge 1992).** The conditional
mean and variance are jointly estimated by maximum likelihood
under the WRONG distribution (typically Gaussian). QMLE is
CONSISTENT for the conditional mean and variance parameters
even if the distribution is misspecified. The standard errors need
to be adjusted for the misspecification (use the "sandwich" SE).

**Demo 01** fits GARCH(1,1) via QMLE and reports the persistence,
half-life, and 1-day VaR.

---

## §3 — Asymmetric models: GJR-GARCH and EGARCH

Both models capture the **leverage effect** — negative returns
raise volatility more than positive returns.

### GJR-GARCH (Glosten-Jagannathan-Runkle 1993)

```
σ²_t = ω + Σ α_i * ε²_{t-i} + Σ γ_i * ε²_{t-i} * I[ε_{t-i} < 0] + Σ β_j * σ²_{t-j}
```

The `γ` term gives EXTRA response to negative returns. Persistence
in the GJR framework is `Σ α_i + Σ β_j + ½ * Σ γ_i` (the `½` is
because the indicator averages to ½ over time).

### EGARCH (Nelson 1991)

```
log(σ²_t) = ω + Σ α_i * (|z_{t-i}| - E|z|) + Σ γ_i * z_{t-i} + Σ β_j * log(σ²_{t-j})
```

- `z_t = ε_t / σ_t` is the STANDARDIZED shock
- `E|z| = √(2/π) ≈ 0.7979` for standard normal
- The `α` term is the MAGNITUDE effect (always positive — large |z|
  raises log-vol)
- The `γ` term is the SIGN effect (γ < 0 means negative z raises
  vol more)
- **Positivity is automatic** — no parameter constraints (except
  |β| < 1 for stationarity)
- Stationarity: `|β| < 1` (NOT `β < 1` as in GARCH)

**The News Impact Curve (Engle & Ng 1993):** plot `h(u) = E[σ²_t |
ε_{t-1} = u]` as a function of `u`. For symmetric GARCH, the NIC
is symmetric around `u = 0`. For GJR / EGARCH, the NIC is
asymmetric — steeper for `u < 0`. This is the visual diagnostic
for leverage.

**Demo 02** fits GJR-GARCH and shows the News Impact Curve.
**Demo 03** fits EGARCH and shows the log-vol dynamics.

### When to use GARCH vs GJR vs EGARCH

| Question | Model |
|---|---|
| Is the data exchangeable in sign? | GARCH (symmetric) |
| Does the data show leverage? | GJR (parsimonious) or EGARCH (more flexible) |
| Do you want unconstrained parameters (for MCMC)? | EGARCH |
| Do you need long-horizon forecasts? | GARCH (analytical), EGARCH (numerical) |
| Is the time series long (T > 5000)? | Any model is fine |
| Is the time series short (T < 500)? | GARCH (parsimonious) |

---

## §4 — Multivariate GARCH

The goal: model the JOINT distribution of multiple return series
with time-varying correlations.

### CCC (Bollerslev 1990)

```
H_t = D_t * R * D_t
```

- `D_t = diag(σ_{1,t}, σ_{2,t}, ...)` is the diagonal of marginal
  conditional SDs
- `R` is a CONSTANT correlation matrix
- Simple, but often too restrictive (correlations vary over time)

### DCC (Engle 2002)

```
H_t = D_t * R_t * D_t
R_t = Q_t*^(-1) * Q_t * Q_t*^(-1)
Q_t = (1 - a - b) * Q_bar + a * (z_{t-1} z'_{t-1}) + b * Q_{t-1}
```

- `z_t = (ε_{1,t} / σ_{1,t}, ε_{2,t} / σ_{2,t}, ...)` is the
  standardized shock vector
- `Q_t` is a (degenerate) "quasi-correlation" matrix
- `Q_t*` is a diagonal matrix of `sqrt(Q_t[i, i])` for the
  correlation normalization
- `a, b` are scalars (not matrices) — the **parsimonious** DCC

**Estimation:** two-step. First fit univariate GARCH to each
marginal. Then estimate `(a, b)` and `Q_bar` by QML on the
standardized residuals.

**Demo 04** fits DCC to a 2-asset example and shows the
time-varying correlation.

### Other multivariate GARCH models

- **BEKK** (Engle & Kroner 1995) — positive-definite by
  construction; more parameters than DCC
- **GO-GARCH** (van der Weerd 1999) — factor-based
- **Copula-GARCH** (Joe 1997, Patton 2006) — separates marginals
  from dependence

---

## §5 — Risk management: VaR and ES

**Value-at-Risk (VaR):** the α-quantile of the conditional return
distribution. For a 5% VaR, `P(return < -VaR | F_{t-1}) = 0.05`.

**Expected Shortfall (ES):** the conditional expectation of the
return BELOW the VaR. For a 5% VaR,
`ES = -E[return | return < -VaR, F_{t-1}]`.

ES is a *coherent* risk measure (Artzner 1999); VaR is not.

**Backtesting VaR:**

### Kupiec (1995) test
- H0: violation rate = α
- Test statistic: `LR = 2 * [n_v * log(π̂/α) + (n - n_v) * log((1 - π̂)/(1 - α))]`
- `π̂ = n_v / n` is the empirical violation rate
- Under H0, `LR ~ χ²(1)`

### Christoffersen (1998) test
- H0: violations are INDEPENDENT
- Tests whether `P(violation_t | violation_{t-1} = 1)` differs from
  `P(violation_t | violation_{t-1} = 0)`
- `LR_ind = -2 * log(L_indep / L_dep)` ~ `χ²(1)` under H0

**Both tests together:** a well-calibrated VaR has BOTH a correct
violation rate (Kupiec) AND independent violations (Christoffersen).
A model can pass one but fail the other.

**Demo 05** runs both backtests on a Student-t VaR and shows the
difference from a Gaussian VaR.

---

## §6 — Stylised facts → model features (summary)

| Stylised fact | Model feature | Demo |
|---|---|---|
| Mean close to zero | Constant mean, residual is the focus | All |
| Non-constant variance | σ²_t depends on past σ² and ε² | 01, 02, 03 |
| Volatility clustering | α, β > 0 (GARCH) | 01 |
| Fat tails | Student-t innovations (NOT Gaussian) | 05 |
| Leverage effect | γ < 0 in GJR / EGARCH | 02, 03 |
| Time-varying correlation | DCC | 04 |
| Slow mean reversion | α + β close to 1 (high persistence) | 01 |

---

## §7 — Self-assessment rubric

1. You can explain the stylised facts of financial returns and
   which GARCH feature each one motivates.
2. You can fit a GARCH(1,1), report the parameters, persistence,
   and half-life.
3. You can run the ARCH-LM test on the residuals and report the
   result.
4. You can fit a GJR-GARCH and test for asymmetric effects with
   the News Impact Curve.
5. You can fit an EGARCH and explain why log(σ²) is unconstrained.
6. You can compute 1-day VaR from a fitted GARCH with t-innovations.
7. You can backtest a VaR with the Kupiec and Christoffersen tests
   and interpret the joint result.
8. You can fit a DCC model and report the time-varying correlation.
9. You can defend the choice of (E)GARCH vs realized-GARCH vs
   HAR-RV for a given asset.

---

## §8 — Reading list

1. **Engle (1982)** — "Autoregressive conditional heteroscedasticity
   with estimates of the variance of United Kingdom inflation",
   *Econometrica* — the ARCH paper
2. **Bollerslev (1986)** — "Generalized autoregressive conditional
   heteroskedasticity", *Journal of Econometrics* — the GARCH paper
3. **Bollerslev, Engle & Nelson (1994)** — "ARCH models",
   *Handbook of Econometrics* vol 4 — the canonical reference
4. **Glosten, Jagannathan & Runkle (1993)** — "On the relation
   between the expected value and the volatility of the nominal
   excess return on stocks", *Journal of Finance* — the GJR paper
5. **Nelson (1991)** — "Conditional heteroskedasticity in asset
   returns: A new approach", *Econometrica* — the EGARCH paper
6. **Engle (2002)** — "Dynamic conditional correlation: A simple
   class of multivariate GARCH models", *Journal of Business &
   Economic Statistics* — the DCC paper
7. **Engle & Ng (1993)** — "Measuring and testing the impact of
   news on volatility", *Journal of Finance* — the News Impact
   Curve
8. **Kupiec (1995)** — "Techniques for verifying the accuracy of
   risk management models", *Journal of Derivatives*
9. **Christoffersen (1998)** — "Evaluating interval forecasts",
   *International Economic Review*
10. **Hansen, Huang & Shek (2012)** — "Realized GARCH: a joint
    model for returns and realized measures of volatility",
    *Journal of Applied Econometrics*
11. **Francq & Zakoian (2019)** — *GARCH Models: Structure,
    Statistical Inference and Financial Applications* — the modern
    textbook

---

## §9 — Refinement log

- **v0.2.0 (2026-06-15):** Promoted from scaffold to full deep-dive.
  Added 4 demos: GJR, EGARCH, DCC, VaR backtest. Expanded SKILL.md to
  ~600 lines, added INDEX.md, REFINEMENT.md,
  references/arch-package-quirks.md (planned).
- **v0.1.0 (2026-06-15):** SCAFFOLD. 1 working demo
  (GARCH(1,1) + VaR + Kupiec). Sections 1-7 were outlines.

---

*Last updated: 2026-06-15 · v0.2.0*
