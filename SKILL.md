# GARCH and Volatility Modeling — A PhD-Level Deep Dive (Scaffold)

> **Scaffold / outline version (v0.1.0).** A planned PhD-depth
> treatment of GARCH-family volatility models. Sections marked
> `⟳ TBD` are to-be-developed in v0.2.0+.
>
> Standalone deep-dive of the volatility half of Stage 3 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum. (The ARIMA / SARIMAX half is in
> [`arimax-sarimax-tutorial`](https://github.com/Pouyasharp/arimax-sarimax-tutorial);
> the cointegration / VECM half is in
> [`cointegration-vecm`](https://github.com/Pouyasharp/cointegration-vecm).)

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
5. **Fit a multivariate GARCH** (CCC, DCC) and report the
   time-varying correlation structure.

### 0.2 Tool stack

| Layer | Python | R | Stata |
|---|---|---|---|
| ARCH-LM | `statsmodels.stats.diagnostic.het_arch` | `FinTS::ArchTest` | `archlm` |
| Univariate GARCH | `arch.arch.arch_model` (the `arch` package) | `rugarch::ugarchfit` | `arch` |
| Asymmetric (GJR) | `arch.arch.GARCH(p, o=1, q=1)` | `ugarchspec(variance.model=list(model="gjrGARCH"))` | `arch garch` |
| EGARCH | `arch.arch.EGARCH` | `ugarchspec(model="eGARCH")` | — |
| Multivariate | `arch.arch.DCC` | `rmgarch::dccfit` | `mgarch dcc` |
| VaR backtest | manual, `arch` partial | `rugarch::VaRTest` | — |

---

## §1 — Why volatility is special ⟳ TBD

Returns have:
- Mean close to zero (random-walk-like behavior)
- Variance that is *not* constant (volatility clustering)
- Tail behavior fatter than normal (excess kurtosis)
- Asymmetric response: negative returns raise future volatility more
  than positive returns of the same magnitude (leverage effect)

**To be developed:** the stylised facts of financial returns, with
plots.

---

## §2 — ARCH and GARCH ⟳ TBD

**ARCH(q) (Engle 1982):**
`r_t = μ_t + ε_t`,  `ε_t = σ_t * z_t`,  `σ²_t = ω + Σ_{i=1}^q α_i * ε²_{t-i}`

**GARCH(p, q) (Bollerslev 1986):**
`σ²_t = ω + Σ_{i=1}^q α_i * ε²_{t-i} + Σ_{j=1}^p β_j * σ²_{t-j}`

The "GARCH(1,1) is enough" folklore: Bollerslev, Engle & Nelson
(1994) show that for most financial return series, GARCH(1,1) with
a constant conditional mean and Gaussian innovations is hard to beat
in terms of in-sample fit. Higher-order GARCHs and asymmetric
extensions sometimes help marginally.

**Persistence:** `(α + β) < 1` for stationarity. Half-life of a
variance shock = `log(0.5) / log(α + β)`.

**To be developed:** the QMLE estimator, standard errors,
diagnostics, and the News Impact Curve.

---

## §3 — Asymmetric models: GJR-GARCH and EGARCH ⟳ TBD

**GJR-GARCH (Glosten-Jagannathan-Runkle 1993):**
`σ²_t = ω + Σ α_i ε²_{t-i} + Σ γ_i ε²_{t-i} * I[ε_{t-i} < 0] + Σ β_j σ²_{t-j}`

The `γ` term captures the leverage effect: a negative return raises
volatility more than a positive return of the same magnitude.

**EGARCH (Nelson 1991):**
`log(σ²_t) = ω + Σ α_i (|z_{t-i}| - E|z|) + Σ γ_i z_{t-i} + Σ β_j log(σ²_{t-j})`

The log transform guarantees positivity without parameter
constraints. The `γ` term is the asymmetric response.

**To be developed:** the leveraged stochastic volatility model
(Chan-Milne 1997), realized-GARCH (Hansen-Huang-Shek 2012), and
the implied-volatility GARCH (Christensen-Prono 2022).

---

## §4 — Multivariate GARCH ⟳ TBD

**CCC (Bollerslev 1990):**
`H_t = D_t R D_t`  where `D_t = diag(σ_{i,t})` and `R` is a
*constant* correlation matrix.

**DCC (Engle 2002):**
`H_t = D_t R_t D_t`  where `R_t` is a *time-varying* correlation
matrix that follows a GARCH-like recursion.

**To be developed:** the BEKK model, the GO-GARCH, and the
copula-GARCH alternative.

---

## §5 — Risk management: VaR and ES ⟳ TBD

Value-at-Risk: the q-th quantile of the conditional return
distribution. Expected Shortfall: the conditional expectation
below the VaR.

**Backtesting:**
- **Kupiec (1995):** test whether the violation rate matches the
  nominal level.
- **Christoffersen (1998):** test whether violations are
  independent (Markov property).
- **Lopez (1999):** loss-function-based test.

**To be developed:** the GARCH-VaR backtest procedure and a demo
on synthetic data.

---

## §6 — Self-assessment rubric (8 items) ⟳ TBD

1. You can explain the stylised facts of financial returns and
   which GARCH features each one motivates.
2. You can fit a GARCH(1,1), report the parameters, persistence,
   and half-life.
3. You can run the ARCH-LM test on the residuals and report the
   result.
4. You can fit a GJR-GARCH and test for asymmetric effects.
5. You can compute 1-day and 10-day VaR from a fitted GARCH.
6. You can backtest a VaR with the Kupiec and Christoffersen tests.
7. You can fit a DCC model and report the time-varying correlation.
8. You can defend the choice of (E)GARCH vs realized-GARCH vs
   HAR-RV for a given asset.

---

## §7 — Reading list (planned)

1. Engle (1982), "Autoregressive conditional heteroscedasticity
   with estimates of the variance of United Kingdom inflation",
   *Econometrica*
2. Bollerslev (1986), "Generalized autoregressive conditional
   heteroskedasticity", *Journal of Econometrics*
3. Bollerslev, Engle & Nelson (1994), "ARCH models", *Handbook of
   Econometrics* vol 4 — the canonical reference
4. Glosten, Jagannathan & Runkle (1993), "On the relation between
   the expected value and the volatility of the nominal excess
   return on stocks", *Journal of Finance*
5. Nelson (1991), "Conditional heteroskedasticity in asset returns:
   A new approach", *Econometrica* — EGARCH
6. Engle (2002), "Dynamic conditional correlation: A simple class
   of multivariate GARCH models", *Journal of Business & Economic
   Statistics* — DCC
7. Kupiec (1995), "Techniques for verifying the accuracy of risk
   management models", *Journal of Derivatives*
8. Christoffersen (1998), "Evaluating interval forecasts",
   *International Economic Review*
9. Hansen, Huang & Shek (2012), "Realized GARCH: a joint model
   for returns and realized measures of volatility", *Journal of
   Applied Econometrics*
10. Francq & Zakoian (2019), *GARCH Models: Structure, Statistical
    Inference and Financial Applications* — the modern textbook

---

## §8 — Refinement log

- v0.1.0 (2026-06-15): SCAFFOLD. 1 working demo
  (`demo_01_garch_basics.py`) shipped. Sections 1-7 are outlines
  with `⟳ TBD` markers. 10-paper reading list (subject to expansion).

---

*Last updated: 2026-06-15 · v0.1.0 (scaffold)*
