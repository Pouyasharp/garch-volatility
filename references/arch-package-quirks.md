# arch package — API Quirks

A living bank of the gotchas that bite when you use the `arch`
Python package for GARCH-family models.

---

## 1. The `o` (asymmetry order) parameter

The `arch_model(..., p, o, q)` constructor has THREE integer
parameters:
- `p` = ARCH order (number of lagged σ² terms)
- `o` = asymmetry order (number of lagged asymmetric terms)
- `q` = GARCH order (number of lagged ε² terms)

```python
# GARCH(1, 1) — symmetric
am = arch_model(r, mean="Zero", vol="GARCH", p=1, o=0, q=1)

# GJR-GARCH(1, 1) — asymmetric (one lagged asymmetric term)
am = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1)

# GJR-GARCH(2, 1) — two asymmetric terms
am = arch_model(r, mean="Zero", vol="GARCH", p=1, o=2, q=1)
```

**Common error:** setting `o=1` but thinking you have a SYMMETRIC
GARCH(2, 1). The `o` parameter is for the *asymmetric* terms only.
For pure GARCH(2, 1), use `o=0` and `q=2`.

---

## 2. The `vol` parameter

`arch_model(..., vol="GARCH")` selects the volatility model:
- `"GARCH"` (default) — symmetric or asymmetric
- `"EGARCH"` — Nelson (1991) log-vol
- `"APARCH"` — Ding-Granger-Engle (1993) power-GARCH
- `"HARCH"` — heterogeneous ARCH (Müller 1993)
- `"Constant"` — fixed variance (no GARCH)

**`vol="GARCH"` with `o=0` is symmetric GARCH.**
**`vol="GARCH"` with `o>0` is GJR-GARCH.** Same code path, different
parameterization.

---

## 3. The `mean` parameter

`arch_model(..., mean=...)`:
- `"Zero"` — zero mean (residuals are returns directly)
- `"Constant"` — non-zero constant mean
- `"ARX"` — autoregressive with exogenous regressors
- `"LS"` — least-squares (no mean model — use a known mean)
- `"AR"` — pure autoregressive
- `"HARX"` — heterogeneous AR with exogenous regressors

**Common error:** using `mean="Constant"` with returns that are
already de-meaned. The model will ESTIMATE the mean, but if the
returns are already de-meaned, the constant will be near zero.
The de-meaning changes the variance estimate by `~ r̄²` which is
small but not zero.

For most financial returns, `mean="Zero"` is fine (or `mean="Constant"`
and let the model estimate).

---

## 4. The `dist` parameter

`arch_model(..., dist=...)`:
- `"normal"` (default) — Gaussian
- `"t"` — Student-t
- `"skewt"` — Hansen's skewed Student-t
- `"ged"` — generalized error distribution

**Always use `"t"` for financial returns.** Gaussian under-covers
in the tails. The `t` distribution has one extra parameter (the
degrees of freedom), and AIC/BIC will favor it.

---

## 5. Reading the fitted parameters

```python
res = am.fit(disp="off")
print(res.params)
# For GARCH(1, 1) with normal:
#   omega, alpha[1], beta[1]
# For GJR-GARCH(1, 1):
#   omega, alpha[1], gamma[1], beta[1]
# For EGARCH(1, 1):
#   omega, alpha[1], gamma[1], beta[1]
```

**The naming convention:**
- `alpha[1]` is the FIRST α term (always `[1]`)
- `beta[1]` is the FIRST β term
- `gamma[1]` is the FIRST γ term (for asymmetric models)
- Multiple lags are `alpha[2]`, `alpha[3]`, etc.

For GJR: `alpha[1] + beta[1] + gamma[1]/2` is the persistence.
For symmetric GARCH: `alpha[1] + beta[1]` is the persistence.

---

## 6. QMLE standard errors and the sandwich

QMLE (Bollerslev-Wooldridge 1992) is consistent even under
misspecification, but the reported SE is wrong under misspecification.

For correct SE under misspecification:
```python
res = am.fit(disp="off", cov_type="robust")
```

The `cov_type="robust"` option uses the sandwich (BHHH or HAC)
estimator, which is consistent under misspecification.

---

## 7. `conditional_volatility` returns σ (NOT σ²)

```python
sigma = res.conditional_volatility  # this is σ_t, NOT σ²_t
sigma2 = sigma ** 2                  # for σ²_t
```

To get VaR:
```python
from scipy import stats
# Normal innovations:
var_1d = sigma * stats.norm.ppf(0.05)  # negative number
# Student-t innovations:
df = res.params["nu"]  # estimated t-df
var_1d = sigma * stats.t.ppf(0.05, df=df) * np.sqrt((df - 2) / df)
```

**Common error:** `sigma * stats.norm.ppf(0.05)` — this is correct
BECAUSE ppf(0.05) is negative (-1.645), and the VaR is the negative
of this. The result is negative, and the loss is `−return > −VaR`.

---

## 8. The `arch_model(..., rescale=...)` parameter

For numerical stability with very small or very large data, use
`rescale=True` to internally scale the data. The reported
parameters are in the SCALED units — to convert back, multiply ω
by `rescale**2` and α, β, γ by 1.

```python
# Without rescale:
am = arch_model(r * 100, mean="Zero", vol="GARCH", p=1, o=0, q=1)
# omega will be ~ 100x larger than for r

# With rescale:
am = arch_model(r * 100, mean="Zero", vol="GARCH", p=1, o=0, q=1, rescale=True)
# Parameters are in the SCALED units; back-transform manually
```

---

## 9. Multivariate GARCH is LIMITED in the `arch` package

The `arch` Python package supports univariate GARCH well but
multivariate is limited. For DCC, you usually need:
- The `R` `rmgarch` package (the gold standard)
- The Python `mgarch` package (a thin wrapper, not as complete)
- Implement DCC manually (2-step: fit univariate GARCH, then
  estimate a, b by QML on the standardized residuals)

Demo 04 implements DCC manually.

---

## 10. Forecasting: `res.forecast(horizon=N)`

```python
forecast = res.forecast(horizon=5)
# forecast.variance is a DataFrame with columns h.1, h.2, ..., h.N
# Each column is the forecast of σ²_{t+h} for the next N periods
# Row 0 is the forecast from the END of the in-sample data
```

**For multi-step forecasts:** the forecast is computed assuming
E[ε²] = 0 for future shocks, so the forecast converges to the
unconditional variance `ω / (1 - α - β)`.

**Monte Carlo VaR:** for multi-step VaR, use simulation:
```python
sims = res.forecast(horizon=N, method="simulation", simulations=10000)
# sims.simulations is a (simulations, N) array of simulated paths
```

---

*Last updated: 2026-06-15*
