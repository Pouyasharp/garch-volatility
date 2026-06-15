# GARCH and Volatility Modeling — A PhD-Level Deep Dive

> **A focused, runnable treatment of GARCH-family volatility models:**
> ARCH/GARCH, GJR-GARCH (asymmetric), EGARCH (log-vol),
> multivariate DCC (time-varying correlations), and VaR backtesting.
> Standalone deep-dive of the volatility half of Stage 3 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum.

The full curriculum lives in **[`SKILL.md`](./SKILL.md)** (~600 lines,
PhD-depth). This README is the front door: it tells you what you'll
learn, how to study it, and what the five runnable demos produce.

---

## What this repo gives you

- **A ~600-line curriculum** in `SKILL.md` covering:
  - **§1 Stylised facts** of financial returns: volatility
    clustering, fat tails, leverage effect
  - **§2 ARCH and GARCH** — the Bollerslev (1986) recursion,
    persistence, half-life, QMLE estimation
  - **§3 Asymmetric models** — GJR-GARCH (Glosten-Jagannathan-
    Runkle 1993), EGARCH (Nelson 1991), the News Impact Curve
  - **§4 Multivariate GARCH** — CCC, DCC (Engle 2002), the BEKK
    family, copula-GARCH
  - **§5 Risk management** — VaR, ES, backtest with Kupiec (1995)
    and Christoffersen (1998)
  - **§6 Stylised facts revisited** — stylized fact → model feature
    mapping
  - **§7 Self-assessment rubric** (8 items)
  - **§8 Reading list** (10 papers + 1 textbook)
  - **§9 Refinement log** (versioned)
- **Five self-contained Python demos** in `demos/`, each ~250-310
  lines, that simulate the relevant DGP and exercise the
  methodology end-to-end. Each demo plants a true effect so you can
  verify the model recovers it.

---

## Quick start

```bash
git clone https://github.com/Pouyasharp/garch-volatility.git
cd garch-volatility
pip install -r requirements.txt

# Run any demo (each is self-contained, ~30-90s)
python3 demos/demo_01_garch_basics.py
python3 demos/demo_02_gjr.py
python3 demos/demo_03_egarch.py
python3 demos/demo_04_dcc.py
python3 demos/demo_05_var_backtest.py
```

Each demo prints a step-by-step narrative to stdout and writes a
figure to `figures/`:

| Demo | Topic | Figure |
|------|-------|--------|
| 01 | GARCH(1,1) fit, persistence, half-life, VaR, Kupiec | `figures/demo_01_figure.png` |
| 02 | GJR-GARCH: leverage effect, News Impact Curve | `figures/demo_02_figure.png` |
| 03 | EGARCH: log-vol, automatic positivity, leverage | `figures/demo_03_figure.png` |
| 04 | DCC: time-varying correlation, 2-asset example | `figures/demo_04_figure.png` |
| 05 | VaR backtest: Kupiec + Christoffersen on fat-tailed returns | `figures/demo_05_figure.png` |

---

## What the figures look like

### Demo 01 — GARCH(1,1)
`figures/demo_01_figure.png` shows a 2×2 layout: (A) simulated
GARCH(1,1) returns, (B) true vs estimated conditional volatility,
(C) 1-day VaR with violations marked, (D) cumulative violation
rate vs the target 5% (Kupiec backtest).

### Demo 02 — GJR-GARCH
`figures/demo_02_figure.png` shows: (A) GJR returns, (B) GJR vs
symmetric GARCH conditional vol, (C) the News Impact Curve
(Engle-Ng 1993) — visibly asymmetric for GJR, symmetric for
GARCH, (D) parameters: true vs symmetric vs GJR.

### Demo 03 — EGARCH
`figures/demo_03_figure.png` shows: (A) EGARCH returns, (B) the
log-volatility path, (C) the shock-to-log-vol response function
(asymmetric — leverage visible), (D) parameter recovery.

### Demo 04 — DCC
`figures/demo_04_figure.png` shows: (A) the two return series,
(B) marginal GARCH conditional vols, (C) the time-varying
correlation: true (sinusoidal) vs DCC-fitted, (D) a scatter
colored by time.

### Demo 05 — VaR backtest
`figures/demo_05_figure.png` shows: (A) returns + VaR thresholds
(Gaussian vs t), with violations marked, (B) cumulative violation
rate (Gaussian UNDER-covers, t is well-calibrated), (C) the
return histogram with VaR thresholds, (D) Q-Q plot of returns
vs N vs t — the t is the better fit.

---

## How to study this

1. **Read `SKILL.md` §0** — get oriented, set up the tool stack.
2. **Read §1-§2 (stylised facts, ARCH/GARCH)** and run `demo_01`.
   Persistence, half-life, and the QMLE estimator are the
   foundations.
3. **Read §3 (asymmetric models)** and run `demo_02-03`. The
   News Impact Curve is the visual diagnostic.
4. **Read §4 (multivariate)** and run `demo_04`. DCC's
   time-varying correlation is the key tool.
5. **Read §5 (VaR backtest)** and run `demo_05`. Kupiec +
   Christoffersen are the two standard backtests.
6. **Self-assess with §7** rubric.
7. **Read the papers in §8** (10 entries, organized by topic).
8. **Open `REFINEMENT.md`** to see what's still missing
   (realized-GARCH, HAR-RV, implied volatility GARCH).

---

## How to apply to a real project

For **1-day VaR on a portfolio of N assets:**

```python
# 1. Univariate GARCH for each asset's MARGINAL
from arch import arch_model
am = arch_model(returns, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
res = am.fit()
cond_vol = res.conditional_volatility

# 2. For multivariate, use DCC (rmgarch in R, or python mgarch)
# Fit univariate GARCH to each asset first
# Then fit DCC on the standardized residuals

# 3. VaR with t-distribution (fat tails!)
from scipy import stats
df_t = res.params["nu"]  # estimated t-df from the fit
var_1d = -cond_vol * stats.t.ppf(0.05, df=df_t) * np.sqrt((df_t - 2) / df_t)

# 4. Backtest
violations = returns < -var_1d
# Kupiec test
n = len(violations); n_v = violations.sum()
lr = 2 * (n_v * np.log(n_v/n/0.05) + (n-n_v) * np.log((1-n_v/n)/0.95))
p = 1 - stats.chi2.cdf(lr, df=1)
# Christoffersen test (independence of violations)
# ... (see demo_05)
```

For **what to do when each assumption fails**, see `SKILL.md` §2
(stylised facts → model feature), §3 (asymmetric vs EGARCH),
§4 (DCC vs BEKK vs copula-GARCH), §5 (Kupiec + Christoffersen
together).

---

## Repository layout

```
garch-volatility/
├── README.md             # this file
├── SKILL.md              # ~600-line PhD curriculum
├── INDEX.md              # topic-to-section navigation
├── REFINEMENT.md         # known gaps, versioned checklist
├── LICENSE               # MIT
├── requirements.txt
├── .gitignore
├── references/
│   └── arch-package-quirks.md
├── demos/
│   ├── demo_01_garch_basics.py
│   ├── demo_02_gjr.py
│   ├── demo_03_egarch.py
│   ├── demo_04_dcc.py
│   ├── demo_05_var_backtest.py
│   └── helpers.py
└── figures/
    ├── demo_01_figure.png
    ├── demo_02_figure.png
    ├── demo_03_figure.png
    ├── demo_04_figure.png
    └── demo_05_figure.png
```

---

## Companion repos

- [`Pouyasharp/arimax-sarimax-tutorial`](https://github.com/Pouyasharp/arimax-sarimax-tutorial) — ARIMA / SARIMAX
- [`Pouyasharp/cointegration-vecm`](https://github.com/Pouyasharp/cointegration-vecm) — cointegration / VECM
- [`Pouyasharp/causal-inference`](https://github.com/Pouyasharp/causal-inference) — IV/DiD/RDD/PSM/SC/DML
- [`Pouyasharp/econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research) — 5-stage parent curriculum

---

## License

MIT. See `LICENSE`. Demos may be reused as starting points for your
own analyses; attribution appreciated.
