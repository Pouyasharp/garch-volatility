# GARCH and Volatility Modeling — Scaffold

> **Scaffold / outline version (v0.1.0).** A planned PhD-depth
> treatment of GARCH-family volatility models. Sections marked
> `⟳ TBD` are to-be-developed in v0.2.0+.
>
> The one demo that ships with v0.1.0 is a working GARCH(1,1)
> estimation and 1-day VaR backtest on synthetic data.

---

## Status

This repo is a **scaffold** — it ships one working demo
(`demo_01_garch_basics.py`) plus a detailed outline of the planned
content. The full deep-dive (with 5 demos) is targeted for v0.2.0+.

**What works now (v0.1.0):**
- ✅ Complete `SKILL.md` outline (sections 0-8 with TBD markers)
- ✅ `INDEX.md`, `REFINEMENT.md` planned
- ✅ One working demo: GARCH(1,1) fit + VaR backtest on synthetic data
- ✅ `README.md` (this file)
- ✅ Standard `LICENSE` (MIT), `requirements.txt`, `.gitignore`

**What's planned for v0.2.0:**
- ⟳ §1-§6 fully developed
- ⟳ `demo_02_gjr.py` — GJR-GARCH (asymmetric response to negative returns)
- ⟳ `demo_03_egarch.py` — EGARCH (log-volatility, no positivity constraint)
- ⟳ `demo_04_dcc.py` — Multivariate DCC (time-varying correlations)
- ⟳ `demo_05_real_data.py` — Daily equity index application

---

## Quick start

```bash
git clone https://github.com/Pouyasharp/garch-volatility.git
cd garch-volatility
pip install -r requirements.txt

python3 demos/demo_01_garch_basics.py
```

The demo prints a step-by-step narrative to stdout and writes a
4-panel figure to `figures/`:

- **A:** Simulated GARCH(1,1) returns
- **B:** True vs estimated conditional volatility
- **C:** Returns + 1-day VaR(5%) + violations
- **D:** Cumulative violation rate vs target 5% (Kupiec backtest)

---

## Repository layout

```
garch-volatility/
├── README.md
├── SKILL.md             # full outline
├── LICENSE              # MIT
├── requirements.txt
├── .gitignore
├── references/          # placeholder for v0.2.0
└── demos/
    └── demo_01_garch_basics.py   # 1 working demo
```

---

## Companion repos

- [`Pouyasharp/arimax-sarimax-tutorial`](https://github.com/Pouyasharp/arimax-sarimax-tutorial) — ARIMA / SARIMAX
- [`Pouyasharp/cointegration-vecm`](https://github.com/Pouyasharp/cointegration-vecm) — cointegration / VECM
- [`Pouyasharp/econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research) — 5-stage parent curriculum

---

## License

MIT. See `LICENSE`.
