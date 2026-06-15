# Refinement Checklist — `garch-volatility`

This file is the **living to-do list** for the curriculum. The protocol:

1. **Quarterly** — pick 3 of these items and turn them into demos or
   wiki pages.
2. **Per item** — when added, bump `version` in `SKILL.md` and append
   to "What changed" below.
3. **Yearly** — rewrite one section from scratch using the items
   added in that year.

---

## v0.3.0 — what's planned for the next iteration

### §3 Asymmetric models
- [ ] Add: Threshold-GARCH (Zakoian 1994)
- [ ] Add: APARCH (Ding-Granger-Engle 1993) — the most general
  power-GARCH family
- [ ] Demo: APARCH fit on synthetic data

### §4 Multivariate
- [ ] Add: BEKK (Engle-Kroner 1995) full implementation
- [ ] Add: GO-GARCH (factor-based) via PCA
- [ ] Add: copula-GARCH (Gaussian, t, Clayton, Gumbel)
- [ ] Add: HAC-robust DCC (Newey-West on standardized residuals)
- [ ] Demo: 3-asset DCC with real returns

### §5 Risk management
- [ ] Add: Expected Shortfall (ES) with the Acerbi-Szekely (2014)
  backtest
- [ ] Add: dynamic quantile regression (Engle-Manganelli 2004)
  for VaR
- [ ] Add: CAViaR model
- [ ] Add: risk-measure optimization

### Cross-cutting
- [ ] Add: realized-GARCH (Hansen-Huang-Shek 2012)
- [ ] Add: HAR-RV (Corsi 2009) — heterogeneous autoregressive model
  for realized volatility
- [ ] Add: implied-volatility GARCH (Christensen-Prono 2022)
- [ ] Real-data case study: a portfolio of 3-5 equity ETFs

---

## What changed (v0.1.0 → v0.2.0)

- **v0.2.0 (2026-06-15):** Promoted from scaffold to full deep-dive.
  - Added demo 02 (GJR-GARCH) — fits symmetric and asymmetric GARCH,
    compares News Impact Curves, demonstrates leverage recovery.
  - Added demo 03 (EGARCH) — fits EGARCH on synthetic data,
    shows the log-vol dynamics and the asymmetric shock-to-vol
    response.
  - Added demo 04 (DCC) — fits bivariate DCC with time-varying
    correlation; shows the recovery of a planted sinusoidal
    correlation cycle.
  - Added demo 05 (VaR backtest) — fits GARCH on Student-t
    innovations; runs Kupiec + Christoffersen; shows that the
    Gaussian VaR under-covers but the t VaR is well-calibrated.
  - Expanded SKILL.md from ~70-line outline to ~600-line PhD
    curriculum.
  - Added INDEX.md, REFINEMENT.md (this file), and
    references/arch-package-quirks.md (planned).

- **v0.1.0 (2026-06-15):** SCAFFOLD. 1 working demo (GARCH(1,1) +
  VaR + Kupiec). Sections 1-7 were outlines.

---

*Last updated: 2026-06-15 · v0.2.0*
