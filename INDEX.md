# GARCH and Volatility — INDEX

> **Quick navigation** for the GARCH / volatility deep-dive skill.
> Read `SKILL.md` top-to-bottom for the curriculum; use this INDEX
> to find a specific topic fast.

---

## File layout

```
garch-volatility/
├── SKILL.md            # ~600 lines — the curriculum
├── INDEX.md            # this file
├── REFINEMENT.md       # versioned checklist + known gaps
├── LICENSE             # MIT
├── requirements.txt
├── .gitignore
├── README.md           # GitHub front door
├── references/
│   └── arch-package-quirks.md
├── demos/
│   ├── demo_01_garch_basics.py      # GARCH(1,1) + VaR
│   ├── demo_02_gjr.py               # GJR-GARCH + News Impact
│   ├── demo_03_egarch.py            # EGARCH + log-vol
│   ├── demo_04_dcc.py               # DCC + time-varying correlation
│   ├── demo_05_var_backtest.py      # Kupiec + Christoffersen
│   └── helpers.py
└── figures/
    ├── demo_01_figure.png
    ├── demo_02_figure.png
    ├── demo_03_figure.png
    ├── demo_04_figure.png
    └── demo_05_figure.png
```

---

## Topic → Section map (SKILL.md)

| Topic | SKILL § | Demo |
|---|---|---|
| Stylised facts of returns | §1 | (background for all) |
| ARCH | §2 | demo_01 |
| GARCH | §2 | demo_01 |
| QMLE estimation | §2 | demo_01 |
| Persistence, half-life | §2 | demo_01 |
| GJR-GARCH | §3 | demo_02 |
| News Impact Curve | §3 | demo_02 |
| EGARCH | §3 | demo_03 |
| Log-vol, unconstrained | §3 | demo_03 |
| CCC | §4 | (text) |
| DCC | §4 | demo_04 |
| VaR | §5 | demo_01, demo_05 |
| Kupiec test | §5 | demo_01, demo_05 |
| Christoffersen test | §5 | demo_05 |
| Expected Shortfall | §5 | (text) |
| Stylised facts → model | §6 | (summary table) |
| Self-assessment rubric | §7 | (8 items) |
| Reading list | §8 | (11 papers) |
| Refinement log | §9 | (versioned) |

---

## How to run everything

```bash
cd /path/to/garch-volatility
pip install -r requirements.txt

python3 demos/demo_01_garch_basics.py
python3 demos/demo_02_gjr.py
python3 demos/demo_03_egarch.py
python3 demos/demo_04_dcc.py
python3 demos/demo_05_var_backtest.py
```

Each demo runs in ~30-90s, prints a step-by-step narrative to stdout,
and writes a figure to `figures/`.

---

*INDEX last updated: 2026-06-15 (v0.2.0)*
