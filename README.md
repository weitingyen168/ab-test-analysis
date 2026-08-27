# ab-test-analysis

[![CI](https://github.com/weitingyen168/ab-test-analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/weitingyen168/ab-test-analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)

> A rigorous, reproducible A/B-test analysis of a checkout-page redesign, backed
> by a from-scratch, fully unit-tested statistics package.

End-to-end analysis of a randomized online experiment (an A/B test on a
**checkout-page redesign**): a notebook-forward analytical narrative backed by a
small, **fully unit-tested statistics package**. The stats are implemented from
first principles with NumPy/SciPy so every formula is checked against a SciPy
reference in CI, and the whole thing runs on **self-contained synthetic data** —
no downloads, no credentials.

> Why this repo stands out: it treats an A/B test the way a careful analyst
> actually would — **SRM sanity check first**, pooled-SE hypothesis test with a
> confidence interval on the lift, an honest **power/MDE** discussion, and a
> **guardrail** check before recommending a ship. The interesting part isn't
> getting a p-value; it's knowing which p-values to trust.

> **Note:** the dataset is **synthetic**, generated deterministically by
> `data/generate_data.py` with a real +1.5pp conversion effect (and a smaller
> revenue lift) baked in, so the analysis has a known ground truth to recover.

## Experiment

| | |
| --- | --- |
| **Change under test** | redesigned checkout page (`treatment`) vs current (`control`) |
| **Randomization** | user-level, 50/50 |
| **Users** | 20,000 (~10k per arm) |
| **Primary metric** | conversion rate |
| **Secondary metric** | revenue per user (zero-inflated) |
| **Guardrail** | average order value among converters |
| **Design** | two-sided, α = 0.05, target power 80%, MDE +1.5pp |

## Methodology

```mermaid
flowchart LR
    GEN["generate_data.py<br/>fixed-seed synthetic users"] --> CSV["experiment.csv"]
    CSV --> SRM["SRM check<br/>chi-square 50/50"]
    SRM --> PRI["primary: conversion<br/>2-prop z-test + CI + lift"]
    SRM --> SEC["secondary: revenue<br/>Welch t-test + CI"]
    PRI --> EFF["effect size<br/>Cohen's h"]
    PRI --> PWR["power / MDE"]
    SEC --> GRD["guardrail: AOV"]
    EFF --> DEC["decision & recommendation"]
    PWR --> DEC
    GRD --> DEC
```

The core math lives in `src/stats.py` as pure functions:

- **Two-proportion z-test** with the *pooled* standard error (for the hypothesis test).
- **Confidence interval for a difference in proportions** with the *unpooled* SE.
- **Welch's t-test** wrapper + a **CI for a difference in means** (Welch–Satterthwaite df).
- **Relative lift** and **Cohen's h** effect size.
- **Sample-ratio-mismatch (SRM)** chi-square goodness-of-fit check.
- **Power** and **sample-size** helpers for two proportions.

## Results

Primary metric — **conversion** (treatment vs control):

| group | conversion | absolute lift | relative lift | z | p-value | 95% CI (abs) |
| --- | --- | --- | --- | --- | --- | --- |
| control | 12.21% (1,213 / 9,938) | — | — | — | — | — |
| treatment | 13.30% (1,338 / 10,062) | **+1.09 pp** | **+8.9%** | 2.31 | **0.021** | **[+0.17 pp, +2.02 pp]** |

Cohen's *h* = 0.033 (small). SRM check: χ² = 0.77, p = 0.38 → **no mismatch**, safe to analyze.

Secondary metric — **revenue per user** (includes non-converting $0 users):

| group | revenue / user | difference | Welch t | p-value | 95% CI |
| --- | --- | --- | --- | --- | --- |
| control | $5.77 | — | — | — | — |
| treatment | $6.78 | **+$1.00** | 3.77 | **<0.001** | **[+$0.48, +$1.52]** |

Guardrail (order value among converters) is **not harmed**. Achieved power for the
observed effect was ~0.64; detecting the +1.5pp MDE at 80% power needs ~7,800 users per arm.

**Decision: ship the redesign** — a significant, directionally consistent lift on
both metrics with no guardrail regression. See the notebook for the full narrative.

<p align="center">
  <img src="assets/conversion_by_group.png" width="46%" alt="Conversion by group with 95% CI error bars" />
  <img src="assets/cumulative_conversion.png" width="52%" alt="Cumulative conversion over the experiment window" />
</p>

## Quick start

```bash
# 1. Install
pip install -r requirements.txt -r requirements-dev.txt

# 2. Generate the (synthetic) experiment data
python data/generate_data.py            # -> data/experiment.csv

# 3. Run the tested stats
pytest -q

# 4. Reproduce the full analysis end-to-end
jupyter nbconvert --to notebook --execute notebooks/ab_test_analysis.ipynb --output executed.ipynb
```

Or just open `notebooks/ab_test_analysis.ipynb` and run all cells.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Tests are fully offline and check every statistical helper in `src/stats.py`
against a SciPy reference (z-test, Welch t-test, confidence intervals, SRM, and
power). `pytest.ini` enables coverage by default
(`--cov=src --cov-report=term-missing`), so a coverage summary prints after every
run and in CI.

## Project layout

```
data/
  generate_data.py   deterministic synthetic-experiment generator (fixed seed)
  experiment.csv     committed generated dataset (~20k users)
src/
  stats.py           pure, tested A/B statistics (z-test, t-test, CIs, SRM, power)
notebooks/
  ab_test_analysis.ipynb   the analytical narrative + charts
assets/                    charts saved by the notebook (PNG)
tests/
  test_stats.py      offline unit tests vs SciPy references
.github/workflows/ci.yml   tests + notebook execution on every push
```

## Roadmap

- CUPED variance reduction using a pre-experiment covariate.
- Sequential testing / always-valid p-values to allow safe peeking.
- Segmented (heterogeneous) treatment effects by device and channel.
- Bayesian analysis (Beta-Binomial) alongside the frequentist view.
- Bootstrap CIs for revenue to sidestep the zero-inflation skew.

## License

MIT © 2026 Wei-Ting Yen — see [LICENSE](LICENSE).
