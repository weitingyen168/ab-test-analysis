"""Pure statistics functions for A/B test analysis.

Every function here is deterministic and side-effect free so it can be unit
tested directly, including against SciPy references. The math is written out
explicitly (rather than delegated to a single black-box call) so the notebook
can show its work and the tests can pin down each formula.

Conventions
-----------
* Proportion helpers take *successes* and *trials* as integers.
* Difference helpers report ``variant - baseline`` (e.g. treatment - control),
  so a positive number means the variant did better.
* Two-sided p-values throughout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
class ZTestResult(NamedTuple):
    """Result of a two-proportion z-test."""

    z_stat: float
    p_value: float


class TTestResult(NamedTuple):
    """Result of a Welch (unequal-variance) t-test."""

    t_stat: float
    p_value: float
    df: float


class ConfidenceInterval(NamedTuple):
    """A point estimate with a two-sided confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float


class SRMResult(NamedTuple):
    """Result of a sample-ratio-mismatch chi-square check."""

    chi2: float
    p_value: float
    mismatch: bool


class PowerResult(NamedTuple):
    """Statistical power for a two-proportion design."""

    power: float
    alpha: float
    n_per_group: int


@dataclass(frozen=True)
class ProportionSummary:
    """Convenience summary of a single binary metric for one group."""

    successes: int
    trials: int

    @property
    def rate(self) -> float:
        if self.trials == 0:
            return float("nan")
        return self.successes / self.trials


# --------------------------------------------------------------------------- #
# Proportions
# --------------------------------------------------------------------------- #
def two_proportion_z_test(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
) -> ZTestResult:
    """Two-sided two-proportion z-test using the **pooled** standard error.

    Tests H0: p_a == p_b. The pooled SE is the standard choice for the
    hypothesis test (it assumes the null is true); use
    :func:`ci_diff_proportions` for the confidence interval, which uses the
    unpooled SE.
    """
    if trials_a <= 0 or trials_b <= 0:
        raise ValueError("trials must be positive")

    p_a = successes_a / trials_a
    p_b = successes_b / trials_b
    p_pool = (successes_a + successes_b) / (trials_a + trials_b)

    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / trials_a + 1.0 / trials_b))
    if se == 0.0:
        raise ValueError("pooled standard error is zero; cannot compute z")

    z = (p_a - p_b) / se
    p_value = 2.0 * stats.norm.sf(abs(z))
    return ZTestResult(z_stat=z, p_value=p_value)


def ci_diff_proportions(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Wald confidence interval for ``p_a - p_b`` (unpooled SE)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    p_a = successes_a / trials_a
    p_b = successes_b / trials_b
    diff = p_a - p_b

    se = math.sqrt(
        p_a * (1.0 - p_a) / trials_a + p_b * (1.0 - p_b) / trials_b
    )
    z_crit = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    margin = z_crit * se
    return ConfidenceInterval(
        estimate=diff,
        low=diff - margin,
        high=diff + margin,
        confidence=confidence,
    )


def relative_lift(baseline: float, variant: float) -> float:
    """Relative lift of ``variant`` over ``baseline``: ``(variant - baseline) / baseline``."""
    if baseline == 0:
        raise ValueError("baseline must be non-zero to compute relative lift")
    return (variant - baseline) / baseline


def cohens_h(p_a: float, p_b: float) -> float:
    """Cohen's h effect size for the difference between two proportions.

    ``h = 2*arcsin(sqrt(p_a)) - 2*arcsin(sqrt(p_b))``. Rules of thumb:
    0.2 small, 0.5 medium, 0.8 large.
    """
    for p in (p_a, p_b):
        if not 0.0 <= p <= 1.0:
            raise ValueError("proportions must be in [0, 1]")
    phi_a = 2.0 * math.asin(math.sqrt(p_a))
    phi_b = 2.0 * math.asin(math.sqrt(p_b))
    return phi_a - phi_b


# --------------------------------------------------------------------------- #
# Means
# --------------------------------------------------------------------------- #
def welch_t_test(a: Sequence[float], b: Sequence[float]) -> TTestResult:
    """Welch's unequal-variance t-test (thin wrapper over SciPy).

    Returns the t statistic, two-sided p-value, and Welch-Satterthwaite
    degrees of freedom.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("each sample needs at least two observations")

    res = stats.ttest_ind(a, b, equal_var=False)
    df = _welch_df(a, b)
    return TTestResult(t_stat=float(res.statistic), p_value=float(res.pvalue), df=df)


def ci_diff_means(
    a: Sequence[float],
    b: Sequence[float],
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Welch confidence interval for the difference in means ``mean(a) - mean(b)``."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("each sample needs at least two observations")

    diff = float(a.mean() - b.mean())
    se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    df = _welch_df(a, b)
    t_crit = stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df)
    margin = t_crit * se
    return ConfidenceInterval(
        estimate=diff,
        low=diff - margin,
        high=diff + margin,
        confidence=confidence,
    )


def _welch_df(a: np.ndarray, b: np.ndarray) -> float:
    """Welch-Satterthwaite degrees of freedom."""
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = a.size, b.size
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    if den == 0:
        return float(na + nb - 2)
    return float(num / den)


# --------------------------------------------------------------------------- #
# Sample-ratio mismatch
# --------------------------------------------------------------------------- #
def srm_check(
    observed: Sequence[int],
    expected_ratios: Sequence[float] | None = None,
    alpha: float = 0.001,
) -> SRMResult:
    """Sample-ratio-mismatch chi-square goodness-of-fit test.

    A/B assignment should match the intended split (default 50/50). A small
    p-value means the observed group sizes are inconsistent with the expected
    ratios -- a red flag for a broken randomizer or logging bug. The default
    ``alpha`` of 0.001 follows common SRM-guard practice.
    """
    observed = np.asarray(observed, dtype=float)
    if observed.ndim != 1 or observed.size < 2:
        raise ValueError("observed must be a 1-D sequence of at least two counts")

    if expected_ratios is None:
        expected_ratios = np.full(observed.size, 1.0 / observed.size)
    expected_ratios = np.asarray(expected_ratios, dtype=float)
    if expected_ratios.size != observed.size:
        raise ValueError("expected_ratios must match observed length")

    total = observed.sum()
    expected = expected_ratios / expected_ratios.sum() * total
    chi2, p_value = stats.chisquare(f_obs=observed, f_exp=expected)
    return SRMResult(chi2=float(chi2), p_value=float(p_value), mismatch=bool(p_value < alpha))


# --------------------------------------------------------------------------- #
# Power / sample size
# --------------------------------------------------------------------------- #
def sample_size_two_proportions(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required sample size **per group** to detect an absolute lift ``mde``.

    Uses the standard normal-approximation formula for comparing two
    proportions with a two-sided test. Returns the ceiling (users per arm).
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must be in (0, 1)")
    if mde <= 0:
        raise ValueError("mde (absolute detectable lift) must be positive")

    p1 = baseline_rate
    p2 = baseline_rate + mde
    if not 0.0 < p2 < 1.0:
        raise ValueError("baseline_rate + mde must be in (0, 1)")

    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    n = ((z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))) / (mde ** 2)
    return int(math.ceil(n))


def power_two_proportions(
    baseline_rate: float,
    variant_rate: float,
    n_per_group: int,
    alpha: float = 0.05,
) -> PowerResult:
    """Statistical power of a two-proportion test at a given per-group size."""
    if n_per_group <= 1:
        raise ValueError("n_per_group must be greater than one")

    p1, p2 = baseline_rate, variant_rate
    effect = abs(p2 - p1)
    se = math.sqrt(p1 * (1 - p1) / n_per_group + p2 * (1 - p2) / n_per_group)
    if se == 0:
        return PowerResult(power=0.0, alpha=alpha, n_per_group=n_per_group)

    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z = effect / se - z_alpha
    power = float(stats.norm.cdf(z))
    return PowerResult(power=power, alpha=alpha, n_per_group=n_per_group)
