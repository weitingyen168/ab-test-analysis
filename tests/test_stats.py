"""Offline unit tests for the stats package.

No network, no external data. The statistics functions are validated against
independent SciPy computations and known closed-form cases.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.stats import (
    ci_diff_means,
    ci_diff_proportions,
    cohens_h,
    power_two_proportions,
    relative_lift,
    sample_size_two_proportions,
    srm_check,
    two_proportion_z_test,
    welch_t_test,
)


# --------------------------------------------------------------------------- #
# Two-proportion z-test
# --------------------------------------------------------------------------- #
def test_z_test_matches_manual_pooled_computation():
    # control: 120/1000, treatment: 150/1000
    xa, na, xb, nb = 150, 1000, 120, 1000
    result = two_proportion_z_test(xa, na, xb, nb)

    p_pool = (xa + xb) / (na + nb)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / na + 1 / nb))
    expected_z = (xa / na - xb / nb) / se
    expected_p = 2 * stats.norm.sf(abs(expected_z))

    assert result.z_stat == pytest.approx(expected_z, rel=1e-12)
    assert result.p_value == pytest.approx(expected_p, rel=1e-12)


def test_z_test_sign_follows_first_group():
    # First group higher -> positive z; swapping flips the sign only.
    up = two_proportion_z_test(150, 1000, 120, 1000)
    down = two_proportion_z_test(120, 1000, 150, 1000)
    assert up.z_stat > 0
    assert down.z_stat < 0
    assert up.z_stat == pytest.approx(-down.z_stat, rel=1e-12)
    assert up.p_value == pytest.approx(down.p_value, rel=1e-12)


def test_z_test_detects_a_real_difference():
    result = two_proportion_z_test(135, 1000, 120, 1000)
    # Not significant at this small n (sanity: p is a valid probability).
    assert 0.0 <= result.p_value <= 1.0
    big = two_proportion_z_test(1350, 10000, 1200, 10000)
    assert big.p_value < 0.05  # same rates, 10x data -> significant


def test_z_test_rejects_bad_input():
    with pytest.raises(ValueError):
        two_proportion_z_test(5, 0, 5, 10)


# --------------------------------------------------------------------------- #
# Confidence interval for a difference in proportions
# --------------------------------------------------------------------------- #
def test_ci_diff_proportions_known_case():
    xa, na, xb, nb = 135, 1000, 120, 1000
    ci = ci_diff_proportions(xa, na, xb, nb, confidence=0.95)

    p_a, p_b = xa / na, xb / nb
    se = math.sqrt(p_a * (1 - p_a) / na + p_b * (1 - p_b) / nb)
    margin = stats.norm.ppf(0.975) * se

    assert ci.estimate == pytest.approx(p_a - p_b)
    assert ci.low == pytest.approx(p_a - p_b - margin)
    assert ci.high == pytest.approx(p_a - p_b + margin)
    assert ci.low < ci.estimate < ci.high


def test_ci_diff_proportions_coverage_on_null():
    # Equal rates -> interval should comfortably contain zero.
    ci = ci_diff_proportions(120, 1000, 120, 1000)
    assert ci.low < 0 < ci.high


def test_ci_wider_for_higher_confidence():
    ci95 = ci_diff_proportions(135, 1000, 120, 1000, confidence=0.95)
    ci99 = ci_diff_proportions(135, 1000, 120, 1000, confidence=0.99)
    assert (ci99.high - ci99.low) > (ci95.high - ci95.low)


# --------------------------------------------------------------------------- #
# Relative lift & Cohen's h
# --------------------------------------------------------------------------- #
def test_relative_lift():
    assert relative_lift(0.12, 0.135) == pytest.approx(0.125)
    assert relative_lift(0.10, 0.10) == 0.0


def test_relative_lift_zero_baseline_raises():
    with pytest.raises(ValueError):
        relative_lift(0.0, 0.1)


def test_cohens_h_matches_formula():
    p1, p2 = 0.135, 0.12
    expected = 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
    assert cohens_h(p1, p2) == pytest.approx(expected)


def test_cohens_h_zero_for_equal_proportions():
    assert cohens_h(0.3, 0.3) == pytest.approx(0.0)


def test_cohens_h_rejects_out_of_range():
    with pytest.raises(ValueError):
        cohens_h(1.2, 0.3)


# --------------------------------------------------------------------------- #
# Welch t-test & mean CI
# --------------------------------------------------------------------------- #
def test_welch_t_test_matches_scipy():
    rng = np.random.default_rng(0)
    a = rng.normal(50, 10, size=200)
    b = rng.normal(47, 12, size=180)

    result = welch_t_test(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)

    assert result.t_stat == pytest.approx(float(ref.statistic), rel=1e-12)
    assert result.p_value == pytest.approx(float(ref.pvalue), rel=1e-12)
    assert result.df > 0


def test_ci_diff_means_contains_estimate_and_matches_se():
    rng = np.random.default_rng(1)
    a = rng.normal(50, 10, size=200)
    b = rng.normal(45, 10, size=200)

    ci = ci_diff_means(a, b, confidence=0.95)
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / a.size + vb / b.size)
    # Welch-Satterthwaite df, recomputed here as an independent reference.
    df = (va / a.size + vb / b.size) ** 2 / (
        (va / a.size) ** 2 / (a.size - 1) + (vb / b.size) ** 2 / (b.size - 1)
    )

    assert ci.estimate == pytest.approx(diff)
    assert ci.low < ci.estimate < ci.high
    # Half-width equals t_crit * se for the Welch df.
    half = (ci.high - ci.low) / 2
    assert half == pytest.approx(stats.t.ppf(0.975, df) * se, rel=1e-9)


def test_ci_diff_means_covers_true_difference_often():
    rng = np.random.default_rng(7)
    true_diff = 2.0
    hits = 0
    trials = 200
    for _ in range(trials):
        a = rng.normal(10 + true_diff, 5, size=300)
        b = rng.normal(10, 5, size=300)
        ci = ci_diff_means(a, b)
        if ci.low <= true_diff <= ci.high:
            hits += 1
    # Nominal 95% coverage; allow slack for finite trials.
    assert hits / trials > 0.90


# --------------------------------------------------------------------------- #
# Sample-ratio mismatch
# --------------------------------------------------------------------------- #
def test_srm_passes_on_balanced_split():
    result = srm_check([10_000, 9_980])
    assert not result.mismatch
    assert result.p_value > 0.05


def test_srm_detects_deliberate_imbalance():
    # A clearly broken 55/45 split at large n should trip the SRM guard.
    result = srm_check([11_000, 9_000])
    assert result.mismatch
    assert result.p_value < 0.001


def test_srm_matches_scipy_chisquare():
    observed = [10_200, 9_800]
    total = sum(observed)
    expected = [total / 2, total / 2]
    chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)
    result = srm_check(observed)
    assert result.chi2 == pytest.approx(chi2)
    assert result.p_value == pytest.approx(p)


def test_srm_custom_expected_ratios():
    # Designed 2:1 split; observed close to it should pass.
    result = srm_check([6_000, 3_010], expected_ratios=[2, 1])
    assert not result.mismatch


# --------------------------------------------------------------------------- #
# Power / sample size
# --------------------------------------------------------------------------- #
def test_sample_size_is_sane_and_monotonic():
    n_big_effect = sample_size_two_proportions(0.12, mde=0.03)
    n_small_effect = sample_size_two_proportions(0.12, mde=0.015)
    # Smaller effects need more users; both should be positive integers.
    assert isinstance(n_small_effect, int)
    assert n_small_effect > n_big_effect > 0
    # Detecting a 1.5pp lift off a 12% base needs roughly ~9-10k per arm.
    assert 7_000 < sample_size_two_proportions(0.12, mde=0.015) < 12_000


def test_power_increases_with_sample_size():
    low = power_two_proportions(0.12, 0.135, n_per_group=2_000)
    high = power_two_proportions(0.12, 0.135, n_per_group=20_000)
    assert 0.0 <= low.power <= high.power <= 1.0
    assert high.power > low.power


def test_power_at_designed_n_meets_target():
    # At the sample size solved for 80% power, achieved power should be ~0.80.
    n = sample_size_two_proportions(0.12, mde=0.015, alpha=0.05, power=0.80)
    result = power_two_proportions(0.12, 0.135, n_per_group=n, alpha=0.05)
    assert result.power == pytest.approx(0.80, abs=0.05)
