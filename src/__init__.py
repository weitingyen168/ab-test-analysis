"""Tidy, tested statistics for analysing a randomized online experiment.

The public API lives in :mod:`src.stats` and is intentionally made of small,
pure functions so every piece of math can be unit-tested against SciPy.
"""
from src.stats import (
    ProportionSummary,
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

__all__ = [
    "ProportionSummary",
    "ci_diff_means",
    "ci_diff_proportions",
    "cohens_h",
    "power_two_proportions",
    "relative_lift",
    "sample_size_two_proportions",
    "srm_check",
    "two_proportion_z_test",
    "welch_t_test",
]
