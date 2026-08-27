"""Deterministic synthetic data generator for the A/B test analysis.

Simulates a randomized online experiment on a checkout / landing-page change
for an e-commerce store. Everything is generated from a fixed seed so the
committed ``data/experiment.csv`` is fully reproducible -- no downloads.

The generator bakes in a real (but modest) treatment effect:

* Conversion:  control ~12.0%  ->  treatment ~13.5%  (a genuine lift, plus noise)
* Revenue:     a smaller lift in average order value among converters.

Covariates (device, channel) shift the *baseline* conversion propensity so the
data looks realistic, but because assignment is a fair coin flip they stay
balanced across arms -- exactly what a healthy experiment should show.

    python data/generate_data.py                 # writes data/experiment.csv
    python data/generate_data.py --n 20000 --out data/experiment.csv
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Target effect sizes (the "ground truth" the analysis should recover).
BASE_CONVERSION = 0.120          # control baseline conversion rate
TREATMENT_UPLIFT = 0.015         # absolute lift on conversion (-> ~13.5%)
CONVERTER_AOV = 48.0             # mean order value (USD) among control converters
TREATMENT_AOV_UPLIFT = 3.0       # extra average order value in treatment

DEVICES = ("desktop", "mobile", "tablet")
DEVICE_WEIGHTS = (0.45, 0.48, 0.07)
# Device shifts baseline propensity (mobile checkout is a bit harder).
DEVICE_EFFECT = {"desktop": 0.010, "mobile": -0.008, "tablet": -0.004}

CHANNELS = ("organic", "paid", "email", "social")
CHANNEL_WEIGHTS = (0.40, 0.30, 0.15, 0.15)
CHANNEL_EFFECT = {"organic": 0.008, "paid": -0.004, "email": 0.014, "social": -0.010}

EXPERIMENT_DAYS = 14
START_DATE = date(2026, 6, 1)

DEFAULT_N = 20_000
DEFAULT_SEED = 42
DEFAULT_OUT = Path(__file__).resolve().parent / "experiment.csv"


def generate(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the experiment dataset as a tidy DataFrame (one row per user)."""
    rng = np.random.default_rng(seed)

    # Fair 50/50 randomization into control / treatment.
    group = rng.choice(["control", "treatment"], size=n, p=[0.5, 0.5])
    device = rng.choice(DEVICES, size=n, p=DEVICE_WEIGHTS)
    channel = rng.choice(CHANNELS, size=n, p=CHANNEL_WEIGHTS)

    # Per-user assignment date, spread over the experiment window.
    day_offsets = rng.integers(0, EXPERIMENT_DAYS, size=n)
    assign_date = np.array([START_DATE + timedelta(days=int(d)) for d in day_offsets])

    # Build each user's true conversion probability from baseline + covariates
    # + treatment effect, then clip to a sane range.
    dev_shift = np.array([DEVICE_EFFECT[d] for d in device])
    chan_shift = np.array([CHANNEL_EFFECT[c] for c in channel])
    treat_shift = np.where(group == "treatment", TREATMENT_UPLIFT, 0.0)

    p_convert = BASE_CONVERSION + dev_shift + chan_shift + treat_shift
    p_convert = np.clip(p_convert, 0.01, 0.99)
    converted = (rng.random(n) < p_convert).astype(int)

    # Revenue is zero-inflated: only converters spend anything. Among converters
    # the order value is a noisy gamma with a small treatment lift on the mean.
    mean_aov = CONVERTER_AOV + np.where(group == "treatment", TREATMENT_AOV_UPLIFT, 0.0)
    shape = 4.0
    scale = mean_aov / shape
    order_value = rng.gamma(shape=shape, scale=scale, size=n)
    revenue = np.where(converted == 1, order_value, 0.0)
    revenue = np.round(revenue, 2)

    df = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "assign_date": [d.isoformat() for d in assign_date],
            "group": group,
            "device": device,
            "channel": channel,
            "converted": converted,
            "revenue": revenue,
        }
    )
    return df.sort_values("user_id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic A/B test data.")
    parser.add_argument("--out", "-o", default=str(DEFAULT_OUT))
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate(n=args.n, seed=args.seed)
    df.to_csv(out_path, index=False)

    # ASCII-only summary (console may be cp950 on Windows).
    conv = df.groupby("group")["converted"].mean()
    print("wrote {} rows to {}".format(len(df), out_path))
    print("control conversion:   {:.4f}".format(conv.get("control", float("nan"))))
    print("treatment conversion: {:.4f}".format(conv.get("treatment", float("nan"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
