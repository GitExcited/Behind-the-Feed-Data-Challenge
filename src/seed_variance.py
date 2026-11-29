"""
Reusable multi-seed experiment runner.

Addresses the Milestone 2 feedback ("the seed value is just 6450 -- use three different seed
values to check the variance in the results with standard deviation") in one shared place
instead of duplicating ad-hoc seed loops per milestone notebook. Any milestone's experiment
(Milestone 2 training/label-noise, Milestone 3 adaptation/robustness, Milestone 4 HITL) can call
`run_over_seeds()` with its own single-seed function -- this module only does the looping,
collection and mean/std summary.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd


def run_over_seeds(fn: Callable[..., dict], seeds: Iterable[int], metric_keys: Iterable[str],
                    **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run `fn(seed=seed, **kwargs)` once per seed, collecting the values at `metric_keys` from
    each call's returned dict.

    `fn` must accept a `seed` keyword and return a flat dict containing at least every key in
    `metric_keys`. Returns `(per_seed_df, summary_df)`:
      - `per_seed_df`: one row per seed, columns = "seed" + metric_keys -- the raw per-run values.
      - `summary_df`: one row per metric, with "mean", "std" (sample std, ddof=1; 0.0 for a
        single seed), and "n_seeds" -- what the result would most often be quoted as.
    """
    metric_keys = list(metric_keys)
    per_seed_rows = []
    for seed in seeds:
        result = fn(seed=seed, **kwargs)
        per_seed_rows.append({"seed": seed, **{k: result[k] for k in metric_keys}})
    per_seed_df = pd.DataFrame(per_seed_rows)

    summary_rows = []
    for key in metric_keys:
        values = per_seed_df[key].to_numpy(dtype=float)
        summary_rows.append({
            "metric": key,
            "mean": values.mean(),
            "std": values.std(ddof=1) if len(values) > 1 else 0.0,
            "n_seeds": len(values),
        })
    summary_df = pd.DataFrame(summary_rows)
    return per_seed_df, summary_df
