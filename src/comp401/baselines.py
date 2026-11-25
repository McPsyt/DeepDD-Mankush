# per-person z-scores using past days only
from __future__ import annotations

import pandas as pd

from .data import DATE, ID


def trailing_zscores(
    daily: pd.DataFrame,
    features: list[str],
    baseline_days: int = 28,
    min_periods: int = 7,
    gap_days: int = 0,
) -> pd.DataFrame:
    """Day t is never part of its own baseline."""
    shift = 1 + gap_days
    z = daily[[ID, DATE]].copy()
    for f in features:
        g = daily.groupby(ID)[f]
        mean = g.transform(lambda s: s.shift(shift).rolling(baseline_days, min_periods=min_periods).mean())
        sd = g.transform(lambda s: s.shift(shift).rolling(baseline_days, min_periods=min_periods).std())
        z[f] = (daily[f] - mean) / sd.where(sd > 0)
    return z


def missingness(daily: pd.DataFrame, features: list[str]) -> pd.Series:
    return daily[features].isna().mean(axis=1)
