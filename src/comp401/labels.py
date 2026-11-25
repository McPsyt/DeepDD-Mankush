# phq9 worsening labels
from __future__ import annotations

import pandas as pd

from .data import DATE, ID


def worsening_labels(phq9: pd.DataFrame, threshold: int = 5, window_days: int = 14) -> pd.DataFrame:
    """Label is 1 if the score rose by at least threshold."""
    out = []
    for pid, g in phq9.sort_values(DATE).groupby(ID):
        prev = g["phq9"].shift(1)
        for (_, r), pv in zip(g.iterrows(), prev):
            if pd.isna(pv):
                continue
            out.append(
                {
                    ID: pid,
                    "assessment_date": r[DATE],
                    "window_start": r[DATE] - pd.Timedelta(days=window_days),
                    "phq9": r["phq9"],
                    "phq9_prev": int(pv),
                    "change": float(r["phq9"] - pv),
                    "label": int(r["phq9"] - pv >= threshold),
                }
            )
    return pd.DataFrame(out)
