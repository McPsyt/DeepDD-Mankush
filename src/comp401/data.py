# loads the daily and phq9 tables
from __future__ import annotations

import pandas as pd

ID, DATE = "participant_id", "date"


def load_daily(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[DATE])
    return complete_calendar(df)


def complete_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Fill in missing dates for each person."""
    parts = []
    for pid, g in df.groupby(ID):
        g = g.drop_duplicates(DATE).set_index(DATE).sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g[ID] = pid
        parts.append(g.rename_axis(DATE).reset_index())
    out = pd.concat(parts, ignore_index=True)
    cols = [ID, DATE] + [c for c in out.columns if c not in (ID, DATE)]
    return out[cols]


def load_phq9(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[DATE])
    return df.sort_values([ID, DATE]).reset_index(drop=True)


def feature_columns(daily: pd.DataFrame) -> list[str]:
    return [c for c in daily.columns if c not in (ID, DATE)]
