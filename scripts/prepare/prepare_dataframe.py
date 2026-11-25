# splits the aligned table into daily, phq9 and groups csvs
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401.data import DATE, ID, complete_calendar

TIME_COLS = ["Sleep_Onset_Time", "Rise_Time"]
DROP = ["group", "phq9_9", "phq9_fs"]
EXTRA = ["pid3", "watch_off", "partial_day", "source_month"]


def clock_to_minutes_from_6pm(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, format="%H:%M", errors="coerce")
    m = t.dt.hour * 60 + t.dt.minute
    return (m - 18 * 60) % (24 * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.src, parse_dates=["Date"]).rename(columns={"Date": DATE})
    for c in TIME_COLS:
        df[c] = clock_to_minutes_from_6pm(df[c])

    phq = df.dropna(subset=["phq9_fs"])[[ID, DATE, "phq9_fs"]].rename(columns={"phq9_fs": "phq9"})
    groups = df.groupby(ID)["group"].first().reset_index()
    daily = complete_calendar(df.drop(columns=DROP + [c for c in EXTRA if c in df.columns]))

    daily.to_csv(out / "daily.csv", index=False)
    phq.to_csv(out / "phq9.csv", index=False)
    groups.to_csv(out / "groups.csv", index=False)
    print(f"{daily[ID].nunique()} participants, {len(daily)} person-days "
          f"({daily.drop(columns=[ID, DATE]).isna().all(axis=1).mean():.0%} empty), {len(phq)} PHQ-9 scores")


if __name__ == "__main__":
    main()
