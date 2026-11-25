# builds the daily table from the raw monthly activity and sleep files
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ACT_COLS = ["Steps", "Non_Wear", "Sedentary", "Light", "Moderate", "Vigorous"]
SLEEP_MAP = {
    "Sleep.Onset.Time": "Sleep_Onset_Time",
    "Rise.Time": "Rise_Time",
    "Total.Elapsed.Bed.Time": "Total_Elapsed_Bed_Time",
    "Total.Sleep.Time": "Total_Sleep_Time",
    "Total.Wake.Time": "Total_Wake_Time",
    "Sleep.Efficiency": "Sleep_Efficiency",
    "Num.Active.Periods": "Num_Active_Periods",
    "Median.Activity.Length": "Median_Activity_Length",
}
OUT_COLS = (
    ["participant_id", "group", "Date"] + ACT_COLS + list(SLEEP_MAP.values())
    + ["sleep_onset_var", "rise_time_var", "phq9_9", "phq9_fs", "pid3", "watch_off", "partial_day", "source_month"]
)
MIN_TST, MIN_EFF = 3600, 20
MIN_HOURS = 20
NAME = re.compile(r"^(\d{3})_(activity|sleep)_[ ,]*month ?(\d+)\.csv$")


def index_files(raw: Path) -> dict[tuple[str, str, int], Path]:
    files = {}
    for p in raw.rglob("*.csv"):
        if p.name.startswith("."):
            continue
        m = NAME.match(p.name)
        if not m:
            print(f"skipping unrecognised file name: {p.name}")
            continue
        files[(m.group(1), m.group(2), int(m.group(3)))] = p
    return files


def read_sleep(p: Path) -> pd.DataFrame:
    s = pd.read_csv(p)
    s = s[s["Night.Starting"] != "Mean"]
    s = s[s["Total.Elapsed.Bed.Time"] > 0]
    s = s.rename(columns=SLEEP_MAP)
    s["_onset_all"], s["_rise_all"] = s["Sleep_Onset_Time"], s["Rise_Time"]
    bad = (s["Total_Sleep_Time"] < MIN_TST) | (s["Sleep_Efficiency"] < MIN_EFF)
    s.loc[bad, list(SLEEP_MAP.values())] = np.nan
    s["Date"] = pd.to_datetime(s["Night.Starting"])
    return s.drop(columns=["Night.Starting"])


def read_activity(p: Path, start: pd.Timestamp | None) -> pd.DataFrame | None:
    a = pd.read_csv(p)
    if "Date" in a.columns and a["Date"].notna().any():
        a["Date"] = pd.to_datetime(a["Date"], errors="coerce")
        first = a.dropna(subset=["Date"]).iloc[0]
        a["Date"] = pd.Timestamp(first["Date"]) + pd.to_timedelta(a["Day.Number"] - first["Day.Number"], unit="D")
    elif start is not None:
        a["Date"] = start + pd.to_timedelta(a["Day.Number"] - 1, unit="D")
    else:
        return None
    vals = a[ACT_COLS + ["Sleep"]]
    a = a[vals.sum(axis=1) > 0].copy()
    moving = a[["Steps", "Sedentary", "Light", "Moderate", "Vigorous"]].sum(axis=1)
    a["watch_off"] = ((a["Sleep"] >= 86400) & (moving == 0)).astype(int)
    hours = a[["Non_Wear", "Sleep", "Sedentary", "Light", "Moderate", "Vigorous"]].sum(axis=1) / 3600
    a["partial_day"] = ((hours < MIN_HOURS) & (a["watch_off"] == 0)).astype(int)
    a.loc[(a["watch_off"] == 1) | (a["partial_day"] == 1), ACT_COLS] = np.nan
    return a[["Date"] + ACT_COLS + ["watch_off", "partial_day"]]


def _digest(p: Path) -> str:
    d = pd.read_csv(p)
    return hashlib.md5(d.select_dtypes("number").drop(columns=["Day.Number"], errors="ignore").to_numpy().tobytes()).hexdigest()


def clock_from_noon(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, format="%H:%M", errors="coerce")
    return ((t.dt.hour * 60 + t.dt.minute) - 12 * 60) % (24 * 60)


def rolling_var(df: pd.DataFrame, col: str) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("pid3"):
        g = g[g[col].notna()]
        out.loc[g.index] = clock_from_noon(g[col]).rolling(7, min_periods=2).std()
    return out


def build(raw: Path, existing: Path | None) -> tuple[pd.DataFrame, list[str]]:
    files = index_files(raw)
    issues = []
    digests = {k: _digest(p) for k, p in files.items()}
    dup = {k for k in digests if any(digests[k] == digests[j] and j[:2] == k[:2] and j[2] < k[2] for j in digests)}
    for k in sorted(dup):
        issues.append(f"{k[0]} {k[1]} month {k[2]} is a copy of an earlier month; ignored")

    rows = []
    for pid, month in sorted({(k[0], k[2]) for k in files}):
        sk, ak = (pid, "sleep", month), (pid, "activity", month)
        s = read_sleep(files[sk]) if sk in files and sk not in dup else None
        if sk in files and sk not in dup:
            first_night = pd.to_datetime(pd.read_csv(files[sk])["Night.Starting"].iloc[0])
            start = first_night - pd.Timedelta(days=1)
        else:
            start = None
        a = read_activity(files[ak], start) if ak in files and ak not in dup else None
        if ak in files and ak not in dup and a is None:
            issues.append(f"{pid} activity month {month}: no dates and no usable sleep file; skipped")
        if ak not in files:
            issues.append(f"{pid} month {month}: activity file missing (sleep only)")
        if sk not in files:
            issues.append(f"{pid} month {month}: sleep file missing")
        parts = [x for x in (a, s) if x is not None and len(x)]
        if not parts:
            continue
        m = parts[0] if len(parts) == 1 else pd.merge(a, s, on="Date", how="outer")
        m["pid3"], m["source_month"] = pid, month
        rows.append(m)

    df = pd.concat(rows, ignore_index=True)
    sleep_cols = list(SLEEP_MAP.values())
    df = (df.sort_values(["pid3", "Date", "source_month"], ascending=[True, True, False])
            .groupby(["pid3", "Date"], as_index=False).first())
    for c in ["watch_off", "partial_day"]:
        df[c] = df[c].fillna(0).astype(int)
    df.loc[df["watch_off"] == 1, sleep_cols] = np.nan
    df = df.sort_values(["pid3", "Date"]).reset_index(drop=True)
    df["sleep_onset_var"] = rolling_var(df, "_onset_all")
    df["rise_time_var"] = rolling_var(df, "_rise_all")
    df = df.drop(columns=["_onset_all", "_rise_all"])
    df = df[df[ACT_COLS + sleep_cols].notna().any(axis=1) | (df["watch_off"] == 1)]

    df["participant_id"] = "DEEPDD-" + df["pid3"]
    df["group"] = pd.Series(pd.NA, index=df.index, dtype="object")
    for c in ["phq9_9", "phq9_fs"]:
        df[c] = np.nan
    if existing is not None:
        ex = pd.read_csv(existing, parse_dates=["Date"])
        ex["pid3"] = ex["participant_id"].str[-3:]
        ids = ex.groupby("pid3")[["participant_id", "group"]].first()
        known = df["pid3"].isin(ids.index)
        df.loc[known, "participant_id"] = df.loc[known, "pid3"].map(ids["participant_id"])
        df.loc[known, "group"] = df.loc[known, "pid3"].map(ids["group"])
        phq = ex.dropna(subset=["phq9_fs"])[["pid3", "Date", "phq9_fs", "phq9_9"]]
        df = df.drop(columns=["phq9_fs", "phq9_9"]).merge(phq, on=["pid3", "Date"], how="left")
        miss = phq.merge(df[["pid3", "Date"]], on=["pid3", "Date"], how="left", indicator=True)
        miss = miss[miss["_merge"] == "left_only"].drop(columns="_merge")
        if len(miss):
            miss["participant_id"] = miss["pid3"].map(ids["participant_id"])
            miss["group"] = miss["pid3"].map(ids["group"])
            miss["watch_off"] = miss["partial_day"] = 0
            df = pd.concat([df, miss], ignore_index=True)
    df = df.sort_values(["pid3", "Date"]).reset_index(drop=True)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    return df[OUT_COLS], issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--existing")
    ap.add_argument("--out", default="data/analysis_dataframe_aligned_v2.csv")
    a = ap.parse_args()
    df, issues = build(Path(a.raw), Path(a.existing) if a.existing else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{df['pid3'].nunique()} participants, {len(df)} rows, "
          f"{int(df['watch_off'].sum())} watch-off days, {int(df['partial_day'].sum())} partial days, "
          f"{df['phq9_fs'].notna().sum()} PHQ-9 scores")
    for i in issues:
        print("  -", i)


if __name__ == "__main__":
    main()
