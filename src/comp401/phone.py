# daily gps, screen and call features (America/Toronto days)
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ID, DATE = "participant_id", "date"
TZ = "America/Toronto"
EARTH_KM = 6371.0088


def pid3(s: str) -> str | None:
    s = str(s)
    for pat in (r"DD_\d{2}_\d{4}_(\d{3})", r"DD\d{6}(\d{3})", r"DEEPDD[-_]?(\d{3})",
                r"(?:^|[/\\])(\d{3})(?=[_.\-])"):
        m = re.search(pat, s, flags=re.I)
        if m:
            return m.group(1)
    return None


def to_local(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True, format="mixed").dt.tz_convert(TZ)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def clean_gps(df: pd.DataFrame, max_accuracy_m: float = 100.0) -> pd.DataFrame:
    g = df[["timestamp", "accuracy", "latitude", "longitude"]].copy()
    g["t"] = to_local(g["timestamp"])
    g = g.dropna(subset=["latitude", "longitude"])
    g = g[g["accuracy"] < max_accuracy_m]
    g = g.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    g[DATE] = g["t"].dt.tz_localize(None).dt.normalize()
    g["hour"] = g["t"].dt.hour
    return g


def find_home(g: pd.DataFrame, cell_deg: float = 0.002) -> tuple[float, float] | None:
    """Most common night location. Uses the full recording."""
    if g.empty:
        return None
    night = g[g["hour"] < 6]
    src = night if len(night) >= 5 else g
    cells = (src["latitude"] / cell_deg).round().astype(int).astype(str) + "_" + \
            (src["longitude"] / cell_deg).round().astype(int).astype(str)
    top = cells.value_counts().index[0]
    sel = src[cells == top]
    return float(sel["latitude"].median()), float(sel["longitude"].median())


def gps_daily(df: pd.DataFrame, min_fixes: int = 12, home_radius_m: float = 200.0,
              cell_deg: float = 0.002, max_speed_kmh: float = 250.0,
              routine_days: int = 14) -> pd.DataFrame:
    """Daily GPS features."""
    g = clean_gps(df)
    cols = ["gps_n_fixes", "distance_km", "location_variance", "location_entropy", "n_places",
            "max_dist_home_km", "time_away_frac", "time_away_h", "routine_regularity"]
    if g.empty:
        return pd.DataFrame(columns=[DATE] + cols)
    home = find_home(g, cell_deg)
    g["cell"] = (g["latitude"] / cell_deg).round().astype(int).astype(str) + "_" + \
                (g["longitude"] / cell_deg).round().astype(int).astype(str)
    g["d_home_km"] = haversine_km(g["latitude"], g["longitude"], home[0], home[1])

    rows = []
    hour_cells = {}
    for day, d in g.groupby(DATE):
        r = {DATE: day, "gps_n_fixes": len(d)}
        hour_cells[day] = d.groupby("hour")["cell"].agg(lambda s: s.mode().iloc[0])
        if len(d) >= min_fixes:
            step = haversine_km(d["latitude"].values[:-1], d["longitude"].values[:-1],
                                d["latitude"].values[1:], d["longitude"].values[1:])
            dt_h = d["t"].diff().dt.total_seconds().to_numpy()[1:] / 3600
            ok = (dt_h > 0) & (step / np.where(dt_h > 0, dt_h, np.nan) <= max_speed_kmh)
            p = d["cell"].value_counts(normalize=True).values
            away = d["d_home_km"] > home_radius_m / 1000
            r.update(
                distance_km=float(step[ok].sum()),
                location_variance=float(np.log(d["latitude"].var() + d["longitude"].var() + 1e-10)),
                location_entropy=float(max(0.0, -(p * np.log(p)).sum())),
                n_places=int(d["cell"].nunique()),
                max_dist_home_km=float(d["d_home_km"].max()),
                time_away_frac=float(away.mean()),
                time_away_h=float(away.mean() * 24),
            )
        rows.append(r)
    out = pd.DataFrame(rows).reindex(columns=[DATE] + cols)

    days = sorted(hour_cells)
    reg = {}
    for i, day in enumerate(days):
        prev = [p for p in days[:i] if (day - p).days <= routine_days]
        if not prev:
            continue
        today = hour_cells[day]
        scores = []
        for p in prev:
            both = today.index.intersection(hour_cells[p].index)
            if len(both) >= 4:
                scores.append((today[both] == hour_cells[p][both]).mean())
        if scores:
            reg[day] = float(np.mean(scores))
    out["routine_regularity"] = out[DATE].map(reg)
    low = out["gps_n_fixes"] < min_fixes
    out.loc[low, "routine_regularity"] = np.nan
    return out


def clean_screen(df: pd.DataFrame, dup_seconds: float = 1.0) -> pd.DataFrame:
    s = df[["timestamp", "state"]].copy()
    s["t"] = to_local(s["timestamp"])
    s["state"] = s["state"].astype(str).str.strip().str.lower()
    s = s[s["state"].isin(["on", "off"])].sort_values("t").reset_index(drop=True)
    gap = s["t"].diff().dt.total_seconds()
    dup = (s["state"] == s["state"].shift()) & (gap < dup_seconds)
    return s[~dup].reset_index(drop=True)


def screen_daily(df: pd.DataFrame, max_on_gap_min: float = 10.0,
                 night_hours: tuple[int, int] = (0, 6)) -> pd.DataFrame:
    """Daily screen features."""
    s = clean_screen(df)
    cols = ["screen_n_events", "screen_on_min", "unlocks", "late_night_screen_min"]
    if s.empty:
        return pd.DataFrame(columns=[DATE] + cols)
    nxt = s["t"].shift(-1)
    dur = (nxt - s["t"]).dt.total_seconds().div(60).clip(upper=max_on_gap_min).fillna(0)
    s["on_min"] = np.where(s["state"] == "on", dur, 0.0)
    s["unlock"] = (s["state"] == "on") & (s["state"].shift() != "on")
    s[DATE] = s["t"].dt.tz_localize(None).dt.normalize()
    h = s["t"].dt.hour
    s["night_min"] = np.where((h >= night_hours[0]) & (h < night_hours[1]), s["on_min"], 0.0)
    out = s.groupby(DATE).agg(screen_n_events=("state", "size"), screen_on_min=("on_min", "sum"),
                              unlocks=("unlock", "sum"), late_night_screen_min=("night_min", "sum"))
    return out.reset_index()


CALL_TYPES = ("incoming", "outgoing", "missed")


def calls_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Daily call counts."""
    c = df[["timestamp", "type"]].copy()
    c["t"] = to_local(c["timestamp"])
    c["type"] = c["type"].astype(str).str.strip().str.lower()
    c = c.drop_duplicates(["t", "type"])
    c[DATE] = c["t"].dt.tz_localize(None).dt.normalize()
    out = pd.crosstab(c[DATE], c["type"]).reindex(columns=list(CALL_TYPES), fill_value=0)
    out.columns = [f"calls_{t}" for t in out.columns]
    out["calls_total"] = out.sum(axis=1)
    return out.rename_axis(DATE).reset_index()


def phone_daily(gps: pd.DataFrame | None, screen: pd.DataFrame | None,
                calls: pd.DataFrame | None) -> pd.DataFrame:
    parts = []
    if gps is not None and len(gps):
        parts.append(gps_daily(gps))
    if screen is not None and len(screen):
        parts.append(screen_daily(screen))
    out = None
    for p in parts:
        out = p if out is None else out.merge(p, on=DATE, how="outer")
    call_cols = [f"calls_{t}" for t in CALL_TYPES] + ["calls_total"]
    if calls is not None and len(calls):
        cd = calls_daily(calls)
        out = cd if out is None else out.merge(cd, on=DATE, how="outer")
    if out is None:
        return pd.DataFrame(columns=[DATE])
    for c in call_cols:
        if c not in out.columns:
            out[c] = np.nan
    sensed = pd.Series(False, index=out.index)
    for c in ("gps_n_fixes", "screen_n_events"):
        if c in out.columns:
            sensed |= out[c].fillna(0) > 0
    for c in call_cols:
        out.loc[sensed & out[c].isna(), c] = 0
    return out.sort_values(DATE).reset_index(drop=True)


def merge_phone(daily: pd.DataFrame, phone: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["pid3"] = d[ID].map(pid3)
    p = phone.copy()
    p[DATE] = pd.to_datetime(p[DATE])
    d[DATE] = pd.to_datetime(d[DATE])
    m = d.merge(p.drop(columns=[ID], errors="ignore"), on=["pid3", DATE], how="outer")
    ids = d.groupby("pid3")[ID].first()
    m[ID] = m[ID].fillna(m["pid3"].map(ids))
    if "phone_id" in m.columns:
        m[ID] = m[ID].fillna(m["phone_id"])
    m = m.drop(columns=["pid3", "phone_id"], errors="ignore")
    return m.sort_values([ID, DATE]).reset_index(drop=True)
