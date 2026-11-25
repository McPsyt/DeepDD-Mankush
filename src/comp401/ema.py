# loads ema answers and builds next-mood prediction rows
from __future__ import annotations

import json
import unicodedata

import numpy as np
import pandas as pd

from .phone import TZ, pid3

ID, DATE = "participant_id", "date"


def _parse_time(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().median() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True).dt.tz_convert(TZ)
    return pd.to_datetime(s, utc=True, format="mixed").dt.tz_convert(TZ)


def _json(raw):
    if isinstance(raw, (list, dict)):
        return raw
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    s = str(raw).strip()
    if not s:
        return []
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(s.replace("'", '"'))


def _nested_col(df: pd.DataFrame) -> str | None:
    if "temporal_slices" in df.columns:
        return "temporal_slices"
    for c in df.columns:
        v = df[c].dropna().astype(str).head(20)
        if len(v) and v.str.lstrip().str.startswith("[").mean() > 0.5 and v.str.contains('"item"|\'item\'').any():
            return c
    return None


def _norm(s) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s)).strip().lower().split())


def _option_maps(settings_raw) -> dict[str, dict[str, float]]:
    out = {}
    for q in _json(settings_raw) or []:
        if not isinstance(q, dict):
            continue
        opts = q.get("options") or []
        m = {}
        for i, o in enumerate(opts):
            v = o.get("value", o.get("text")) if isinstance(o, dict) else o
            if v is not None:
                m[_norm(v)] = float(i)
        if m and q.get("text") is not None:
            out[_norm(q["text"])] = m
    return out


def explode_events(df: pd.DataFrame, *, id_col: str = ID, time_col: str = "timestamp",
                   slices_col: str | None = None, name_col: str = "activity_name",
                   settings_col: str = "activity_settings") -> pd.DataFrame:
    col = slices_col or _nested_col(df)
    if col is None:
        raise ValueError(f"no temporal_slices-like column in {list(df.columns)}")
    has_name = name_col in df.columns
    has_set = settings_col in df.columns
    rows = []
    for rid, r in enumerate(df.to_dict("records")):
        opts = _option_maps(r[settings_col]) if has_set else {}
        for k, it in enumerate(_json(r[col]) or []):
            if not isinstance(it, dict):
                continue
            item, val = it.get("item"), it.get("value")
            mapped = np.nan
            if pd.isna(pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]) and val is not None:
                mapped = opts.get(_norm(item), {}).get(_norm(val), np.nan)
            rows.append({ID: r[id_col], "timestamp": r[time_col], "response_id": rid,
                         "activity_name": r[name_col] if has_name else None,
                         "item_index": k, "item": item, "value": val,
                         "value_from_options": mapped})
    return pd.DataFrame(rows, columns=[ID, "timestamp", "response_id", "activity_name", "item_index",
                                       "item", "value", "value_from_options"])


def _match(series: pd.Series, key, how: str) -> pd.Series:
    keys = [key] if isinstance(key, str) else list(key)
    s = series.map(_norm)
    hit = pd.Series(False, index=series.index)
    for k in map(_norm, keys):
        hit |= s.str.contains(k, regex=False) if how == "contains" else s == k
    return hit


def load_ema(df: pd.DataFrame, mood_item, *, survey=None,
             id_col: str = ID, time_col: str = "timestamp", item_col: str = "item",
             value_col: str = "value", slices_col: str | None = None,
             name_col: str = "activity_name", shape: str | None = None, match: str = "exact",
             value_map: dict | None = None) -> pd.DataFrame:
    """Return one row per answer."""
    if shape is None:
        if slices_col or _nested_col(df):
            shape = "nested"
        elif isinstance(mood_item, str) and mood_item in df.columns:
            shape = "wide"
        elif item_col in df.columns and value_col in df.columns:
            shape = "long"
        else:
            raise ValueError(f"Can't find the mood item. Columns are {list(df.columns)}.")

    if survey and name_col in df.columns:
        keep = _match(df[name_col], survey, match)
        if not keep.any():
            raise ValueError(f"No responses for survey {survey!r}. Surveys: "
                             f"{df[name_col].value_counts().index.tolist()[:20]}")
        df = df[keep]

    if shape == "wide":
        out = df[[id_col, time_col, mood_item]].rename(columns={mood_item: "value", id_col: ID,
                                                                time_col: "timestamp"})
        out["value_from_options"] = np.nan
    else:
        if shape == "nested":
            long = explode_events(df, id_col=id_col, time_col=time_col, slices_col=slices_col,
                                  name_col=name_col)
        else:
            long = df[[id_col, time_col, item_col, value_col]].rename(
                columns={id_col: ID, time_col: "timestamp", item_col: "item", value_col: "value"})
            long["value_from_options"] = np.nan
        keep = _match(long["item"], mood_item, match)
        if not keep.any():
            top = long["item"].value_counts().head(15).index.tolist()
            raise ValueError(f"No answers for item {mood_item!r}. Most common items: {top}")
        found = long.loc[keep, "item"].unique()
        if len(found) > 1:
            print(f"warning: {mood_item!r} matches {len(found)} different items: {list(found)[:5]}")
        out = long.loc[keep, [ID, "timestamp", "value", "value_from_options"]]

    v = out["value"]
    if value_map:
        vm = {_norm(k): x for k, x in value_map.items()}
        v = v.map(lambda x: vm.get(_norm(x), x))
    mood = pd.to_numeric(v, errors="coerce")
    mood = mood.fillna(out["value_from_options"])
    n_bad = int((mood.isna() & v.notna()).sum())
    if n_bad > 0:
        print(f"warning: {n_bad} answers are not numbers and have no mapping (use --value-map), e.g. "
              f"{v[mood.isna() & v.notna()].astype(str).unique()[:5].tolist()}")
    out = out.assign(mood=mood)
    out["t"] = _parse_time(out["timestamp"])
    out[DATE] = out["t"].dt.tz_localize(None).dt.normalize()
    out["pid3"] = out[ID].map(pid3)
    out = out.dropna(subset=["mood"]).sort_values([ID, "t"])
    return out[[ID, "pid3", "t", DATE, "mood"]].reset_index(drop=True)


def list_items(df: pd.DataFrame, **kw) -> pd.DataFrame:
    long = explode_events(df, **kw)
    num = pd.to_numeric(long["value"], errors="coerce").fillna(long["value_from_options"])
    long = long.assign(num=num)
    g = long.groupby(["activity_name", "item"], dropna=False)
    out = g.agg(n_answers=("value", "size"), n_participants=(ID, "nunique"),
                share_numeric=("num", lambda s: s.notna().mean()),
                min=("num", "min"), max=("num", "max"), mean=("num", "mean"),
                first_position=("item_index", "median")).reset_index()
    out["top_answers"] = g["value"].agg(
        lambda s: "; ".join(f"{k} ({n})" for k, n in s.astype(str).value_counts().head(6).items())).values
    return out.sort_values(["activity_name", "first_position", "item"]).reset_index(drop=True)


def ema_daily(ema: pd.DataFrame) -> pd.DataFrame:
    return (ema.groupby(["pid3", DATE]).agg(ema_mood=("mood", "mean"), ema_n=("mood", "size"),
                                             ema_id=(ID, "first"))
            .reset_index())


def mood_units(daily_mood: pd.DataFrame, passive: pd.DataFrame | None, passive_cols: list[str],
               target: str = "next_ema", max_gap_days: int = 3) -> pd.DataFrame:
    """One row per EMA day; features never use later days."""
    from .baselines import trailing_zscores
    from .data import complete_calendar

    m = daily_mood.rename(columns={"ema_id": ID}) if ID not in daily_mood else daily_mood
    m = m[[ID, "pid3", DATE, "ema_mood"]].copy()
    units = []
    for k, g in m.groupby("pid3"):
        g = g.sort_values(DATE).reset_index(drop=True)
        cal = g.set_index(DATE)["ema_mood"].asfreq("D")
        roll7 = cal.rolling(7, min_periods=1).mean()
        g["last_obs"] = g["ema_mood"]
        g["mood_mean_7d"] = g[DATE].map(roll7)
        g["person_mean"] = g["ema_mood"].expanding().mean()
        g["person_sd"] = g["ema_mood"].expanding().std()
        g["n_prior"] = np.arange(1, len(g) + 1)
        if target == "next_ema":
            g["y"] = g["ema_mood"].shift(-1)
            g["days_ahead"] = (g[DATE].shift(-1) - g[DATE]).dt.days
            g = g[g["days_ahead"] <= max_gap_days]
        else:
            nxt = g[DATE] + pd.Timedelta(days=1)
            g["y"] = nxt.map(g.set_index(DATE)["ema_mood"])
            g["days_ahead"] = 1
        units.append(g.dropna(subset=["y"]))
    u = pd.concat(units, ignore_index=True)

    if passive is not None and passive_cols:
        p = passive.copy()
        p["pid3"] = p[ID].map(pid3)
        p = complete_calendar(p.drop(columns=["pid3"]))
        z = trailing_zscores(p, passive_cols)
        z["passive_missing"] = p[passive_cols].isna().mean(axis=1)
        z["pid3"] = z[ID].map(pid3)
        z = z.drop(columns=[ID])
        u = u.merge(z, on=["pid3", DATE], how="left")
        u["passive_missing"] = u["passive_missing"].fillna(1.0)
    return u
