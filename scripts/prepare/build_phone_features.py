# builds daily phone features from the exported csvs
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401.phone import DATE, ID, merge_phone, phone_daily, pid3


def read_stream(src: str | None, forced_pid: str | None) -> dict[str, pd.DataFrame]:
    if not src:
        return {}
    p = Path(src)
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    files = [f for f in files if not f.name.startswith("._")]
    out: dict[str, list[pd.DataFrame]] = {}
    for f in files:
        df = pd.read_csv(f)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        if forced_pid:
            df["_pid"] = forced_pid
        elif ID in df.columns:
            df["_pid"] = df[ID].astype(str)
        else:
            df["_pid"] = f.stem
        for raw_id, g in df.groupby("_pid"):
            k = pid3(raw_id) or pid3(str(f))
            if k is None:
                print(f"  skipped {f}: can't tell the participant (use --pid)")
                continue
            g = g.assign(_raw_id=raw_id if ID in df.columns else (forced_pid or k))
            out.setdefault(k, []).append(g)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gps")
    ap.add_argument("--screen")
    ap.add_argument("--calls")
    ap.add_argument("--pid", help="participant id for all given files (single-file use)")
    ap.add_argument("--daily", help="actigraphy daily.csv to merge into")
    ap.add_argument("--out", default="data/v4")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    streams = {name: read_stream(getattr(a, name), a.pid) for name in ("gps", "screen", "calls")}
    pids = sorted(set().union(*[s.keys() for s in streams.values()]))
    parts, cov = [], []
    for k in pids:
        g, s, c = (streams[n].get(k) for n in ("gps", "screen", "calls"))
        d = phone_daily(g, s, c)
        raw = next(x["_raw_id"].iloc[0] for x in (g, s, c) if x is not None)
        d.insert(0, "pid3", k)
        d.insert(0, "phone_id", raw)
        parts.append(d)
        cov.append({"pid3": k, "phone_id": raw, "first_day": d[DATE].min(), "last_day": d[DATE].max(),
                    "gps_days": int((d.get("gps_n_fixes", pd.Series(dtype=float)) >= 12).sum()),
                    "screen_days": int(d.get("screen_n_events", pd.Series(dtype=float)).notna().sum()),
                    "call_days": int((d.get("calls_total", pd.Series(dtype=float)) > 0).sum())})
        print(f"{k}: {len(d)} days ({d[DATE].min():%Y-%m-%d} to {d[DATE].max():%Y-%m-%d})")
    if not parts:
        sys.exit("no input files found")
    phone = pd.concat(parts, ignore_index=True)
    phone.to_csv(out / "phone_daily.csv", index=False)
    pd.DataFrame(cov).to_csv(out / "phone_coverage.csv", index=False)

    if a.daily:
        daily = pd.read_csv(a.daily, parse_dates=[DATE])
        merged = merge_phone(daily, phone)
        merged.to_csv(out / "daily_with_phone.csv", index=False)
        both = merged.dropna(subset=["Steps"] if "Steps" in merged else []).shape[0]
        print(f"merged: {len(merged)} person-days, {merged[ID].nunique()} participants "
              f"({both} with actigraphy steps)")


if __name__ == "__main__":
    main()
