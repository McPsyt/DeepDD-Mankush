# lists ema surveys and questions
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401 import ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="CSV export of activity_event (or a folder of CSVs)")
    ap.add_argument("--out", default="ema_items.csv")
    ap.add_argument("--id-col", default="participant_id")
    ap.add_argument("--time-col", default="timestamp")
    ap.add_argument("--slices-col", default="temporal_slices")
    ap.add_argument("--name-col", default="activity_name")
    a = ap.parse_args()
    p = Path(a.src)
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    raw = pd.concat([pd.read_csv(f) for f in files if not f.name.startswith("._")], ignore_index=True)

    print(f"{len(raw)} responses, {raw[a.id_col].nunique()} participants\n")
    if a.name_col in raw.columns:
        s = raw.groupby(a.name_col).agg(responses=(a.id_col, "size"), participants=(a.id_col, "nunique"))
        print("Surveys (activity_name):")
        print(s.sort_values("responses", ascending=False).to_string(), "\n")

    items = ema.list_items(raw, id_col=a.id_col, time_col=a.time_col, slices_col=a.slices_col,
                           name_col=a.name_col)
    items.to_csv(a.out, index=False)
    with pd.option_context("display.max_rows", 500, "display.max_colwidth", 70, "display.width", 250):
        print(items[["activity_name", "item", "n_answers", "n_participants", "share_numeric",
                     "min", "max"]].to_string(index=False))
    mood = items[items["item"].astype(str).str.contains("mood|feel|sad|depress|happy|energy",
                                                        case=False, regex=True)]
    if len(mood):
        print("\nItems that look mood-related:")
        print(mood[["activity_name", "item", "n_answers", "min", "max"]].to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
