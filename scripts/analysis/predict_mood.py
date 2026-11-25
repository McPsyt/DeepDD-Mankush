# next-mood prediction
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401 import ema, predict
from comp401.data import DATE, ID

HISTORY = ["last_obs", "mood_mean_7d", "person_mean", "person_sd", "n_prior", "days_ahead"]
NOT_PASSIVE = {ID, DATE, "pid3", "phone_id", "watch_off", "partial_day", "source_month"}


def read_csvs(src: str) -> pd.DataFrame:
    p = Path(src)
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    return pd.concat([pd.read_csv(f) for f in files if not f.name.startswith("._")],
                     ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", required=True)
    ap.add_argument("--survey", action="append",
                    help="activity_name of the survey with the mood item; repeat for translations")
    ap.add_argument("--mood-item", action="append",
                    help="question text of the mood item; repeat for translations")
    ap.add_argument("--match", choices=["exact", "contains"], default="exact")
    ap.add_argument("--name-col", default="activity_name")
    ap.add_argument("--id-col", default=ID)
    ap.add_argument("--time-col", default="timestamp")
    ap.add_argument("--item-col", default="item")
    ap.add_argument("--value-col", default="value")
    ap.add_argument("--slices-col")
    ap.add_argument("--shape", choices=["wide", "long", "nested"])
    ap.add_argument("--value-map", help='JSON, e.g. \'{"Very bad": 1, "Bad": 2}\'')
    ap.add_argument("--list-items", action="store_true", help="print item names and stop")
    ap.add_argument("--daily", help="daily passive table (actigraphy and/or phone features)")
    ap.add_argument("--target", choices=["next_ema", "next_day"], default="next_ema")
    ap.add_argument("--schemes", default="person,time,loso",
                    help="person = per-person models (main with few people); time = pooled, "
                         "later days held out; loso = leave one person out (exploratory)")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default="results/mood")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = read_csvs(a.ema)
    daily = pd.read_csv(a.daily, parse_dates=[DATE]) if a.daily else None

    if not a.list_items and not a.mood_item:
        sys.exit("--mood-item is required (run scripts/prepare/list_ema_items.py to see the question texts)")
    if a.list_items:
        with pd.option_context("display.max_rows", 200, "display.max_colwidth", 60, "display.width", 200):
            print(ema.list_items(raw, id_col=a.id_col, time_col=a.time_col, slices_col=a.slices_col,
                                 name_col=a.name_col)[["activity_name", "item", "n_answers", "min", "max"]])
        return

    answers = ema.load_ema(raw, a.mood_item, survey=a.survey, name_col=a.name_col,
                           id_col=a.id_col, time_col=a.time_col,
                           item_col=a.item_col, value_col=a.value_col, slices_col=a.slices_col,
                           shape=a.shape, match=a.match,
                           value_map=json.loads(a.value_map) if a.value_map else None)
    dm = ema.ema_daily(answers)
    dm.to_csv(out / "ema_daily.csv", index=False)
    print(f"{len(answers)} mood answers, {dm['pid3'].nunique()} participants, "
          f"{len(dm)} person-days with an answer; mood range {answers['mood'].min()} to {answers['mood'].max()}")

    passive_cols = []
    if daily is not None:
        passive_cols = [c for c in daily.columns if c not in NOT_PASSIVE
                        and pd.api.types.is_numeric_dtype(daily[c])]
    units = ema.mood_units(dm, daily, passive_cols, target=a.target)
    passive = passive_cols + (["passive_missing"] if passive_cols else [])
    print(f"{len(units)} prediction units ({a.target}), {len(passive_cols)} passive features")
    print("units per participant:", units.groupby("pid3").size().to_dict())

    for scheme in a.schemes.split(","):
        pred = predict.run(units, HISTORY, passive, scheme, a.train_frac)
        if pred.empty:
            print(f"\n== {scheme} == skipped: not enough rows")
            continue
        summ = predict.summarize(pred, n_boot=a.n_boot)
        pred.to_csv(out / f"predictions_{scheme}.csv", index=False)
        summ.to_csv(out / f"summary_{scheme}.csv", index=False)
        predict.per_person(pred).to_csv(out / f"per_person_{scheme}.csv", index=False)
        print(f"\n== {scheme} ==")
        print(summ[["model", "n", "n_participants", "MAE", "MAE_gain_vs_last_obs", "gain_ci_low",
                    "gain_ci_high", "within_change_rho"]].round(3).to_string(index=False))
        if scheme == "person":
            print("MAE per person:")
            print(predict.per_person(pred).round(3).to_string(index=False))
        if scheme == "loso" and pred[ID].nunique() < 8:
            print("(leave-one-person-out with this few people is exploratory only)")


if __name__ == "__main__":
    main()
