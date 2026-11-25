# next phq9 or gad7 score prediction
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401 import predict
from comp401.baselines import trailing_zscores
from comp401.data import DATE, ID, complete_calendar
from comp401.phone import pid3

HISTORY = ["last_obs", "person_mean", "person_sd", "n_prior", "days_since_prev"]
NOT_PASSIVE = {ID, DATE, "pid3", "phone_id", "watch_off", "partial_day", "source_month"}


def build_units(daily, scores, score_col, window_days=7, max_gap_days=21, min_days=3):
    feats = [c for c in daily.columns if c not in NOT_PASSIVE and pd.api.types.is_numeric_dtype(daily[c])]
    d = complete_calendar(daily[[ID, DATE] + feats])
    z = trailing_zscores(d, feats)
    z["_has"] = d[feats].notna().any(axis=1)
    z["pid3"] = z[ID].map(pid3)
    zs = {k: g.set_index(DATE) for k, g in z.groupby("pid3")}

    s = scores.rename(columns={score_col: "score"}).dropna(subset=["score"]).copy()
    s["pid3"] = s[ID].map(pid3)
    rows = []
    for k, g in s.sort_values(DATE).groupby("pid3"):
        g = g.drop_duplicates(DATE, keep="last").reset_index(drop=True)
        for i in range(1, len(g)):
            gap = (g.loc[i, DATE] - g.loc[i - 1, DATE]).days
            if gap > max_gap_days:
                continue
            prev = g.loc[:i - 1, "score"]
            r = {ID: g.loc[i, ID], "pid3": k, DATE: g.loc[i, DATE], "y": g.loc[i, "score"],
                 "last_obs": prev.iloc[-1], "person_mean": prev.mean(),
                 "person_sd": prev.std() if len(prev) > 1 else np.nan,
                 "n_prior": len(prev), "days_since_prev": gap}
            w = None
            if k in zs:
                end = g.loc[i, DATE]
                w = zs[k].loc[(zs[k].index >= end - pd.Timedelta(days=window_days)) & (zs[k].index < end)]
            n_days = int(w["_has"].sum()) if w is not None else 0
            r["passive_days"] = n_days
            if n_days:
                for f in feats:
                    r[f] = w[f].mean()
                r["passive_missing"] = 1 - w[feats].notna().to_numpy().mean() if len(w) else 1.0
            else:
                r["passive_missing"] = 1.0
            rows.append(r)
    u = pd.DataFrame(rows)
    for f in feats:
        if f not in u:
            u[f] = np.nan
    return u, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--score-col", default="phq9")
    ap.add_argument("--window-days", type=int, default=7)
    ap.add_argument("--max-gap-days", type=int, default=21)
    ap.add_argument("--min-days", type=int, default=3)
    ap.add_argument("--schemes", default="time,loso")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="results/predict_phq9")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(a.daily, parse_dates=[DATE])
    scores = pd.read_csv(a.scores, parse_dates=[DATE])
    units, feats = build_units(daily, scores, a.score_col, a.window_days, a.max_gap_days)
    n_all = len(units)
    units = units[units["passive_days"] >= a.min_days].reset_index(drop=True)
    print(f"{n_all} assessments with a previous score; {len(units)} with >= {a.min_days} days of "
          f"passive data in the {a.window_days} days before ({units[ID].nunique()} participants)")
    units.to_csv(out / "units.csv", index=False)
    passive = feats + ["passive_missing"]
    for scheme in a.schemes.split(","):
        pred = predict.run(units, HISTORY, passive, scheme, a.train_frac)
        summ = predict.summarize(pred, n_boot=a.n_boot)
        pred.to_csv(out / f"predictions_{scheme}.csv", index=False)
        summ.to_csv(out / f"summary_{scheme}.csv", index=False)
        predict.per_person(pred).to_csv(out / f"per_person_{scheme}.csv", index=False)
        print(f"\n== {scheme} ==")
        print(summ[["model", "n", "n_participants", "MAE", "MAE_gain_vs_last_obs", "gain_ci_low",
                    "gain_ci_high", "within_change_rho", "rho_ci_low", "rho_ci_high"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
