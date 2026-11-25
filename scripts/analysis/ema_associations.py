# within-person lagged associations between ema and passive data
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401 import ema
from comp401.baselines import trailing_zscores
from comp401.data import DATE, ID, complete_calendar
from comp401.phone import pid3

NOT_PASSIVE = {ID, DATE, "pid3", "phone_id", "watch_off", "partial_day", "source_month"}


def rank_series(x: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() > 1:
        out[ok] = rankdata(x[ok])
    return out


def masked_corr(x: np.ndarray, y: np.ndarray, min_n: int) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return np.nan
    a, b = x[m] - x[m].mean(), y[m] - y[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def lagged(x: np.ndarray, lag: int) -> np.ndarray:
    if lag == 0:
        return x
    if lag > 0:
        return np.concatenate([np.full(lag, np.nan), x[:-lag]])
    k = -lag
    return np.concatenate([x[k:], np.full(k, np.nan)])


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(pv))
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def weekday_adjust(s: pd.Series) -> pd.Series:
    return s - s.groupby(s.index.day_of_week).transform("mean")


def carry_residual(m: pd.Series) -> pd.Series:
    prev = m.shift(1)
    ok = m.notna() & prev.notna()
    if ok.sum() < 10:
        return m * np.nan
    b = np.polyfit(prev[ok], m[ok], 1)
    res = m - (b[0] * prev + b[1])
    res[~ok] = np.nan
    return res


def person_tests(mood: pd.Series, preds: pd.DataFrame, lags, n_perm, min_n, rng) -> pd.DataFrame:
    """Permutation tests using circular shifts."""
    y = rank_series(mood.to_numpy(float))
    T = len(y)
    shifts = rng.integers(7, max(8, T - 7), size=n_perm)
    ys = [np.roll(y, s) for s in shifts]
    rows = []
    for name in preds.columns:
        x_full = preds[name].to_numpy(float)
        for lag in lags:
            x = rank_series(lagged(x_full, lag))
            obs = masked_corr(x, y, min_n)
            if not np.isfinite(obs):
                continue
            null = np.array([masked_corr(x, ysh, min_n) for ysh in ys])
            null = null[np.isfinite(null)]
            p = (1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null))
            n = int((np.isfinite(x) & np.isfinite(y)).sum())
            rows.append({"predictor": name, "lag_days": lag, "n_pairs": n, "rho": obs, "p_perm": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_fdr"] = bh_fdr(out["p_perm"].to_numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema", required=True)
    ap.add_argument("--survey", action="append", required=True)
    ap.add_argument("--outcome", action="append", required=True,
                    help='"label=question text|translated question text" (repeat for more outcomes)')
    ap.add_argument("--daily", required=True)
    ap.add_argument("--match", choices=["exact", "contains"], default="exact")
    ap.add_argument("--lags", default="0,1,2,3")
    ap.add_argument("--features", help="comma-separated daily-table columns to use (default all)")
    ap.add_argument("--asymmetry", action="store_true",
                    help="also test separate 'above usual' (up:) and 'below usual' (down:) parts of each deviation")
    ap.add_argument("--weekday", action="store_true",
                    help="remove each person's day-of-week means from the answer and the predictors first")
    ap.add_argument("--carryover", action="store_true",
                    help="use the answer after removing what yesterday's answer predicts "
                         "(tests an effect beyond the answer's own carry-over)")
    ap.add_argument("--min-days", type=int, default=40, help="EMA days needed to analyse a person")
    ap.add_argument("--min-pairs", type=int, default=25)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/assoc")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lags = [int(v) for v in a.lags.split(",")]
    rng = np.random.default_rng(a.seed)

    p = Path(a.ema)
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    raw = pd.concat([pd.read_csv(f) for f in files if not f.name.startswith("._")], ignore_index=True)

    daily = pd.read_csv(a.daily, parse_dates=[DATE])
    all_feats = [c for c in daily.columns if c not in NOT_PASSIVE and pd.api.types.is_numeric_dtype(daily[c])]
    feats = all_feats
    if a.features:
        want = [f.strip() for f in a.features.split(",")]
        missing = [f for f in want if f not in all_feats]
        if missing:
            sys.exit(f"unknown --features {missing}; available: {all_feats}")
        feats = want
    cal = complete_calendar(daily[[ID, DATE] + all_feats])
    z = trailing_zscores(cal, all_feats)
    pred_all = cal[[ID, DATE] + feats].copy()
    for f in feats:
        pred_all[f"dev:{f}"] = z[f]
        if a.asymmetry:
            pred_all[f"up:{f}"] = z[f].clip(lower=0).where(z[f].notna())
            pred_all[f"down:{f}"] = z[f].clip(upper=0).where(z[f].notna())
    pred_all["unusualness"] = z[all_feats].abs().mean(axis=1)
    pred_all["pid3"] = pred_all[ID].map(pid3)
    pcols = [c for c in pred_all.columns if c not in (ID, DATE, "pid3")]

    summary = []
    for spec in a.outcome:
        label, texts = spec.split("=", 1)
        items = [t.strip() for t in texts.split("|") if t.strip()]
        answers = ema.load_ema(raw, items, survey=a.survey, match=a.match)
        dm = ema.ema_daily(answers)
        print(f"\n=== outcome: {label}: {len(answers)} answers, {dm['pid3'].nunique()} people ===")
        res = []
        for k, g in dm.groupby("pid3"):
            if len(g) < a.min_days:
                print(f"  {k}: {len(g)} EMA days, skipped (< {a.min_days})")
                continue
            idx = pd.date_range(g[DATE].min(), g[DATE].max(), freq="D")
            mood = g.set_index(DATE)["ema_mood"].reindex(idx)
            pp = pred_all[pred_all["pid3"] == k].drop_duplicates(DATE).set_index(DATE)[pcols].reindex(idx)
            if pp.notna().sum().sum() == 0:
                print(f"  {k}: no passive data in the EMA period, skipped")
                continue
            if a.weekday:
                mood = weekday_adjust(mood)
                pp = pp.apply(weekday_adjust)
            if a.carryover:
                mood = carry_residual(mood)
            t = person_tests(mood, pp, lags, a.n_perm, a.min_pairs, rng)
            t.insert(0, "pid3", k)
            t.insert(1, "ema_days", len(g))
            res.append(t)
            summary.append({"outcome": label, "pid3": k, "ema_days": len(g), "tests": len(t),
                            "p_below_.05": int((t["p_perm"] < .05).sum()),
                            "expected_by_chance": round(len(t) * .05, 1),
                            "q_below_.10": int((t["q_fdr"] < .1).sum())})
            print(f"  {k}: {len(g)} EMA days, {len(t)} tests, {int((t['p_perm'] < .05).sum())} with p<.05 "
                  f"(~{len(t) * .05:.0f} expected by chance), {int((t['q_fdr'] < .1).sum())} with q<.10")
        if not res:
            continue
        r = pd.concat(res, ignore_index=True)
        wide = r.pivot_table(index=["predictor", "lag_days"], columns="pid3", values=["rho", "p_perm"])
        if wide.shape[1] >= 4:
            rho = wide["rho"]
            pv = wide["p_perm"]
            same = (np.sign(rho).nunique(axis=1) == 1) & rho.notna().all(axis=1)
            both = same & (pv < .05).all(axis=1)
            r = r.merge(both.rename("replicates_in_all").reset_index(), on=["predictor", "lag_days"])
        r = r.sort_values("p_perm").reset_index(drop=True)
        tag = (("_weekday" if a.weekday else "") + ("_carryover" if a.carryover else "")
               + ("_future" if min(lags) < 0 else "") + ("_asym" if a.asymmetry else ""))
        r.to_csv(out / f"associations_{label}{tag}.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_colwidth", 40):
            print(r.head(15).round(3).to_string(index=False))
        if "replicates_in_all" in r:
            rep = r[r["replicates_in_all"]]
            n_rep = rep.drop_duplicates(["predictor", "lag_days"]).shape[0]
            print(f"\n{n_rep} predictor/lag pairs have p<.05 and the same sign in every person analysed")
            for row in summary:
                if row["outcome"] == label:
                    row["pairs_replicating"] = n_rep

    if summary:
        sm = pd.DataFrame(summary)
        tag = (("_weekday" if a.weekday else "") + ("_carryover" if a.carryover else "")
               + ("_future" if min(lags) < 0 else "") + ("_asym" if a.asymmetry else ""))
        sm.to_csv(out / f"summary_outcomes{tag}.csv", index=False)
        print("\n=== summary across outcomes (every outcome is reported, hits or not) ===")
        print(sm.to_string(index=False))
        print("A person with ~120 tests is expected to show about 6 hits at p<.05 by chance.")


if __name__ == "__main__":
    main()
