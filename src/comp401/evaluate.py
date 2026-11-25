# auroc, ap and within-person correlation, bootstrapped by participant
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import DATE, ID


def window_scores(daily: pd.DataFrame, daily_score: pd.Series, windows: pd.DataFrame, agg: str = "mean") -> pd.Series:
    s = daily[[ID, DATE]].assign(score=daily_score.values)
    out = []
    by_pid = dict(tuple(s.groupby(ID)))
    for _, w in windows.iterrows():
        g = by_pid.get(w[ID])
        if g is None:
            out.append(np.nan)
            continue
        v = g.loc[(g[DATE] >= w["window_start"]) & (g[DATE] < w["assessment_date"]), "score"].dropna()
        out.append(getattr(v, agg)() if len(v) else np.nan)
    return pd.Series(out, index=windows.index)


def _metrics(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y, s), average_precision_score(y, s)


def evaluate(windows: pd.DataFrame, scores: pd.Series, n_boot: int = 1000, seed: int = 0) -> dict:
    df = windows.assign(score=scores.values).dropna(subset=["score"])
    y, s = df["label"].to_numpy(), df["score"].to_numpy()
    auroc, ap = _metrics(y, s)

    rng = np.random.default_rng(seed)
    pids = df[ID].unique()
    by_pid = {p: np.where(df[ID].to_numpy() == p)[0] for p in pids}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([by_pid[p] for p in rng.choice(pids, size=len(pids), replace=True)])
        boots.append(_metrics(y[idx], s[idx]))
    boots = np.array(boots, dtype=float)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return {
        "n_windows": len(df),
        "n_events": int(y.sum()),
        "n_participants": len(pids),
        "prevalence": float(y.mean()),
        "auroc": auroc, "auroc_lo": lo[0], "auroc_hi": hi[0],
        "ap": ap, "ap_lo": lo[1], "ap_hi": hi[1],
    }


def _within_spearman(pid, s, y):
    d = pd.DataFrame({"pid": pid, "s": s, "y": y})
    d = d[d.groupby("pid")["s"].transform("size") >= 3]
    if len(d) < 5:
        return np.nan
    sc = d["s"] - d.groupby("pid")["s"].transform("mean")
    yc = d["y"] - d.groupby("pid")["y"].transform("mean")
    return spearmanr(sc, yc).statistic


def evaluate_continuous(windows: pd.DataFrame, scores: pd.Series, n_boot: int = 1000, seed: int = 0) -> dict:
    df = windows.assign(score=scores.values).dropna(subset=["score"])
    pid, s, y = df[ID].to_numpy(), df["score"].to_numpy(), df["change"].to_numpy()
    rho = _within_spearman(pid, s, y)
    rng = np.random.default_rng(seed)
    pids = np.unique(pid)
    by_pid = {p: np.where(pid == p)[0] for p in pids}
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([by_pid[p] for p in chosen])
        new_pid = np.concatenate([[f"{p}#{k}"] * len(by_pid[p]) for k, p in enumerate(chosen)])
        boots.append(_within_spearman(new_pid, s[idx], y[idx]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"n_windows": len(df), "n_participants": len(pids), "within_rho": rho, "rho_lo": lo, "rho_hi": hi}
