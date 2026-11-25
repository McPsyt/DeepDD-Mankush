# prediction models and validation splits
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ID, DATE = "participant_id", "date"


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))


def _gbm(seed=0):
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                         min_samples_leaf=20, l2_regularization=1.0,
                                         random_state=seed)


def model_specs(history: list[str], passive: list[str]) -> dict:
    specs = {
        "person_mean (baseline)": (None, None),
        "last_obs (baseline)": (None, None),
        "history_ridge": (history, _ridge),
    }
    if passive:
        specs["history+passive_ridge"] = (history + passive, _ridge)
        specs["history+passive_gbm"] = (history + passive, _gbm)
        specs["passive+mean_ridge"] = (["person_mean"] + passive, _ridge)
    return specs


def splits(units: pd.DataFrame, scheme: str, train_frac: float = 0.6, min_train_rows: int = 3):
    if scheme == "loso":
        for pid in units[ID].unique():
            te = units.index[units[ID] == pid]
            yield units.index.difference(te), te
    elif scheme == "person":
        for _, g in units.sort_values(DATE).groupby(ID):
            k = int(np.floor(len(g) * train_frac))
            if k >= 10 and len(g) - k >= 5:
                yield g.index[:k], g.index[k:]
    elif scheme == "time":
        tr, te = [], []
        for _, g in units.sort_values(DATE).groupby(ID):
            k = int(np.floor(len(g) * train_frac))
            if k < min_train_rows or len(g) - k < 1:
                continue
            tr += list(g.index[:k])
            te += list(g.index[k:])
        yield pd.Index(tr), pd.Index(te)
    else:
        raise ValueError(scheme)


def run(units: pd.DataFrame, history: list[str], passive: list[str], scheme: str,
        train_frac: float = 0.6, seed: int = 0, only: list[str] | None = None) -> pd.DataFrame:
    units = units.reset_index(drop=True)
    specs = model_specs(history, passive)
    if only:
        specs = {k: v for k, v in specs.items() if k in only}
    preds = pd.DataFrame(index=units.index, columns=list(specs), dtype=float)
    tested = pd.Index([])
    for tr, te in splits(units, scheme, train_frac):
        if len(tr) < 10 or len(te) == 0:
            continue
        tested = tested.union(te)
        for name, (feats, factory) in specs.items():
            if factory is None:
                col = "person_mean" if name.startswith("person_mean") else "last_obs"
                preds.loc[te, name] = units.loc[te, col].values
                continue
            use = [f for f in feats if units.loc[tr, f].nunique(dropna=True) >= 2]
            if not use:
                continue
            m = factory() if factory is _ridge else factory(seed)
            m.fit(units.loc[tr, use], units.loc[tr, "y"])
            preds.loc[te, name] = m.predict(units.loc[te, use])
    out = pd.concat([units[[ID, DATE, "y", "last_obs"]], preds], axis=1).loc[tested]
    pm = "person_mean (baseline)"
    if pm in out:
        out[pm] = out[pm].fillna(out["last_obs"])
    return out.dropna(subset=["y", "last_obs"])


def _within_change_rho(df, col):
    d = df.assign(pc=df[col] - df["last_obs"], ac=df["y"] - df["last_obs"])
    d = d.groupby(ID).filter(lambda g: len(g) >= 3)
    if d.empty:
        return np.nan
    pc = d["pc"] - d.groupby(ID)["pc"].transform("mean")
    ac = d["ac"] - d.groupby(ID)["ac"].transform("mean")
    if pc.std() == 0 or ac.std() == 0:
        return np.nan
    return spearmanr(pc, ac).statistic


def summarize(pred: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    models = [c for c in pred.columns if c not in (ID, DATE, "y", "last_obs")]
    rng = np.random.default_rng(seed)
    pids = pred[ID].unique()
    groups = {p: g for p, g in pred.groupby(ID)}
    base_err = (pred["y"] - pred["last_obs"]).abs()
    rows = []
    for m in models:
        err = (pred["y"] - pred[m]).abs()
        gain = base_err - err
        boot_gain, boot_rho = [], []
        for _ in range(n_boot):
            s = rng.choice(pids, len(pids), replace=True)
            b = pd.concat([groups[p].assign(**{ID: f"{p}#{i}"}) for i, p in enumerate(s)])
            boot_gain.append(((b["y"] - b["last_obs"]).abs() - (b["y"] - b[m]).abs()).mean())
            boot_rho.append(_within_change_rho(b, m))
        lo, hi = np.nanpercentile(boot_gain, [2.5, 97.5])
        rlo, rhi = np.nanpercentile(boot_rho, [2.5, 97.5]) if np.isfinite(boot_rho).any() else (np.nan, np.nan)
        rows.append({"model": m, "n": len(pred), "n_participants": len(pids),
                     "MAE": err.mean(), "RMSE": np.sqrt(((pred["y"] - pred[m]) ** 2).mean()),
                     "MAE_gain_vs_last_obs": gain.mean(), "gain_ci_low": lo, "gain_ci_high": hi,
                     "within_change_rho": _within_change_rho(pred, m), "rho_ci_low": rlo,
                     "rho_ci_high": rhi})
    return pd.DataFrame(rows)


def per_person(pred: pd.DataFrame) -> pd.DataFrame:
    models = [c for c in pred.columns if c not in (ID, DATE, "y", "last_obs")]
    return pred.groupby(ID).apply(
        lambda g: pd.Series({"n": len(g), **{m: (g["y"] - g[m]).abs().mean() for m in models}}),
        include_groups=False).reset_index()
