# daily anomaly scores, higher means more unusual for that person
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

from .data import ID


def missingness_only(daily: pd.DataFrame, features: list[str]) -> pd.Series:
    return daily[features].isna().mean(axis=1)


def time_in_study(daily: pd.DataFrame) -> pd.Series:
    return daily.groupby(ID).cumcount().astype(float)


def rolling_z(z: pd.DataFrame, features: list[str]) -> pd.Series:
    return z[features].abs().mean(axis=1)


def _fill(z: pd.DataFrame, features: list[str]) -> np.ndarray:
    x = z[features].to_numpy(dtype=float)
    mask = np.isnan(x).astype(float)
    return np.hstack([np.nan_to_num(x, nan=0.0), mask])


def isolation_forest(z: pd.DataFrame, features: list[str], n_folds: int = 5, seed: int = 0) -> pd.Series:
    """Folds are split by participant."""
    x = _fill(z, features)
    has_baseline = z[features].notna().any(axis=1).to_numpy()
    groups = z[ID].to_numpy()
    scores = np.full(len(z), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(x, groups=groups):
        tr = tr[has_baseline[tr]]
        model = IsolationForest(n_estimators=200, random_state=seed).fit(x[tr])
        scores[te] = -model.score_samples(x[te])
    scores[~has_baseline] = np.nan
    return pd.Series(scores, index=z.index)


def lstm_autoencoder(
    z: pd.DataFrame,
    features: list[str],
    seq_len: int = 7,
    hidden: int = 16,
    epochs: int = 30,
    n_folds: int = 5,
    seed: int = 0,
) -> pd.Series:
    """Reconstruction error per day. Needs torch."""
    try:
        import torch
        from torch import nn
    except ImportError as e:
        raise ImportError("lstm_autoencoder needs torch: pip install torch") from e

    torch.manual_seed(seed)
    feats = z[features].to_numpy(dtype=float)
    ids = z[ID].to_numpy()

    seqs, masks, rows = [], [], []
    for pid in pd.unique(ids):
        idx = np.where(ids == pid)[0]
        for k in range(seq_len - 1, len(idx)):
            w = feats[idx[k - seq_len + 1 : k + 1]]
            m = ~np.isnan(w)
            if m[-1].any():
                seqs.append(np.nan_to_num(w))
                masks.append(m)
                rows.append(idx[k])
    X = torch.tensor(np.array(seqs), dtype=torch.float32)
    M = torch.tensor(np.array(masks), dtype=torch.float32)
    rows = np.array(rows)
    groups = ids[rows]

    class AE(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.enc = nn.LSTM(d, hidden, batch_first=True)
            self.dec = nn.LSTM(hidden, hidden, batch_first=True)
            self.out = nn.Linear(hidden, d)

        def forward(self, x):
            _, (h, _) = self.enc(x)
            rep = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
            y, _ = self.dec(rep)
            return self.out(y)

    scores = np.full(len(z), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, groups=groups):
        model = AE(X.shape[2])
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(epochs):
            perm = torch.randperm(len(tr))
            for b in range(0, len(tr), 256):
                bi = torch.as_tensor(tr)[perm[b : b + 256]]
                err = ((model(X[bi]) - X[bi]) ** 2) * M[bi]
                loss = err.sum() / M[bi].sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            err = ((model(X[te]) - X[te]) ** 2) * M[te]
            per_seq = (err.sum(dim=(1, 2)) / M[te].sum(dim=(1, 2)).clamp(min=1)).numpy()
        scores[rows[te]] = per_seq
    return pd.Series(scores, index=z.index)
