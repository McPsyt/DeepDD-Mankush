# anomaly scores without phq9 labels
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from comp401 import baselines, data, detectors
from comp401.data import DATE, ID


def stretches(df: pd.DataFrame, col: str, thr: float, min_len: int = 3) -> pd.DataFrame:
    out = []
    for pid, g in df.groupby(ID):
        flag = (g[col] > thr).to_numpy()
        dates = g[DATE].to_numpy()
        start = None
        for i, f in enumerate(list(flag) + [False]):
            if f and start is None:
                start = i
            elif not f and start is not None:
                if i - start >= min_len:
                    out.append({ID: pid, "start": dates[start], "end": dates[i - 1], "days": i - start,
                                "mean_score": float(g[col].iloc[start:i].mean())})
                start = None
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", required=True)
    ap.add_argument("--baseline-days", type=int, default=28)
    ap.add_argument("--no-lstm", action="store_true")
    ap.add_argument("--out", default="results/unlabelled")
    a = ap.parse_args()

    daily = data.load_daily(a.daily)
    feats = data.feature_columns(daily)
    z = baselines.trailing_zscores(daily, feats, baseline_days=a.baseline_days)
    scores = daily[[ID, DATE]].copy()
    scores["missing_share"] = detectors.missingness_only(daily, feats)
    scores["rolling_z"] = detectors.rolling_z(z, feats)
    scores["isolation_forest"] = detectors.isolation_forest(z, feats)
    if not a.no_lstm:
        try:
            scores["lstm_ae"] = detectors.lstm_autoencoder(z, feats)
        except ImportError as e:
            print(f"skipping LSTM-AE: {e}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "daily_scores.csv", index=False)

    thr = scores["isolation_forest"].quantile(0.95)
    st = stretches(scores, "isolation_forest", thr)
    st.to_csv(out / "flagged_stretches.csv", index=False)

    s = scores.dropna(subset=["isolation_forest"])
    per = s.groupby(ID).agg(
        days_scored=("isolation_forest", "size"),
        median_if=("isolation_forest", "median"),
        share_flagged=("isolation_forest", lambda x: (x > thr).mean()),
    )
    per["stretches"] = st.groupby(ID).size() if len(st) else 0
    per = per.fillna({"stretches": 0}).astype({"stretches": int})
    per.to_csv(out / "per_person.csv")

    pd.set_option("display.width", 200)
    print(f"{daily[ID].nunique()} participants, {len(s)} scored days, IF 95th percentile = {thr:.3f}")
    print(per.round(3).to_string())
    print("\nCorrelation between detectors (scored days):")
    print(s.drop(columns=[ID, DATE]).corr(method="spearman").round(2).to_string())


if __name__ == "__main__":
    main()
