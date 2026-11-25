# runs and evaluates the anomaly detectors
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from comp401 import baselines, data, detectors, evaluate, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", required=True)
    ap.add_argument("--phq9", required=True)
    ap.add_argument("--baseline-days", type=int, default=28)
    ap.add_argument("--window-days", type=int, default=14)
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--no-lstm", action="store_true")
    ap.add_argument("--out", default="results/anomaly_results.csv")
    args = ap.parse_args()

    daily, phq9 = data.load_daily(args.daily), data.load_phq9(args.phq9)
    feats = data.feature_columns(daily)

    z = baselines.trailing_zscores(daily, feats, baseline_days=args.baseline_days)
    windows = labels.worsening_labels(phq9, threshold=args.threshold, window_days=args.window_days)

    daily_scores = {
        "missingness only": detectors.missingness_only(daily, feats),
        "time in study": detectors.time_in_study(daily),
        "rolling z": detectors.rolling_z(z, feats),
        "isolation forest": detectors.isolation_forest(z, feats),
    }
    if not args.no_lstm:
        try:
            daily_scores["LSTM-AE"] = detectors.lstm_autoencoder(z, feats)
        except ImportError as e:
            print(f"skipping LSTM-AE: {e}")

    rows, cont = [], []
    for name, s in daily_scores.items():
        ws = evaluate.window_scores(daily, s, windows)
        rows.append({"detector": name, **evaluate.evaluate(windows, ws)})
        cont.append({"detector": name, **evaluate.evaluate_continuous(windows, ws)})
    res, res_c = pd.DataFrame(rows), pd.DataFrame(cont)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    res_c.to_csv(out.with_name(out.stem + "_continuous.csv"), index=False)
    pd.set_option("display.width", 200)
    print("Main: within-person Spearman, window anomaly score vs PHQ-9 change")
    print(res_c.round(3).to_string(index=False))
    print(f"\nSecondary: AUROC / AP for a rise of >= {args.threshold} points")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
