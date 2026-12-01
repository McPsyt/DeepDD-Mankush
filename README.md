# COMP 401 Project

Local experiments are undergoing a privacy audit to strip restricted clinical outputs and metadata; sanitized code will be pushed in by December 14, 2026.

## Setup

Use Python 3.12.

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Data is not included. Put it in `data/` before running.

## Layout
`src/comp401/` =  loaders, features, labels, detectors, prediction, and evaluation

`scripts/prepare/` = data export and feature building

`scripts/analysis/` = anomaly detection, prediction, and EMA associations

## Input format

- `daily.csv`: `participant_id, date`, then one column per feature. Missing values are blank.
- `phq9.csv`: `participant_id, date, phq9`.

## Prepare data

    python scripts/prepare/build_from_raw.py RAW_DIR --existing ALIGNED_CSV --out data/aligned.csv
    python scripts/prepare/prepare_dataframe.py data/aligned.csv --out data/v2/
    python scripts/prepare/build_scales_from_redcap.py EXPORT.xlsx --daily data/v2/daily.csv --out data/v3
    python scripts/prepare/list_ema_items.py data/ema_export.csv --out results/ema_items.csv

For phone data, set `MINDCHECK_DB` to the database path or pass `--db`:

    python scripts/prepare/export_mindcheck.py --inventory --out EXPORT
    python scripts/prepare/export_mindcheck.py --table gps --table telephony --table device_state --table activity_event --out EXPORT
    python scripts/prepare/build_phone_features.py --gps EXPORT/gps --screen EXPORT/device_state \
        --calls EXPORT/telephony --daily data/v2/daily.csv --out data/v4/

## Analysis

    python scripts/analysis/run_anomaly.py --daily data/v2/daily.csv --phq9 data/v2/phq9.csv --window-days 7
    python scripts/analysis/score_unlabelled.py --daily data/v2/daily.csv --out results/unlabelled
    python scripts/analysis/predict_mood.py --ema data/ema_export.csv --survey "SURVEY" --mood-item "QUESTION" \
        --daily data/v2/daily.csv --out results/mood
    python scripts/analysis/predict_phq9.py --daily data/v2/daily.csv --scores data/v3/phq9_full.csv \
        --score-col phq9 --out results/predict_phq9
    bash scripts/analysis/run_ema_checks.sh data/ema_export.csv data/v2/daily.csv
