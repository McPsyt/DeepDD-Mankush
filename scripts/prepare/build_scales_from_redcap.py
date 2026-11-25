# builds phq9 and gad7 tables from the redcap export
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SHEET = "Scales and Preference Questionn"


def read_scale(raw: pd.DataFrame, scale: str, id_map: dict) -> pd.DataFrame:
    d = raw[["pid_raw", f"{scale}_timestamp", f"{scale}_fs"]].copy()
    d[scale] = pd.to_numeric(d[f"{scale}_fs"], errors="coerce")
    d["ts"] = pd.to_datetime(d[f"{scale}_timestamp"], errors="coerce")
    d = d.dropna(subset=[scale, "ts"])
    d["participant_id"] = d["pid_raw"].str[-3:].map(id_map)
    d = d.dropna(subset=["participant_id"])
    d["date"] = d["ts"].dt.normalize()
    d = d.drop_duplicates(["participant_id", "date"], keep="last")
    return d[["participant_id", "date", scale]].sort_values(["participant_id", "date"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--daily", default="data/v2/daily.csv")
    ap.add_argument("--existing-phq9", default="data/v2/phq9.csv")
    ap.add_argument("--out", default="data/v3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_excel(a.export, sheet_name=SHEET, header=1).copy()
    raw["pid_raw"] = raw["participant_id"].ffill().astype(str)
    raw = raw[raw["pid_raw"].str.match(r"^DD_\d\d_\d{4}_\d{3}$")]
    ids = pd.read_csv(a.daily, usecols=["participant_id"])["participant_id"].unique()
    id_map = {i[-3:]: i for i in ids}

    phq_full = read_scale(raw, "phq9", id_map)
    gad = read_scale(raw, "gad7", id_map)
    old = pd.read_csv(a.existing_phq9, parse_dates=["date"])

    chk = old.merge(phq_full, on=["participant_id", "date"], how="left", suffixes=("_existing", "_export"))
    chk["match"] = chk["phq9_existing"] == chk["phq9_export"]
    chk.to_csv(out / "scale_check.csv", index=False)

    new = phq_full[~phq_full["participant_id"].isin(old["participant_id"])]
    phq = pd.concat([old, new], ignore_index=True).sort_values(["participant_id", "date"])
    phq["phq9"] = phq["phq9"].astype(float)
    phq.to_csv(out / "phq9.csv", index=False)
    phq_full.astype({"phq9": float}).to_csv(out / "phq9_full.csv", index=False)
    gad.astype({"gad7": float}).to_csv(out / "gad7.csv", index=False)
    print(f"check: {chk['match'].sum()}/{len(chk)} existing PHQ-9 rows match the export")
    for name, t in [("phq9", phq), ("phq9_full", phq_full), ("gad7", gad)]:
        print(f"{name}: {len(t)} scores, {t['participant_id'].nunique()} participants")


if __name__ == "__main__":
    main()
