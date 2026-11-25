# exports mindcheck tables, one file per participant per month
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

DB = os.environ.get("MINDCHECK_DB")
REFUSED = {"accelerometer", "device_motion"}


def connect(path):
    import duckdb
    return duckdb.connect(path, read_only=True)


def q(conn, sql, params=None) -> pd.DataFrame:
    return conn.execute(sql, params or []).df()


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def inventory(conn, out: Path, id_col: str, time_col: str):
    tables = q(conn, "show tables")["name"].tolist()
    cols, counts = [], []
    for t in tables:
        d = q(conn, f"describe {ident(t)}")
        for _, r in d.iterrows():
            cols.append({"table": t, "column": r["column_name"], "type": r["column_type"]})
        names = set(d["column_name"])
        if {id_col, time_col} <= names:
            c = q(conn, f"""select {ident(id_col)} as participant_id, count(*) as rows,
                                   min({ident(time_col)}) as first_ts, max({ident(time_col)}) as last_ts
                            from {ident(t)} group by 1 order by 1""")
            c.insert(0, "table", t)
            counts.append(c)
        else:
            n = q(conn, f"select count(*) as n from {ident(t)}")["n"].iloc[0]
            counts.append(pd.DataFrame([{"table": t, "participant_id": "(no id/time column)", "rows": n}]))
        print(f"{t}: {len(d)} columns")
    pd.DataFrame(cols).to_csv(out / "inventory_tables.csv", index=False)
    pd.concat(counts, ignore_index=True).to_csv(out / "inventory_counts.csv", index=False)
    print(f"wrote {out / 'inventory_tables.csv'} and {out / 'inventory_counts.csv'}")


def export_table(conn, table, out: Path, id_col, time_col, participants, max_rows, columns):
    T, I, C = ident(table), ident(id_col), ident(time_col)
    sel = ", ".join(ident(c) for c in columns) if columns else "*"
    pids = participants or q(conn, f"select distinct {I} as p from {T} order by 1")["p"].tolist()
    log = []
    for pid in pids:
        months = q(conn, f"""select distinct date_trunc('month', {C}) as m from {T}
                             where {I} = ? and {C} is not null order by 1""", [pid])["m"]
        for m in months:
            start = pd.Timestamp(m).tz_localize(None) if pd.Timestamp(m).tzinfo else pd.Timestamp(m)
            end = start + pd.offsets.MonthBegin(1)
            where = f"{I} = ? and {C} >= ? and {C} < ?"
            n = int(q(conn, f"select count(*) as n from {T} where {where}", [pid, start, end])["n"].iloc[0])
            if n == 0:
                continue
            if n <= max_rows:
                df = q(conn, f"select {sel} from {T} where {where} order by {C}", [pid, start, end])
            else:
                days = pd.date_range(start, end, freq="D")
                df = pd.concat([q(conn, f"select {sel} from {T} where {where} order by {C}", [pid, a, b])
                                for a, b in zip(days[:-1], days[1:])], ignore_index=True)
            f = out / table / f"{pid}_{start:%Y-%m}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(f, index=False)
            ok = len(df) == n
            log.append({"table": table, "participant_id": pid, "month": f"{start:%Y-%m}", "count": n,
                        "written": len(df), "ok": ok, "file": str(f)})
            print(f"{table} {pid} {start:%Y-%m}: {len(df)} rows{'' if ok else f' (count said {n}!)'}")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB, required=DB is None, help="or set MINDCHECK_DB")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--table", action="append", default=[])
    ap.add_argument("--participant", action="append", default=[])
    ap.add_argument("--columns", help="comma-separated columns to keep (default all)")
    ap.add_argument("--id-col", default="participant_id")
    ap.add_argument("--time-col", default="timestamp")
    ap.add_argument("--max-rows", type=int, default=200_000)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    conn = connect(a.db)
    if a.inventory:
        inventory(conn, out, a.id_col, a.time_col)
    bad = REFUSED & set(a.table)
    if bad:
        sys.exit(f"refusing {sorted(bad)}: not needed for this project and very large")
    log = []
    for t in a.table:
        cols = a.columns.split(",") if a.columns else None
        log += export_table(conn, t, out, a.id_col, a.time_col, a.participant, a.max_rows, cols)
    if log:
        lf = out / "export_log.csv"
        pd.DataFrame(log).to_csv(lf, mode="a", header=not lf.exists(), index=False)
        bad = [r for r in log if not r["ok"]]
        print(f"{len(log)} files, {sum(r['written'] for r in log)} rows; "
              f"{'all counts match' if not bad else f'{len(bad)} files do NOT match their count'}")


if __name__ == "__main__":
    main()
