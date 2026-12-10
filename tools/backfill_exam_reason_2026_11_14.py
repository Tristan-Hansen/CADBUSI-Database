"""Build cadbusi_2026_11_14.db = cadbusi_2026_7_16.db + four StudyCases columns. The source DB is only read.

New StudyCases columns:
  exam_purpose           screening / diagnostic / procedure / unspecified, from test_description (all rows)
  order_reason_for_exam  order's free-text reason for exam (order-time)      } from the Mayo pull
  order_diagnosis        order's diagnosis code, e.g. N64.4 (order-time)     } src/data_ingest/exam_reason.py,
  report_indication      report's Indication section (labels only)           } exams 2018-01-01..2024-12-31 only

The pull is keyed by the FF1-encrypted accession number (same function and key as the database build). Rows created
by the bilateral split (accession '<acc>_L' / '<acc>_R', was_bilateral = 1) take the values of their original
accession (original_accession_number). Exams outside the IRB window get no pulled values.

With --irb-only, StudyCases rows dated outside 2018-01-01..2024-12-31 are removed together with their Images, Videos,
Lesions, Pathology, BadImages, CaliperPairs and RegionLabels rows.

  python tools/backfill_exam_reason_2026_11_14.py --src data/cadbusi_2026_7_16.db \
      --pull <dir>/exam_reason_enc.csv --out data/cadbusi_2026_11_14.db [--irb-only]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_ingest.clean_radiology import determine_exam_purpose  # noqa: E402
from src.irb import IRB_END_DATE, IRB_START_DATE  # noqa: E402

NEW = ("exam_purpose", "order_reason_for_exam", "order_diagnosis", "report_indication")
PULLED = NEW[1:]
LO, HI = str(IRB_START_DATE)[:10], str(IRB_END_DATE)[:10]
IN_WINDOW = f"substr(date, 1, 10) BETWEEN '{LO}' AND '{HI}'"
SRC_KEY = "CASE WHEN was_bilateral = 1 AND COALESCE(original_accession_number, '') != '' " \
          "THEN original_accession_number ELSE accession_number END"


def tables(c, schema="main"):
    return [r[0] for r in c.execute(f"SELECT name FROM {schema}.sqlite_master WHERE type='table' "
                                    "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '\\_%' ESCAPE '\\' ORDER BY name")]


def cols(c, table, schema="main"):
    return [r[1] for r in c.execute(f"PRAGMA {schema}.table_info({table})")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--pull", required=True, help="exam_reason_enc.csv from the Vertex pull")
    ap.add_argument("--out", required=True)
    ap.add_argument("--irb-only", action="store_true", help="drop exams outside the IRB window (and their children)")
    ap.add_argument("--report", default=None, help="write the counts here as JSON")
    a = ap.parse_args()
    assert os.path.abspath(a.src) != os.path.abspath(a.out), "refusing to write over the source database"
    assert not os.path.exists(a.out), f"{a.out} exists; remove it first"
    rep = {"source": os.path.basename(a.src), "irb_only": a.irb_only}

    t0 = time.time()
    shutil.copyfile(a.src, a.out)
    print(f"copied {a.src} -> {a.out} ({time.time() - t0:.0f}s)")
    c = sqlite3.connect(a.out, uri=False)
    c.execute("PRAGMA foreign_keys = OFF")  # deletes below are explicit, per table
    c.close()
    c = sqlite3.connect(f"file:{Path(a.out).resolve().as_posix()}", uri=True)  # uri=True so the source opens read-only
    c.execute("PRAGMA foreign_keys = OFF")
    c.execute(f"ATTACH DATABASE 'file:{Path(a.src).resolve().as_posix()}?mode=ro' AS src")

    # 1. optional IRB filter
    if a.irb_only:
        c.execute(f"CREATE TEMP TABLE drop_acc AS SELECT accession_number FROM StudyCases WHERE NOT ({IN_WINDOW}) "
                  "OR date IS NULL")
        n_drop = c.execute("SELECT COUNT(*) FROM drop_acc").fetchone()[0]
        c.execute("CREATE TEMP TABLE drop_img AS SELECT image_name, dicom_hash FROM Images "
                  "WHERE accession_number IN (SELECT accession_number FROM drop_acc) "
                  "UNION SELECT NULL, dicom_hash FROM Videos WHERE accession_number IN (SELECT accession_number FROM drop_acc)")
        removed = {
            # image-level tables, through the dropped exams' images (all BadImages and nearly all CaliperPairs
            # rows have their image in Images; RegionLabels rows with no image anywhere carry no exam and are kept)
            "BadImages": c.execute("DELETE FROM BadImages WHERE dicom_hash IN (SELECT dicom_hash FROM drop_img)").rowcount,
            "RegionLabels": c.execute("DELETE FROM RegionLabels WHERE dicom_hash IN "
                                      "(SELECT dicom_hash FROM drop_img)").rowcount,
            "CaliperPairs": c.execute("DELETE FROM CaliperPairs WHERE caliper_image_name IN "
                                      "(SELECT image_name FROM drop_img)").rowcount,
        }
        for t in ("Images", "Videos", "Lesions"):
            removed[t] = c.execute(f"DELETE FROM {t} WHERE accession_number IN (SELECT accession_number "
                                   "FROM drop_acc)").rowcount
        # pathology rows by their own date (a pathology accession is not an exam accession)
        removed["Pathology"] = c.execute(f"DELETE FROM Pathology WHERE NOT ({IN_WINDOW}) OR date IS NULL").rowcount
        removed["StudyCases"] = c.execute("DELETE FROM StudyCases WHERE accession_number IN "
                                          "(SELECT accession_number FROM drop_acc)").rowcount
        rep["irb_filter_removed"] = removed
        print(f"IRB filter: {n_drop:,} exams outside {LO}..{HI} removed; rows removed per table: {removed}")

    # 2. new columns
    have = set(cols(c, "StudyCases"))
    for col in NEW:
        assert col not in have, f"StudyCases already has {col}"
        c.execute(f"ALTER TABLE StudyCases ADD COLUMN {col} TEXT")

    # 3. exam purpose for every row
    purpose = [(determine_exam_purpose(t), acc) for acc, t in
               c.execute("SELECT accession_number, test_description FROM StudyCases").fetchall()]
    c.executemany("UPDATE StudyCases SET exam_purpose = ? WHERE accession_number = ?", purpose)

    # 4. pulled columns, joined on the encrypted accession (original accession for split bilateral rows)
    c.execute("CREATE TABLE _exam_reason (acc TEXT PRIMARY KEY, test_description TEXT, "
              + ", ".join(f"{p} TEXT" for p in PULLED) + ")")
    with open(a.pull, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        assert head == ["accession_number", "test_description", *PULLED], head
        blank = lambda v: v if v and v.strip() else None  # noqa: E731
        c.executemany("INSERT OR IGNORE INTO _exam_reason VALUES (?, ?, ?, ?, ?)",
                      ((row[0], row[1], *map(blank, row[2:])) for row in r))
    rep["pulled_accessions"] = c.execute("SELECT COUNT(*) FROM _exam_reason").fetchone()[0]
    c.execute(f"""UPDATE StudyCases SET
                    order_reason_for_exam = x.order_reason_for_exam,
                    order_diagnosis = x.order_diagnosis,
                    report_indication = x.report_indication
                  FROM _exam_reason x WHERE x.acc = ({SRC_KEY}) AND {IN_WINDOW}""")

    # 5. checks
    q = lambda s: c.execute(s).fetchone()  # noqa: E731
    in_win = q(f"SELECT COUNT(*) FROM StudyCases WHERE {IN_WINDOW}")[0]
    matched, same_test = q(f"""SELECT COUNT(*), SUM(s.td = x.test_description)
                               FROM (SELECT test_description AS td, {SRC_KEY} AS k FROM StudyCases
                                     WHERE {IN_WINDOW}) s
                               JOIN _exam_reason x ON x.acc = s.k""")
    rep.update(exams_in_window=in_win, matched_in_window=matched, test_description_agrees=same_test or 0,
               out_of_window_with_pulled_values=q(f"SELECT COUNT(*) FROM StudyCases WHERE NOT ({IN_WINDOW}) AND "
                                                  "COALESCE(order_reason_for_exam, order_diagnosis, report_indication)"
                                                  " IS NOT NULL")[0])
    rep["filled_in_window"] = {p: q(f"SELECT COUNT(*) FROM StudyCases WHERE {IN_WINDOW} AND {p} IS NOT NULL")[0]
                               for p in PULLED}
    rep["exam_purpose"] = dict(c.execute("SELECT exam_purpose, COUNT(*) FROM StudyCases GROUP BY 1").fetchall())
    us = "modality = 'US'"
    rep["us_in_window"] = {"exams": q(f"SELECT COUNT(*) FROM StudyCases WHERE {us} AND {IN_WINDOW}")[0],
                           **{p: q(f"SELECT COUNT(*) FROM StudyCases WHERE {us} AND {IN_WINDOW} AND {p} IS NOT NULL")[0]
                              for p in PULLED}}

    # nothing else changed: every other table identical, StudyCases identical on the old columns
    old = cols(c, "StudyCases", "src")
    sel = ", ".join(old)
    keep = "" if not a.irb_only else " WHERE accession_number NOT IN (SELECT accession_number FROM drop_acc)"
    diff_sc = q(f"SELECT COUNT(*) FROM (SELECT {sel} FROM src.StudyCases{keep} EXCEPT SELECT {sel} FROM main.StudyCases)")[0] \
        + q(f"SELECT COUNT(*) FROM (SELECT {sel} FROM main.StudyCases EXCEPT SELECT {sel} FROM src.StudyCases{keep})")[0]
    other_new, other_gone = {}, {}
    for t in tables(c, "src"):
        if t == "StudyCases":
            continue
        s = ", ".join(cols(c, t, "src"))
        other_new[t] = q(f"SELECT COUNT(*) FROM (SELECT {s} FROM main.{t} EXCEPT SELECT {s} FROM src.{t})")[0]
        other_gone[t] = q(f"SELECT COUNT(*) FROM (SELECT {s} FROM src.{t} EXCEPT SELECT {s} FROM main.{t})")[0]
    rep["verify"] = {"studycases_old_columns_rows_differing": diff_sc,
                     "other_tables_rows_new_or_changed": other_new, "other_tables_rows_missing": other_gone,
                     "row_counts": {t: q(f"SELECT COUNT(*) FROM main.{t}")[0] for t in tables(c)}}
    assert diff_sc == 0 and not any(other_new.values()), rep["verify"]
    if not a.irb_only:
        assert not any(other_gone.values()), rep["verify"]

    c.execute("DROP TABLE _exam_reason")
    c.commit()
    c.execute("DETACH DATABASE src")
    c.execute("VACUUM")
    c.close()
    print(json.dumps(rep, indent=2))
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
