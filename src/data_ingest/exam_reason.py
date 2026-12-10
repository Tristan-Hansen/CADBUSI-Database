"""Backfill pull: why each breast exam was ordered, keyed by the encrypted accession number.

For every breast exam in the IRB window (src/irb.py): the order's free-text reason for exam and diagnosis code
(order-time, usable as inputs) and the radiology report's Indication section (report-derived: labels only), with the
same joins as the main radiology query (query.EXAM_REASON_CTES). The accession number is FF1-encrypted here with the
database build's own function (encrypt_keys.encrypt_single_id) and key, before anything is written, so raw accession
numbers never leave this process. The test description is kept so the backfill can check the join against the
database. Prints counts only.

Runs inside the Mayo perimeter (Vertex job: src/cloud/launch_exam_reason.py).
  python -m src.data_ingest.exam_reason --key encryption_key.pkl --out exam_reason_enc.csv [--limit 2000]
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import time

from src.data_ingest.query import EXAM_REASON_CTES
from src.encrypt_keys import encrypt_single_id
from src.irb import bq_date_filter

COLUMNS = ("accession_number", "test_description", "order_reason_for_exam", "order_diagnosis", "report_indication")


def build_sql(limit: int | None = None) -> str:
    return f"""
    WITH {EXAM_REASON_CTES}
    SELECT
      f.ACCESSION_NBR AS ACCESSION_NUMBER,
      t.RADIOLOGY_TEST_DESCRIPTION AS TEST_DESCRIPTION,
      order_reason_cte.REASON_FOR_EXAM_TXT AS ORDER_REASON_FOR_EXAM,
      order_reason_cte.DIAGNOSIS_DESC AS ORDER_DIAGNOSIS,
      indication_cte.INDICATION_TXT AS REPORT_INDICATION
    FROM `ml-mps-adl-intudp-phi-p-d5cb.phi_udpwh_etl_us_p.FACT_RADIOLOGY` f
    INNER JOIN `ml-mps-adl-intudp-phi-p-d5cb.phi_udpwh_etl_us_p.DIM_RADIOLOGY_TEST_NAME` t
      ON (f.RADIOLOGY_TEST_NAME_DK = t.RADIOLOGY_TEST_NAME_DK)
    LEFT JOIN `ml-mps-adl-intudp-phi-p-d5cb.phi_rad_udpwh_us_p.DIM_RADIOLOGY_EXAM` rad_exam
      ON (f.ACCESSION_NBR = rad_exam.ACCESSION_NBR_ID)
    LEFT JOIN order_reason_cte
      ON (CAST(rad_exam.ORDER_ID AS STRING) = order_reason_cte.ORDER_ID)
    LEFT JOIN indication_cte
      ON (rad_exam.RADIOLOGY_EXAM_DK = indication_cte.RADIOLOGY_EXAM_DK)
    WHERE t.RADIOLOGY_TEST_DESCRIPTION LIKE '%BREAST%'
      -- IRB window (src/irb.py)
      AND {bq_date_filter('f.RADIOLOGY_DTM')}
    -- one row per accession, preferring a row where the fields are filled
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY f.ACCESSION_NBR
      ORDER BY order_reason_cte.REASON_FOR_EXAM_TXT IS NULL, indication_cte.INDICATION_TXT IS NULL) = 1
    {f"LIMIT {int(limit)}" if limit else ""}
    """


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="encryption_key.pkl (gs://.../Keys/); never generated here")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="canary: first N rows only")
    a = ap.parse_args()
    if os.environ.get("CADBUSI_WRITE_PREFIX"):
        from src.cloud.write_guard import install
        install()
    with open(a.key, "rb") as f:
        key = pickle.load(f)

    from google.cloud import bigquery
    t0 = time.time()
    rows = bigquery.Client().query(build_sql(a.limit)).result()
    n = filled = 0
    counts = {c: 0 for c in COLUMNS[2:]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            vals = [r["ORDER_REASON_FOR_EXAM"], r["ORDER_DIAGNOSIS"], r["REPORT_INDICATION"]]
            for c, v in zip(COLUMNS[2:], vals):
                counts[c] += bool(v and str(v).strip())
            w.writerow([encrypt_single_id(key, str(r["ACCESSION_NUMBER"]).strip()), r["TEST_DESCRIPTION"], *vals])
            n += 1
    print(f"exam_reason: {n:,} accessions in {time.time() - t0:.0f}s; filled: "
          + ", ".join(f"{c} {k:,} ({k / max(n, 1):.1%})" for c, k in counts.items()))


if __name__ == "__main__":
    main()
