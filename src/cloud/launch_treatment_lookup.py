"""Run src/cloud/treatment_lookup.py as a Vertex job for the patients of a database. DRY-RUN BY DEFAULT.

Patients: those with an ultrasound inside the IRB window. Writes to gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/.
  python -m src.cloud.launch_treatment_lookup --db cadbusi.db [--limit 200] [--submit]
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path

from config import CONFIG
from src.cloud import jobs
from src.cloud.launch_query import BUCKET, RUNS, WHEELHOUSE, bucket, code_tarball
from src.irb import IRB_END_DATE, IRB_START_DATE

MACHINE, USD_PER_TB = "n2-standard-8", 6.25
BOOT = r"""set -eo pipefail
case "${RUN_PREFIX}" in Databases/runs/?*) ;; *) echo "refusing RUN_PREFIX=${RUN_PREFIX}"; exit 2;; esac
mkdir -p /workdir && cd /workdir
gsutil -q cp "gs://${BUCKET}/${RUN_PREFIX}/_job/code.tar.gz" "gs://${BUCKET}/${RUN_PREFIX}/_job/patients.csv" . && mkdir -p repo && tar xzf code.tar.gz -C repo
gsutil -q cp "gs://${BUCKET}/${WHEELHOUSE}" wh.tar.gz && tar xzf wh.tar.gz
pip install -q --no-index --find-links wheelhouse -r query_requirements.in 2>&1 | tail -20
gsutil -q cp "gs://${BUCKET}/Keys/encryption_key.pkl" /workdir/key.pkl
[ -s /workdir/key.pkl ] || { echo "encryption key missing, refusing to run"; exit 3; }
export CADBUSI_WRITE_PREFIX="${RUN_PREFIX}/"
cd repo; status=0
python3 -m src.cloud.treatment_lookup --patients /workdir/patients.csv --key /workdir/key.pkl --out /workdir/records --limit "${LIMIT}" --max-total-gb "${MAX_TOTAL_GB}" > /workdir/out.txt 2>&1 || status=$?
echo "== exit status ${status}" >> /workdir/out.txt
cat /workdir/out.txt
if [ "${status}" = 0 ]; then gsutil -q cp /workdir/records/*.csv "gs://${BUCKET}/${RUN_PREFIX}/"; fi
gsutil -q cp /workdir/out.txt "gs://${BUCKET}/${RUN_PREFIX}/treatment_lookup.txt"
exit ${status}
"""


def patients(db):
    c = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    return [r[0] for r in c.execute("SELECT DISTINCT patient_id FROM StudyCases WHERE modality = 'US' AND date(date) BETWEEN ? AND ? ORDER BY 1",
                                    (IRB_START_DATE, IRB_END_DATE))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--run-id", default=time.strftime("treatment_lookup_%Y%m%d_%H%M"))
    ap.add_argument("--timeout-hours", type=float, default=1)
    ap.add_argument("--max-total-gb", type=float, default=160)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    ids, prefix = patients(a.db), f"{RUNS}/{a.run_id}"
    env = {"BUCKET": BUCKET, "RUN_PREFIX": prefix, "WHEELHOUSE": WHEELHOUSE, "LIMIT": a.limit, "MAX_TOTAL_GB": a.max_total_gb}
    sp = jobs.spec(env, BOOT, MACHINE, a.timeout_hours, disk_gb=100,
                   service_account=CONFIG["env"]["service_account_identity"], image=jobs.PY310_CPU_IMAGE)
    print(f"{min(a.limit or len(ids), len(ids)):,} of {len(ids):,} patients; records {IRB_START_DATE} to {IRB_END_DATE}")
    print(f"run folder: gs://{BUCKET}/{prefix}/  (records with encrypted IDs)")
    print(f"BigQuery: at most {a.max_total_gb:,.0f} GB read = ${a.max_total_gb / 1000 * USD_PER_TB:.2f} (not in the spend ledger)")
    if a.submit:
        bucket().blob(f"{prefix}/_job/code.tar.gz").upload_from_string(code_tarball(), timeout=600)
        bucket().blob(f"{prefix}/_job/patients.csv").upload_from_string("\n".join(["pid", *ids]))
    jobs.submit(f"cadbusi-{a.run_id}".replace("_", "-"), sp, MACHINE, a.timeout_hours, go=a.submit,
                labels={"stage": "treatment-lookup"}, note=f"treatment and surgery records -> {prefix}")


if __name__ == "__main__":
    main()
