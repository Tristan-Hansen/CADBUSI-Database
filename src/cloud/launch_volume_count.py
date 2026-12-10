"""Run src/cloud/volume_count.py as a Vertex job inside the Mayo perimeter. DRY-RUN BY DEFAULT.

Aggregate counts only (breast-US exams / patients / new patients by month and per period); no identifiers leave
BigQuery. The date window comes from src/irb.py. Writes one file:
  gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/volume_count.txt

  python -m src.cloud.launch_volume_count            # dry run
  python -m src.cloud.launch_volume_count --submit
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from config import CONFIG
from src.cloud import jobs
from src.irb import bq_date_filter

BUCKET = CONFIG["BUCKET"]
RUNS = "Databases/runs"
MACHINE = "n2-standard-8"
HERE = Path(__file__).resolve().parent
LIB = HERE.parents[2] / "BUS_framework/experiments/production_v05/order_reason_check.py"   # stdlib BigQuery REST helpers

BOOT = r"""set -eo pipefail
case "${RUN_PREFIX}" in Databases/runs/?*) ;; *) echo "refusing RUN_PREFIX=${RUN_PREFIX}"; exit 2;; esac
mkdir -p /workdir && cd /workdir
gsutil -q cp "gs://${BUCKET}/${RUN_PREFIX}/_job/volume_count.py" "gs://${BUCKET}/${RUN_PREFIX}/_job/order_reason_check.py" .
status=0
python3 volume_count.py > volume_count.txt 2>&1 || status=$?
echo "== exit status ${status}" >> volume_count.txt
cat volume_count.txt
gsutil -q cp volume_count.txt "gs://${BUCKET}/${RUN_PREFIX}/volume_count.txt"
exit ${status}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=time.strftime("volume_count_%Y%m%d_%H%M"))
    ap.add_argument("--timeout-hours", type=float, default=0.75)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    prefix = f"{RUNS}/{a.run_id}"
    env = {"BUCKET": BUCKET, "RUN_PREFIX": prefix, "DATE_PRED": bq_date_filter("COL")}
    sp = jobs.spec(env, BOOT, MACHINE, a.timeout_hours, disk_gb=100,
                   service_account=CONFIG["env"]["service_account_identity"], image=jobs.PY310_CPU_IMAGE)
    print(f"run folder: gs://{BUCKET}/{prefix}/  (volume_count.txt only)\ndate predicate: {env['DATE_PRED']}")
    if a.submit:
        from google.cloud import storage
        b = storage.Client().bucket(BUCKET)
        b.blob(f"{prefix}/_job/volume_count.py").upload_from_filename(str(HERE / "volume_count.py"))
        b.blob(f"{prefix}/_job/order_reason_check.py").upload_from_filename(str(LIB))
    jobs.submit(f"cadbusi-{a.run_id}".replace("_", "-"), sp, MACHINE, a.timeout_hours, go=a.submit,
                labels={"stage": "volume-count"}, note=f"breast-US volume count by month -> {prefix}")


if __name__ == "__main__":
    main()
