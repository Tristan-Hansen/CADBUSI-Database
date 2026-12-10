"""Run BUS_framework's recommendation-field check as a Vertex job inside the Mayo perimeter. DRY-RUN BY DEFAULT.

The check (BUS_framework/experiments/recommendation/recommendation_check.py) lists candidate recommendation /
follow-up / BI-RADS columns via INFORMATION_SCHEMA; with --sample 1 it also prints each column's fill rate and the
values occurring in 20+ breast US exams in the IRB window (pick-list entries only; no identifiers, no report text).
It runs as the Workbench service account and writes one text file:
  gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/recommendation_check.txt

  python -m src.cloud.launch_recommendation_check                     # dry run
  python -m src.cloud.launch_recommendation_check --sample 1 --submit
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from config import CONFIG
from src.cloud import jobs

BUCKET = CONFIG["BUCKET"]
RUNS = "Databases/runs"
MACHINE = "n2-standard-8"
CHECK = Path(__file__).resolve().parents[3] / "BUS_framework/experiments/recommendation/recommendation_check.py"

BOOT = r"""set -eo pipefail
case "${RUN_PREFIX}" in Databases/runs/?*) ;; *) echo "refusing RUN_PREFIX=${RUN_PREFIX}"; exit 2;; esac
mkdir -p /workdir && cd /workdir
gsutil -q cp "gs://${BUCKET}/${RUN_PREFIX}/_job/recommendation_check.py" .
status=0
python3 recommendation_check.py --sample "${SAMPLE}" > recommendation_check.txt 2>&1 || status=$?
echo "== exit status ${status}" >> recommendation_check.txt
cat recommendation_check.txt
gsutil -q cp recommendation_check.txt "gs://${BUCKET}/${RUN_PREFIX}/recommendation_check.txt"
exit ${status}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, choices=[0, 1])
    ap.add_argument("--run-id", default=time.strftime("rec_check_%Y%m%d_%H%M"))
    ap.add_argument("--timeout-hours", type=float, default=1.0)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    prefix = f"{RUNS}/{a.run_id}"
    env = {"BUCKET": BUCKET, "RUN_PREFIX": prefix, "SAMPLE": a.sample}
    sp = jobs.spec(env, BOOT, MACHINE, a.timeout_hours, disk_gb=100,
                   service_account=CONFIG["env"]["service_account_identity"], image=jobs.PY310_CPU_IMAGE)
    print(f"run folder: gs://{BUCKET}/{prefix}/  (recommendation_check.txt only); --sample {a.sample}")
    if a.submit:
        from google.cloud import storage
        storage.Client().bucket(BUCKET).blob(f"{prefix}/_job/recommendation_check.py").upload_from_filename(str(CHECK))
    jobs.submit(f"cadbusi-{a.run_id}".replace("_", "-"), sp, MACHINE, a.timeout_hours, go=a.submit,
                labels={"stage": "rec-check"}, note=f"recommendation-field check, --sample {a.sample} -> {prefix}")


if __name__ == "__main__":
    main()
