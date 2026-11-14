"""Run BUS_framework's order-reason schema check as a Vertex job inside the Mayo perimeter. DRY-RUN BY DEFAULT.

The check (BUS_framework/experiments/production_v05/order_reason_check.py) lists candidate reason-for-exam /
indication / diagnosis columns from the radiology, warehouse and FHIR datasets via INFORMATION_SCHEMA; with --sample it
also reads up to 3 example values per candidate column of DIM_RADIOLOGY_EXAM (no identifiers, breast exams inside the
IRB window only, values cut to 80 characters). It runs as the Workbench service account (the default Vertex identity
gets 403 on the PHI datasets) and writes one text file:
  gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/order_check.txt

  python -m src.cloud.launch_order_check                 # dry run
  python -m src.cloud.launch_order_check --sample 3 --submit
  python -m src.cloud.launch_order_check --examples 50 --submit   # reason for exam vs indication, side by side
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
CHECK = Path(__file__).resolve().parents[3] / "BUS_framework/experiments/production_v05/order_reason_check.py"

BOOT = r"""set -eo pipefail
case "${RUN_PREFIX}" in Databases/runs/?*) ;; *) echo "refusing RUN_PREFIX=${RUN_PREFIX}"; exit 2;; esac
mkdir -p /workdir && cd /workdir
gsutil -q cp "gs://${BUCKET}/${RUN_PREFIX}/_job/order_reason_check.py" .
status=0
python3 order_reason_check.py --sample "${SAMPLE}" --examples "${EXAMPLES:-0}" > order_check.txt 2>&1 || status=$?
echo "== exit status ${status}" >> order_check.txt
cat order_check.txt
gsutil -q cp order_check.txt "gs://${BUCKET}/${RUN_PREFIX}/order_check.txt"
exit ${status}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--examples", type=int, default=0, help="random focused exams, reason vs indication (max 100)")
    ap.add_argument("--run-id", default=time.strftime("order_check_%Y%m%d_%H%M"))
    ap.add_argument("--timeout-hours", type=float, default=0.5)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    prefix = f"{RUNS}/{a.run_id}"
    env = {"BUCKET": BUCKET, "RUN_PREFIX": prefix, "SAMPLE": a.sample, "EXAMPLES": a.examples}
    sp = jobs.spec(env, BOOT, MACHINE, a.timeout_hours, disk_gb=100,
                   service_account=CONFIG["env"]["service_account_identity"], image=jobs.PY310_CPU_IMAGE)
    print(f"run folder: gs://{BUCKET}/{prefix}/  (order_check.txt only); --sample {a.sample}")
    if a.submit:
        from google.cloud import storage
        storage.Client().bucket(BUCKET).blob(f"{prefix}/_job/order_reason_check.py").upload_from_filename(str(CHECK))
    jobs.submit(f"cadbusi-{a.run_id}".replace("_", "-"), sp, MACHINE, a.timeout_hours, go=a.submit,
                labels={"stage": "order-check"}, note=f"order-reason check, --sample {a.sample} --examples {a.examples} -> {prefix}")


if __name__ == "__main__":
    main()
