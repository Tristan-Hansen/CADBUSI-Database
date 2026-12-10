"""Run the exam-reason backfill pull (src/data_ingest/exam_reason.py) as a Vertex job. DRY-RUN BY DEFAULT.

Inside the Mayo perimeter, as the Workbench service account: for every breast exam in the IRB window, the order's
reason for exam + diagnosis code and the report's Indication, keyed by the FF1-encrypted accession number. The key
comes from gs://.../Keys/encryption_key.pkl (the job refuses to run without it) and stays on the worker. Writes only:
  gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/exam_reason_enc.csv
  gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/_job.log
Dependencies: the query wheelhouse (launch_query.WHEELHOUSE).

  python -m src.cloud.launch_exam_reason --limit 2000            # dry run (canary)
  python -m src.cloud.launch_exam_reason --limit 2000 --submit   # canary
  python -m src.cloud.launch_exam_reason --submit                # full pull
"""
from __future__ import annotations

import argparse
import time

from config import CONFIG
from src.cloud import jobs
from src.cloud.launch_query import BUCKET, RUNS, WHEELHOUSE, bucket, code_tarball

MACHINE = "n2-standard-8"

BOOT = r"""set -eo pipefail
case "${RUN_PREFIX}" in Databases/runs/?*) ;; *) echo "refusing RUN_PREFIX=${RUN_PREFIX}"; exit 2;; esac
mkdir -p /workdir/out && cd /workdir
exec > >(tee -a /workdir/_job.log) 2>&1
echo "== $(date -u) run ${RUN_PREFIX}"
gsutil -q cp "gs://${BUCKET}/${RUN_PREFIX}/_job/code.tar.gz" . && mkdir -p repo && tar xzf code.tar.gz -C repo
gsutil -q cp "gs://${BUCKET}/${WHEELHOUSE}" wh.tar.gz && tar xzf wh.tar.gz
pip install -q --no-index --find-links wheelhouse -r query_requirements.in 2>&1 | tail -20
gsutil -q cp "gs://${BUCKET}/Keys/encryption_key.pkl" /workdir/encryption_key.pkl
[ -s /workdir/encryption_key.pkl ] || { echo "encryption key missing, refusing to run"; exit 3; }
cd repo
export CADBUSI_WRITE_PREFIX="${RUN_PREFIX}/"
status=0
python3 -m src.data_ingest.exam_reason --key /workdir/encryption_key.pkl --out /workdir/out/exam_reason_enc.csv \
  ${LIMIT:+--limit ${LIMIT}} || status=$?
echo "== exit status ${status}"
[ "${status}" = 0 ] && gsutil -q cp /workdir/out/exam_reason_enc.csv "gs://${BUCKET}/${RUN_PREFIX}/exam_reason_enc.csv"
gsutil -q cp /workdir/_job.log "gs://${BUCKET}/${RUN_PREFIX}/_job.log" || true
exit ${status}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="canary: first N accessions (0 = all)")
    ap.add_argument("--run-id", default=time.strftime("exam_reason_%Y%m%d_%H%M"))
    ap.add_argument("--timeout-hours", type=float, default=1.5)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    prefix = f"{RUNS}/{a.run_id}"
    env = {"BUCKET": BUCKET, "RUN_PREFIX": prefix, "WHEELHOUSE": WHEELHOUSE, "LIMIT": a.limit or ""}
    sp = jobs.spec(env, BOOT, MACHINE, a.timeout_hours, disk_gb=100,
                   service_account=CONFIG["env"]["service_account_identity"], image=jobs.PY310_CPU_IMAGE)
    print(f"run folder: gs://{BUCKET}/{prefix}/  (exam_reason_enc.csv + _job.log); limit {a.limit or 'none'}")
    if a.submit:
        code = code_tarball()
        bucket().blob(f"{prefix}/_job/code.tar.gz").upload_from_string(code, timeout=600)
        print(f"staged code snapshot ({len(code) / 1e6:.1f} MB)")
    jobs.submit(f"cadbusi-{a.run_id}".replace("_", "-"), sp, MACHINE, a.timeout_hours, go=a.submit,
                labels={"stage": "exam-reason"}, note=f"exam-reason backfill pull, limit {a.limit or 'none'} -> {prefix}")


if __name__ == "__main__":
    main()
