"""Keep only one piece of a run's inputs, so a build can be spread over several machines and merged afterwards.
Whole patients stay together: some steps look at all images of an exam, and all exams of a patient are listed.

  python -m src.cloud.piece 3/10 <dicom_list.txt> <csv> [<csv> ...]     # in the job: files are rewritten in place
  python -m src.cloud.piece merge <run-id>                             # afterwards: runs/<run-id>/database_test/
"""
import contextlib
import csv
import hashlib
import io
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

csv.field_size_limit(2**31 - 1)


def in_piece(patient_id: str, k: int, n: int) -> bool:
    pid = patient_id.strip().lstrip("0")
    return int(hashlib.md5(pid.encode()).hexdigest(), 16) % n == k - 1


def keep_piece(piece: str, dicom_list: str, csvs: list[str]):
    k, n = map(int, piece.split("/"))
    assert 1 <= k <= n, piece
    with open(dicom_list) as f:
        paths = f.read().split()
    with open(dicom_list, "w") as f:
        f.writelines(p + "\n" for p in paths if in_piece(p.split("/")[-2].split("_")[0], k, n))
    for path in csvs:
        with open(path, newline="", encoding="utf-8") as src, open(path + ".tmp", "w", newline="", encoding="utf-8") as out:
            rows, w = csv.reader(src), csv.writer(out)
            header = next(rows)
            w.writerow(header)
            c = header.index("PATIENT_ID")
            w.writerows(r for r in rows if in_piece(r[c], k, n))
        os.replace(path + ".tmp", path)


def merge(run_id: str):
    """One database and one set of image folders from all pieces of a run. The pieces stay as they are."""
    from src.cloud.launch_query import RUNS, bucket
    from src.DB_processing.db_merge import merge_databases
    b, run = bucket(), f"{RUNS}/{run_id}"
    names = [x.name for x in b.list_blobs(prefix=f"{run}/piece_")]
    totals = {x.split("/")[3].split("_")[-1] for x in names}
    if len(totals) != 1:
        raise SystemExit(f"expected one set of pieces, found {sorted(totals) or 'none'}")
    pieces = [f"piece_{k}_of_{n}" for n in totals for k in range(1, int(n) + 1)]
    waiting = [p for p in pieces if f"{run}/{p}/database_test/_DONE" not in names]
    if waiting:
        raise SystemExit(f"not finished: {waiting}")
    todo = [x for x in names if x.split("/")[5:6] and x.split("/")[5] in ("images", "inpainted", "lesion_masks", "videos")]
    with ThreadPoolExecutor(32) as ex:                                     # copied inside the bucket, nothing is downloaded
        list(ex.map(lambda x: b.copy_blob(b.blob(x), b, f"{run}/{x.split('/', 4)[4]}"), todo))
    with tempfile.TemporaryDirectory() as d:
        for p in pieces:
            b.blob(f"{run}/{p}/database_test/cadbusi.db").download_to_filename(f"{d}/{p}.db")
        for p in pieces[1:]:
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                merge_databases(f"{d}/{p}.db", f"{d}/{pieces[0]}.db")
            if "SKIPPED" in log.getvalue():
                raise SystemExit(log.getvalue())
        # in small parts, so a slow connection does not time out
        b.blob(f"{run}/database_test/cadbusi.db", chunk_size=8 * 2**20).upload_from_filename(f"{d}/{pieces[0]}.db", timeout=600)
    print(f"{len(pieces)} pieces, {len(todo):,} files -> gs://{b.name}/{run}/database_test/")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        keep_piece(sys.argv[1], sys.argv[2], sys.argv[3:])
