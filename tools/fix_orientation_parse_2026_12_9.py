"""Re-derive Images.orientation and Videos.orientation from `description` with the fixed parser (2026-12-09).

The bug: `label_parser` matches on the description with spaces removed, and the orientation dict checked trans (with
OCR fragments 'tra', 'ans') before radial. "left radial" -> "leftradial" holds "tra", so radial frames whose side word
sits right before "radial" were stored as trans. `src/DB_processing/image_processing.py` now checks anti-radial and
radial first (oblique stays last). Second bug, same fix: anti-radial only matched the hyphenated "anti-rad", so
"antiradial", "anti radial", "anti_radial", "a-radial" and "ant-radial" were stored as radial; those spellings are now
anti-radial candidates.

Only rows whose stored orientation equals the OLD parser's output are touched (so a value that came from anywhere
else is left alone), and only when the new parser disagrees. Nothing else in the database is changed.

    python tools/fix_orientation_parse_2026_12_9.py --db cadbusi_2026_11_14.db --out cadbusi_2026_12_9.db \
        --parser src/DB_processing/image_processing.py --report-dir .
Writes: <out> (a patched copy), orientation_fix_report.json, orientation_changes.csv.gz
"""
from __future__ import annotations

import argparse
import gzip
import csv
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

OLD_ORIENTATION = {
    'long': ['long', 'lon', 'ong'],
    'trans': ['trans', 'tran', 'tra', 'ans'],
    'anti-radial': ['anti-rad', 'anti-radial'],
    'radial': ['radial'],
    'oblique': ['oblique'],
}
TABLES = {"Images": "image_name", "Videos": "dicom_hash"}


def load_parser(path: str):
    """`description_labels_dict`, `contains_substring` and `label_parser`, executed from the repo file itself so the
    fix applied here is exactly the code that processes new data."""
    src = Path(path).read_text(encoding="utf-8")
    i, j = src.index("description_labels_dict"), src.index("def find_time_substring")
    ns: dict = {}
    exec(src[i:j], ns)  # noqa: S102 - our own repo code, two dicts and two pure functions
    return ns["label_parser"], ns["description_labels_dict"]["orientation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parser", required=True)
    ap.add_argument("--report-dir", default=".")
    a = ap.parse_args()
    label_parser, new_dict = load_parser(a.parser)
    shutil.copyfile(a.db, a.out)
    con = sqlite3.connect(a.out)
    rep = {"source_db": Path(a.db).name, "patched_db": Path(a.out).name,
           "new_orientation_order": list(new_dict), "old_orientation_order": list(OLD_ORIENTATION), "tables": {}}
    out_csv = Path(a.report_dir) / "orientation_changes.csv.gz"
    with gzip.open(out_csv, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["table", "key", "description", "old", "new"])
        for table, key in TABLES.items():
            rows = con.execute(f"SELECT rowid, {key}, description, orientation FROM {table}").fetchall()
            stats = Counter()
            trans = Counter()
            upd = []
            for rowid, k, desc, stored in rows:
                stats["rows"] += 1
                if desc is None:
                    stats["no_description"] += 1
                    continue
                old = label_parser(desc, OLD_ORIENTATION)
                new = label_parser(desc, new_dict)
                if stored != old:
                    stats["stored_not_old_parse"] += 1
                    continue
                stats["stored_matches_old_parse"] += 1
                if new != old:
                    upd.append((new, rowid))
                    trans[f"{old} -> {new}"] += 1
                    w.writerow([table, k, desc, old, new])
            con.executemany(f"UPDATE {table} SET orientation = ? WHERE rowid = ?", upd)
            con.commit()
            after = Counter(r[0] for r in con.execute(f"SELECT orientation FROM {table}"))
            stats["changed"] = len(upd)
            rep["tables"][table] = {**stats, "transitions": dict(trans.most_common()),
                                    "orientation_counts_after": dict(after.most_common())}
            print(table, json.dumps(rep["tables"][table], indent=1), flush=True)
    con.execute("PRAGMA integrity_check")
    con.close()
    Path(a.report_dir, "orientation_fix_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
