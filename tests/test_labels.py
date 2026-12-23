"""An exam side without a diagnosis must end up as has_malignant = -1 (unknown), never 0 (benign).

  python -m pytest tests/test_labels.py      (from the repo root)
"""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.DB_processing import labels
from src.DB_processing.database import DatabaseManager


def test_label_of():
    assert [labels.label_of(x) for x in (None, np.nan, "", " ", "BENIGN2", "MALIGNANT1")] == [-1, -1, -1, -1, 0, 1]


def test_own_side_only():
    d = pd.DataFrame({"study_laterality": ["LEFT", "RIGHT", "RIGHT", "BILATERAL", "LEFT", None],
                      "left_diagnosis": ["MALIGNANT1", "MALIGNANT1", None, None, None, "BENIGN1"],
                      "right_diagnosis": [None, None, "BENIGN2", "MALIGNANT2", None, None]})
    assert labels.has_malignant(d).tolist() == [1, -1, 0, 1, -1, 0]


@pytest.fixture
def db(tmp_path):
    m = DatabaseManager()
    m.db_file = str(tmp_path / "t.db")
    with m as d:
        d.create_schema()
        yield d


def stored(d):
    return dict(d.conn.execute("SELECT accession_number, has_malignant FROM StudyCases").fetchall())


@pytest.mark.parametrize("update_only", [False, True])
def test_storage_keeps_unknown(db, update_only):
    rows = [{"accession_number": str(i), "patient_id": "p", "has_malignant": v}
            for i, v in enumerate([-1, 0, 1, None, True, False, np.int64(-1), np.nan])]
    if update_only:
        db.insert_study_cases_batch([{**r, "has_malignant": 1} for r in rows])
    db.insert_study_cases_batch(rows, update_only=update_only)
    assert list(stored(db).values()) == [-1, 0, 1, -1, 1, 0, -1, -1]


def test_bilateral_split(tmp_path, monkeypatch):
    import src.DB_processing.split_bilateral as sb
    path = str(tmp_path / "b.db")

    def manager():
        m = DatabaseManager()
        m.db_file = path
        return m
    monkeypatch.setattr(sb, "DatabaseManager", manager)
    monkeypatch.setattr(sb, "append_audit", lambda *a: None)
    with manager() as d:
        d.create_schema()
        d.insert_study_cases_batch([{"accession_number": "A", "patient_id": "p", "study_laterality": "BILATERAL", "modality": "US",
                                     "left_diagnosis": "MALIGNANT1", "right_diagnosis": None, "has_malignant": 1, "bi_rads": "6"}])
        d.insert_images_batch([{"image_name": f"{s}.png", "dicom_hash": s, "accession_number": "A", "patient_id": "p",
                                "laterality": s} for s in ("left", "right")])
    sb.split_bilateral_cases_in_db()
    assert dict(sqlite3.connect(path).execute("SELECT accession_number, has_malignant FROM StudyCases")) == {"A_L": 1, "A_R": -1}
