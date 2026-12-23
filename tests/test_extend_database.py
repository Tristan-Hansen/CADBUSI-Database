"""Extending an existing database: two-sided exams are recognised and refreshed, old labels are corrected, and frames
without an annotation box borrow one from their exam.

  python -m pytest tests/test_extend_database.py      (from the repo root)
"""
import ast
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.DB_processing import db_merge
from src.DB_processing.database import DatabaseManager

SRC = Path(__file__).resolve().parents[1] / "src/DB_processing"


def function(file, name, **env):
    """One function out of a module whose imports need models or a GPU."""
    tree = ast.parse((SRC / file).read_text(encoding="utf8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([fn], []), file, "exec"), env)
    return env[name]


@pytest.fixture
def dest(tmp_path):
    path = str(tmp_path / "dest.db")
    m = DatabaseManager()
    m.db_file = path
    with m as d:
        d.create_schema()
        base = dict(patient_id="p", modality="US", left_diagnosis=None, right_diagnosis=None)
        d.insert_study_cases_batch([
            {**base, "accession_number": "A_L", "original_accession_number": "A", "study_laterality": "LEFT", "bi_rads": "6"},
            {**base, "accession_number": "A_R", "original_accession_number": "A", "study_laterality": "RIGHT", "bi_rads": "6"},
            {**base, "accession_number": "B", "original_accession_number": None, "study_laterality": "LEFT", "bi_rads": "2"},
            {**base, "accession_number": "OLD", "original_accession_number": None, "study_laterality": "LEFT", "bi_rads": "2"}])
        d.conn.execute("UPDATE StudyCases SET has_malignant = 0")          # how older builds stored "no diagnosis"
        d.conn.commit()
    return path


def rows(path):
    return {r[0]: r[1:] for r in sqlite3.connect(path).execute(
        "SELECT accession_number, study_laterality, left_diagnosis, right_diagnosis, has_malignant FROM StudyCases")}


def test_refresh_and_relabel(dest, tmp_path):
    csv = tmp_path / "anon.csv"
    pd.DataFrame({"PATIENT_ID": "p", "ACCESSION_NUMBER": ["A", "B", "NEW"], "Study_Laterality": ["BILATERAL", "LEFT", "LEFT"],
                  "left_diagnosis": ["MALIGNANT2", "BENIGN1", "BENIGN1"], "right_diagnosis": [None, None, "BENIGN1"],
                  "left_diagnosis_source": ["x", "y", "z"], "right_diagnosis_source": [None, None, None]}).to_csv(csv, index=False)
    db_merge._refresh_studycases_from_anon(dest, str(csv))
    db_merge.relabel(dest)
    assert rows(dest) == {"A_L": ("LEFT", "MALIGNANT2", None, 1), "A_R": ("RIGHT", None, None, -1),
                          "B": ("LEFT", "BENIGN1", None, 0), "OLD": ("LEFT", None, None, -1)}


def test_existing_pairs_know_two_sided_exams(dest):
    pairs = function("dcm_parser.py", "get_existing_study_pairs", os=os, sqlite3=sqlite3)(dest)
    assert {("p", "A"), ("p", "B"), ("p", "OLD")} <= pairs


def test_missing_box_from_siblings():
    fill = function("image_processing.py", "fill_missing_boxes", os=os, np=np, append_audit=lambda *a: None)
    df = pd.DataFrame({"image_name": ["a", "b", "c", "d"], "accession_number": ["1", "1", "1", "2"]})
    got = fill([("a", [100, 500, 300, 540]), ("b", []), ("c", [100, 500, 300, 540]), ("d", [])], df)
    assert got == [("a", [100, 500, 300, 540]), ("b", [50, 460, 350, 580]), ("c", [100, 500, 300, 540]), ("d", [])]


@pytest.mark.parametrize("apply", [False, True])
def test_merge_leaves_labels_alone_unless_told(dest, tmp_path, apply):
    csv, new = tmp_path / "anon.csv", str(tmp_path / "new.db")
    pd.DataFrame({"PATIENT_ID": "p", "ACCESSION_NUMBER": ["A", "NEW"], "Study_Laterality": ["BILATERAL", "LEFT"], "MODALITY": "US",
                  "DATE": "2026-03-01", "BI-RADS": ["6", "1"], "left_diagnosis": ["MALIGNANT2", "BENIGN1"],
                  "right_diagnosis": ["BENIGN2", None], "left_diagnosis_source": "x", "right_diagnosis_source": "y"}).to_csv(csv, index=False)
    m = DatabaseManager()
    m.db_file = new
    with m as d:
        d.create_schema()
        d.insert_study_cases_batch([{"accession_number": "NEW", "patient_id": "p", "modality": "US", "study_laterality": "LEFT",
                                     "left_diagnosis": "BENIGN1", "right_diagnosis": None, "has_malignant": 0}])
    db_merge.merge_databases(new, dest, str(csv), apply_labels=apply)
    ch = pd.read_csv(tmp_path / "label_changes.csv")
    assert sorted(ch.label_query) == ["benign", "malignant"] and set(ch.label_db) == {"unknown"}
    got = {k: v[3] for k, v in rows(dest).items()}
    assert got == ({"A_L": 1, "A_R": 0, "B": -1, "OLD": -1, "NEW": 0} if apply else {"A_L": 0, "A_R": 0, "B": 0, "OLD": 0, "NEW": 0})
