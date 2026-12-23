"""StudyCases.has_malignant: the one place that turns side diagnoses into a label.

   1  the exam's own side has a MALIGNANT diagnosis
   0  the exam's own side has a diagnosis and it is not malignant
  -1  the exam's own side has no diagnosis: unknown, never benign

LEFT / RIGHT exams use only their own side. Exams still marked BILATERAL (before split_bilateral.py) use either side.
"""
import pandas as pd

UNKNOWN = -1


def label_of(diagnosis) -> int:
    """Label of one side's diagnosis text."""
    if diagnosis is None or pd.isna(diagnosis) or not str(diagnosis).strip():
        return UNKNOWN
    return int('MALIGNANT' in str(diagnosis).upper())


def has_malignant(df: pd.DataFrame) -> pd.Series:
    """Label per row from left_diagnosis, right_diagnosis and study_laterality."""
    left, right = df['left_diagnosis'].map(label_of), df['right_diagnosis'].map(label_of)
    out = pd.concat([left, right], axis=1).max(axis=1)
    if 'study_laterality' in df.columns:
        lat = df['study_laterality'].fillna('').astype(str).str.upper()
        out = out.mask(lat == 'LEFT', left).mask(lat == 'RIGHT', right)
    return out.astype(int)


def db_value(value) -> int:
    """has_malignant as stored in SQLite. Missing or unrecognised values are unknown, not benign."""
    if value is None or pd.isna(value):
        return UNKNOWN
    if value in ('T', True, 1, '1'):
        return 1
    if value in ('F', False, 0, '0'):
        return 0
    return UNKNOWN
