"""Add the treatment columns (treatment.py) to a COPY of a database. The source database is opened read-only.

  python -m src.DB_processing.add_treatment --db current.db --records DIR --pathology pathology.csv --out new.db
--records    output of the lookup job (src/cloud/launch_treatment_lookup.py): treatment_events.csv, surgeries.csv, patients_looked_up.csv
--pathology  cancer and breast surgery parts of the parsed pathology: pid, Pathology_Laterality, SPECIMEN_RECEIVED_DTM,
             SPECIMEN_RESULT_DTM, head (start of the diagnosis text), mal (True = malignant)
Filled: ultrasounds inside the IRB window of patients that were looked up. Every other row stays EMPTY. Empty = not looked up;
'none recorded' = looked up, nothing found.
"""
import argparse
import os
import shutil
import sqlite3

import pandas as pd

from src.DB_processing.treatment import COLUMNS, clean_events, treatment_columns
from src.irb import IRB_END_DATE, IRB_START_DATE

SURGERY = 'MASTECTOMY|LUMPECTOMY'


def cancer_surgeries(path, records):
    """pid, side, date of the lumpectomies and mastectomies of patients with cancer pathology, from pathology and surgery records."""
    p = path.rename(columns={'Pathology_Laterality': 'side'})
    p['date'] = pd.to_datetime(p['SPECIMEN_RECEIVED_DTM'].fillna(p['SPECIMEN_RESULT_DTM']), errors='coerce').dt.normalize()
    p = p[p['side'].isin(['LEFT', 'RIGHT'])]
    head = p['head'].fillna('').str.upper().str.replace(r'\s+', ' ', regex=True).str.slice(0, 140)
    s = records[records['proc'].fillna('').str.contains(SURGERY)].assign(date=lambda x: pd.to_datetime(x['date']))
    s = pd.concat([s[s['side'].isin([x, 'Bilateral'])].assign(side=x.upper()) for x in ('Left', 'Right')])
    out = pd.concat([p[head.str.contains(SURGERY)], s])[['pid', 'side', 'date']].dropna().drop_duplicates()
    return out[(out['date'] >= IRB_START_DATE) & out['pid'].isin(set(p.loc[p['mal'] == 'True', 'pid']))]


def add(db, records, pathology, out):
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; choose a new name')
    read = lambda name: pd.read_csv(f'{records}/{name}.csv', dtype=str)
    asked = set(read('patients_looked_up')['pid'])
    conn = sqlite3.connect(f'file:{os.path.abspath(db)}?mode=ro', uri=True)
    e = pd.read_sql("SELECT accession_number acc, patient_id pid, date, study_laterality side FROM StudyCases "
                    "WHERE modality = 'US' AND date(date) BETWEEN ? AND ?", conn, params=(IRB_START_DATE, IRB_END_DATE))
    conn.close()
    e = e[e['pid'].isin(asked)].reset_index(drop=True)
    e['date'] = pd.to_datetime(e['date'], format='mixed').dt.normalize()
    d = treatment_columns(e, clean_events(read('treatment_events')), cancer_surgeries(pd.read_csv(pathology, dtype=str), read('surgeries')))
    for c in d.columns[3:]:
        d[c] = pd.to_datetime(d[c]).dt.strftime('%Y-%m-%d')
    rows = d.astype(object).where(d.notna(), None).itertuples(index=False, name=None)
    tmp = out + '.partial'
    shutil.copyfile(db, tmp)
    conn = sqlite3.connect(tmp)
    try:
        have = {r[1] for r in conn.execute('PRAGMA table_info(StudyCases)')}      # a later lookup refills the same columns
        for c in (c for c in COLUMNS if c not in have):
            conn.execute(f'ALTER TABLE StudyCases ADD COLUMN {c} TEXT')
        conn.executemany(f'UPDATE StudyCases SET {", ".join(f"{c} = ?" for c in COLUMNS)} WHERE accession_number = ?',
                         [(*r, a) for r, a in zip(rows, e['acc'])])
        conn.commit()
    except Exception:
        conn.close()
        os.remove(tmp)
        raise
    print(pd.read_sql("SELECT coalesce(treatment_status, '(empty)') status, count(*) exams, count(DISTINCT patient_id) patients, "
                      "sum(cancer_surgery_before IS NOT NULL) surgery_before, sum(cancer_surgery_after IS NOT NULL) surgery_after "
                      "FROM StudyCases WHERE modality = 'US' GROUP BY 1", conn).to_string(index=False))
    conn.close()
    os.rename(tmp, out)
    print(f'{len(e):,} exams filled -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('db', 'records', 'pathology', 'out'):
        ap.add_argument(f'--{a}', required=True)
    add(**vars(ap.parse_args()))
