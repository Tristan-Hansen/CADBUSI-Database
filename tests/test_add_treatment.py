import sqlite3

import pandas as pd

from src.DB_processing.add_treatment import add


def test_columns_are_filled_only_where_looked_up(tmp_path):
    db = tmp_path / 'a.db'
    c = sqlite3.connect(db)
    c.execute('CREATE TABLE StudyCases (accession_number TEXT PRIMARY KEY, patient_id TEXT, date TEXT, modality TEXT, study_laterality TEXT)')
    c.executemany('INSERT INTO StudyCases VALUES (?,?,?,?,?)', [
        ('1_L', 'p1', '2020-03-01 10:00:00', 'US', 'LEFT'), ('1_R', 'p1', '2020-03-01 10:00:00', 'US', 'RIGHT'),
        ('old', 'p1', '2017-12-31 10:00:00', 'US', 'LEFT'), ('mg', 'p1', '2020-03-01', 'MG', 'LEFT'),
        ('2', 'p2', '2020-03-01', 'US', 'LEFT'), ('3', 'p3', '2020-03-01', 'US', 'LEFT')])
    c.commit()
    c.close()
    pd.DataFrame({'pid': ['p1', 'p2']}).to_csv(tmp_path / 'patients_looked_up.csv', index=False)
    pd.DataFrame({'pid': ['p1', 'p1'], 'd': ['2020-02-20', '2020-03-10'], 'kind': 'chemo', 'name': 'PACLITAXEL', 'status': 'COMPLETED'}
                 ).to_csv(tmp_path / 'treatment_events.csv', index=False)
    pd.DataFrame({'pid': ['p1', 'p2'], 'date': '2020-06-01', 'proc': 'MASTECTOMY SIMPLE', 'side': 'Left'}
                 ).to_csv(tmp_path / 'surgeries.csv', index=False)
    pd.DataFrame({'pid': ['p1'], 'Pathology_Laterality': 'LEFT', 'SPECIMEN_RECEIVED_DTM': '2020-01-15', 'SPECIMEN_RESULT_DTM': None,
                  'head': 'A. LEFT BREAST, BIOPSY: CARCINOMA', 'mal': True}).to_csv(tmp_path / 'path.csv', index=False)
    before = db.read_bytes()
    add(str(db), str(tmp_path), str(tmp_path / 'path.csv'), str(tmp_path / 'b.db'))
    got = {r[0]: r[1:] for r in sqlite3.connect(tmp_path / 'b.db').execute(
        'SELECT accession_number, treatment_status, treatment_drugs, treatment_start, cancer_surgery_after FROM StudyCases')}
    assert got == {'1_L': ('during', 'paclitaxel', '2020-02-20', '2020-06-01'), '1_R': ('during', 'paclitaxel', '2020-02-20', None),
                   'old': (None,) * 4, 'mg': (None,) * 4, '3': (None,) * 4,
                   '2': ('none recorded', None, None, None)}               # surgery without cancer pathology is not a cancer surgery
    assert db.read_bytes() == before
