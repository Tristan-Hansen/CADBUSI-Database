import sqlite3

import pandas as pd
import pytest

from src.DB_processing import apply_changes as ac

COLS = ['table', 'key', 'column', 'old', 'new', 'reason', 'status']


def make(tmp_path, rows):
    db = tmp_path / 'a.db'
    c = sqlite3.connect(db)
    study = ', '.join(f'{x} TEXT' for x in ac.CONTEXT['StudyCases'] if not x.startswith('has_'))
    c.execute(f'CREATE TABLE StudyCases (accession_number TEXT PRIMARY KEY, {study}, has_malignant INTEGER, has_benign INTEGER)')
    c.execute(f"CREATE TABLE Images (image_name TEXT, {', '.join(ac.CONTEXT['Images'])})")
    c.execute('CREATE TABLE BadImages (image_name TEXT PRIMARY KEY, dicom_hash TEXT, exclusion_reason TEXT)')
    c.executemany('INSERT INTO StudyCases (accession_number, has_malignant, has_benign) VALUES (?, 0, 0)', [('1',), ('2',)])
    c.execute("INSERT INTO Images (image_name, dicom_hash) VALUES ('i.png', 'h')")
    c.commit()
    c.close()
    csv = tmp_path / 'c.csv'
    pd.DataFrame(rows, columns=COLS).to_csv(csv, index=False)
    return str(db), str(csv), str(tmp_path / 'b.db'), str(tmp_path / 'd.db')


def test_apply_and_diff(tmp_path):
    db, csv, new, out = make(tmp_path, [
        ('StudyCases', '1', 'has_malignant', 0, -1, 'no diagnosis', 'ready'),
        ('StudyCases', '2', 'has_malignant', 0, 1, 'read', 'review'),
        ('BadImages', 'i.png', 'new row', '', 'non-breast area', 'axilla', 'ready')])
    ac.apply(db, csv, new)
    assert sqlite3.connect(db).execute('SELECT has_malignant FROM StudyCases').fetchall() == [(0,), (0,)]
    assert sqlite3.connect(new).execute('SELECT has_malignant FROM StudyCases ORDER BY 1').fetchall() == [(-1,), (0,)]
    ac.diff(db, new, csv, out)
    r = sqlite3.connect(out)
    assert r.execute('SELECT key, old, new FROM all_changes').fetchall() == [('1', 0, -1)]
    assert r.execute('SELECT image_name, dicom_hash FROM BadImages_added').fetchall() == [('i.png', 'h')]
    c = sqlite3.connect(new)                       # a change nobody listed must be caught
    c.execute("UPDATE StudyCases SET has_benign = 1 WHERE accession_number = '2'")
    c.commit()
    with pytest.raises(SystemExit):
        ac.diff(db, new, csv, out + '2')


def test_stops_on_wrong_old_value(tmp_path):
    db, csv, new, _ = make(tmp_path, [('StudyCases', '1', 'has_malignant', 1, 0, 'x', 'ready')])
    with pytest.raises(ValueError):
        ac.apply(db, csv, new)
    assert not (tmp_path / 'b.db').exists()
