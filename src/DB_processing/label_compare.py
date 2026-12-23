"""Which breast-side labels would change if the database took its labels from a newer query? Reads only, changes nothing.

Each ultrasound is compared per breast side (a two-sided exam counts as two). Label = the side's own diagnosis: malignant,
benign, or unknown when there is none.

  python -m src.DB_processing.label_compare --db cadbusi.db --csv endpoint_data.csv --key encryption_key.pkl --out DIR
--key encrypts the IDs of a raw query file; leave it out for anon_data.csv, whose IDs are already encrypted.
Out: DIR/label_changes.csv (one row per changed side, encrypted IDs), DIR/label_summary.txt
"""
import argparse
import os
import pickle
import sqlite3

import pandas as pd

from src.DB_processing import labels

NAME = {1: 'malignant', 0: 'benign', labels.UNKNOWN: 'unknown'}
CSV_COLS = ['PATIENT_ID', 'ACCESSION_NUMBER', 'MODALITY', 'DATE', 'BI-RADS', 'Study_Laterality', 'left_diagnosis',
            'right_diagnosis', 'left_diagnosis_source', 'right_diagnosis_source']


def _per_side(df):
    """acc, laterality, date, bi_rads, left/right diagnosis + source -> one row per breast side."""
    out = []
    for side in ('LEFT', 'RIGHT'):
        d = df[df['laterality'].isin([side, 'BILATERAL'])]
        out.append(pd.DataFrame({'acc': d['acc'], 'side': side, 'date': d['date'], 'bi_rads': d['bi_rads'],
                                 'dx': d[f'{side.lower()}_diagnosis'], 'source': d[f'{side.lower()}_diagnosis_source'],
                                 'label': d[f'{side.lower()}_diagnosis'].map(labels.label_of).map(NAME)}))
    return pd.concat(out).drop_duplicates(['acc', 'side'])


def stored_sides(db_path):
    conn = sqlite3.connect(f'file:{os.path.abspath(db_path)}?mode=ro', uri=True)
    d = pd.read_sql("SELECT accession_number, original_accession_number, date, bi_rads, study_laterality, left_diagnosis, "
                    "right_diagnosis, left_diagnosis_source, right_diagnosis_source FROM StudyCases WHERE modality = 'US'",
                    conn)                                                  # no dtype=str: it turns NULL into the text 'None'
    conn.close()
    orig = d['original_accession_number']
    d['acc'] = orig.where(orig.notna() & (orig != ''), d['accession_number'])
    d['laterality'] = d['study_laterality']
    return _per_side(d)


def query_sides(csv_path, key=None):
    d = pd.read_csv(csv_path, usecols=CSV_COLS, dtype=str)
    d = d[d['MODALITY'].fillna('').str.upper().str.contains('US')].copy()
    d['acc'] = d['ACCESSION_NUMBER'].str.strip()
    if key is not None:
        from src.encrypt_keys import encrypt_single_id
        d['acc'] = [encrypt_single_id(key, a) for a in d['acc']]
    d = d.rename(columns={'Study_Laterality': 'laterality', 'DATE': 'date', 'BI-RADS': 'bi_rads'})
    d['bi_rads'] = d['bi_rads'].str.replace(r'\.0$', '', regex=True)
    return _per_side(d)


def compare(old, new):
    m = old.merge(new, on=['acc', 'side'], how='outer', suffixes=('_db', '_query'), indicator=True)
    both = m[m['_merge'] == 'both'].drop(columns='_merge')
    return both, m


def report(old, new, out_dir):
    both, m = compare(old, new)
    ch = both[both['label_db'] != both['label_query']]
    ch.to_csv(os.path.join(out_dir, 'label_changes.csv'), index=False)
    lines = [f"breast sides in the database {len(old):,}, in the query {len(new):,}, in both {len(both):,}",
             f"only in the database {(m['_merge'] == 'left_only').sum():,}, only in the query (new) {(m['_merge'] == 'right_only').sum():,}",
             f"labels that differ: {len(ch):,}", "", "database (rows) vs query (columns)",
             pd.crosstab(both['label_db'], both['label_query']).to_string(), "", "changed, by BI-RADS in the query",
             pd.crosstab(ch['bi_rads_query'].fillna('none'), ch['label_db'] + ' -> ' + ch['label_query']).to_string(), "",
             "changed, by year", pd.crosstab(ch['date_query'].str[:4], ch['label_db'] + ' -> ' + ch['label_query']).to_string(), "",
             "changed, by rule (database -> query)",
             (ch['source_db'].fillna('none') + ' -> ' + ch['source_query'].fillna('none')).value_counts().head(25).to_string(), "",
             "labels of the new sides", new[~new.set_index(['acc', 'side']).index.isin(old.set_index(['acc', 'side']).index)]
             ['label'].value_counts().to_string()]
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'label_summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)
    return ch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--key')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    key = pickle.load(open(a.key, 'rb')) if a.key else None
    os.makedirs(a.out, exist_ok=True)
    report(stored_sides(a.db), query_sides(a.csv, key), a.out)


if __name__ == '__main__':
    main()
