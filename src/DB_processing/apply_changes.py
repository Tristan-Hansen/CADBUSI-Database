"""Apply planned_changes.csv to a COPY of a database, and list every difference between two databases in a third one.

  python -m src.DB_processing.apply_changes apply --db current.db --changes planned_changes.csv --out cleaned.db
      Applies the 'ready' lines only. Checks every old value first and stops at the first mismatch. --db is opened read-only.

  python -m src.DB_processing.apply_changes diff --old current.db --new cleaned.db --changes planned_changes.csv --out changes.db
      Compares every row and column of every table (it does not trust the list), then checks the result against the list.
      changes.db: summary, all_changes (one row per value), <table>_changed (one row per changed row, old and new side by
      side), <table>_added / _removed, not_applied (the 'review' and 'keep' lines).
"""
import argparse
import os
import shutil
import sqlite3

import pandas as pd

from src.DB_processing import labels

KEY = {'StudyCases': 'accession_number', 'Images': 'image_name', 'BadImages': 'image_name'}
CONTEXT = {
    'StudyCases': ['patient_id', 'date', 'modality', 'study_laterality', 'bi_rads', 'was_bilateral', 'test_description',
                   'left_diagnosis', 'right_diagnosis', 'left_diagnosis_source', 'right_diagnosis_source', 'has_malignant',
                   'has_benign', 'rad_impression'],
    'Images': ['accession_number', 'dicom_hash', 'description', 'area', 'laterality', 'orientation', 'clock_pos', 'nipple_dist'],
}


def read_only(path):
    return sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)


def norm(v):
    """Value as text, so the CSV's '4' equals the database's 4 and 4.0. Empty text and NULL are the same in a CSV."""
    if v is None or v == '' or (isinstance(v, float) and v != v):
        return None
    try:
        return repr(float(v))
    except ValueError:
        return str(v)


def read_changes(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def apply(db, changes, out):
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; choose a new name')
    todo = read_changes(changes)
    todo = todo[todo['status'] == 'ready']
    tmp = out + '.partial'
    shutil.copyfile(db, tmp)
    conn = sqlite3.connect(tmp)
    try:
        for (table, col), d in todo.groupby(['table', 'column']):
            key = KEY[table]
            if col == 'new row':
                conn.executemany(f"INSERT INTO {table} (image_name, dicom_hash, exclusion_reason) "
                                 "SELECT image_name, dicom_hash, ? FROM Images WHERE image_name = ?", zip(d['new'], d['key']))
                have = {r[0] for r in conn.execute(f'SELECT image_name FROM {table}')}
                missing = set(d['key']) - have
                if missing:
                    raise ValueError(f'{table}: {len(missing)} rows not added')
            else:
                now = dict(conn.execute(f'SELECT {key}, {col} FROM {table}'))
                bad = [k for k, old in zip(d['key'], d['old']) if k not in now or norm(now[k]) != norm(old)]
                if bad:
                    raise ValueError(f'{table}.{col}: {len(bad)} old values differ from the list, first {bad[0]}')
                conn.executemany(f'UPDATE {table} SET {col} = ? WHERE {key} = ?',
                                 [(None if v == '' else v, k) for k, v in zip(d['key'], d['new'])])
            print(f'{table}.{col}: {len(d):,}')
        conn.commit()
    except Exception:
        conn.close()
        os.remove(tmp)
        raise
    conn.close()
    os.rename(tmp, out)
    print(f'{len(todo):,} changes -> {out}')


def _group(r):
    """Plain-language reason for a has_malignant change."""
    if r['column'] != 'has_malignant':
        return ''
    if r['new'] == labels.UNKNOWN:
        return 'benign label withdrawn' if r['reason_label'] == 'benign -> unknown' else 'never had a diagnosis'
    return r['reason_label']


def diff(old, new, changes, out):
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; choose a new name')
    listed = read_changes(changes)
    ready = listed[listed['status'] == 'ready']
    why = {(t, k, c): r for t, k, c, r in ready[['table', 'key', 'column', 'reason']].itertuples(index=False)}
    label_why = {k: r for t, k, c, r in ready[['table', 'key', 'column', 'reason']].itertuples(index=False)
                 if c.endswith('_diagnosis')}
    conn = read_only(old)
    conn.execute('ATTACH ? AS n', (f'file:{os.path.abspath(new)}?mode=ro',))
    res = sqlite3.connect(out)

    def schema(db):
        return dict(conn.execute(f"SELECT name, sql FROM {db}.sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    assert schema('main') == schema('n'), 'the two databases do not have the same tables and columns'

    cells, checked, extra = [], [], {}
    for (t,) in conn.execute("SELECT name FROM main.sqlite_master WHERE type='table' AND name != 'sqlite_sequence'").fetchall():
        info = conn.execute(f'PRAGMA main.table_info({t})').fetchall()
        cols = [c[1] for c in info]
        key = KEY.get(t) or next(c[1] for c in info if c[5])
        a, b = (conn.execute(f'SELECT count(*) FROM {d}.{t}').fetchone()[0] for d in ('main', 'n'))
        n0 = len(cells)
        differs = ' OR '.join(f'o."{c}" IS NOT w."{c}"' for c in cols)
        sel = ', '.join([f'o."{c}"' for c in cols] + [f'w."{c}"' for c in cols])
        for row in conn.execute(f'SELECT {sel} FROM main.{t} o JOIN n.{t} w ON o."{key}" = w."{key}" WHERE {differs}'):
            rec = dict(zip(cols, row))
            for i, c in enumerate(cols):
                if row[i] != row[i + len(cols)]:
                    cells.append((t, rec[key], c, row[i], row[i + len(cols)]))
        for name, x, y in (('added', 'n', 'main'), ('removed', 'main', 'n')):
            d = pd.read_sql(f'SELECT * FROM {x}.{t} x WHERE NOT EXISTS (SELECT 1 FROM {y}.{t} y WHERE y."{key}" = x."{key}")', conn)
            if len(d):
                extra[f'{t}_{name}'] = d
        added, removed = (len(extra.get(f'{t}_{s}', ())) for s in ('added', 'removed'))
        checked.append((t, len(cols), a, b, len({c[1] for c in cells[n0:]}), len(cells) - n0, added, removed))
        print('%s: %d columns, %d -> %d rows; %d rows changed, %d values, %d added, %d removed' % checked[-1])

    d = pd.DataFrame(cells, columns=['table', 'key', 'column', 'old', 'new'], dtype=object)
    d['reason'] = [why.get(k, 'NOT IN THE LIST') for k in zip(d['table'], d['key'], d['column'])]
    d['reason_label'] = d['key'].map(label_why)
    d['group'] = d.apply(_group, axis=1)

    # the differences found must be exactly the 'ready' lines
    want = {(t, k, c, norm(o), norm(v)) for t, k, c, o, v in
            ready.loc[ready['column'] != 'new row', ['table', 'key', 'column', 'old', 'new']].itertuples(index=False)}
    got = {(t, k, c, norm(o), norm(v)) for t, k, c, o, v in d[['table', 'key', 'column', 'old', 'new']].itertuples(index=False)}
    rows_want = {(t, k) for t, k in ready.loc[ready['column'] == 'new row', ['table', 'key']].itertuples(index=False)}
    rows_got = {(n.rsplit('_', 1)[0], k) for n, x in extra.items() if n.endswith('_added') for k in x[KEY[n.rsplit('_', 1)[0]]]}
    ok = want == got and rows_want == rows_got and not any(n.endswith('_removed') for n in extra)
    print(f'differences found {len(got):,} values + {len(rows_got):,} rows; listed {len(want):,} + {len(rows_want):,}; '
          f'{"EXACT MATCH" if ok else "MISMATCH"}')

    d.drop(columns='reason_label').to_sql('all_changes', res, index=False)
    for t, ctx in CONTEXT.items():
        x = d[d['table'] == t]
        if x.empty:
            continue
        key = KEY[t]
        side = [x.pivot(index='key', columns='column', values=v).add_suffix(f'__{v}') for v in ('old', 'new')]
        wide = pd.concat(side, axis=1)
        changed = [c for c in ctx if c in set(x['column'])] + sorted(set(x['column']) - set(ctx))
        wide = wide[[f'{c}__{v}' for c in changed for v in ('old', 'new')]]
        wide.insert(0, 'columns_changed', x.groupby('key')['column'].agg(lambda s: ', '.join(sorted(s))))
        if t == 'StudyCases':
            wide.insert(0, 'why', x[x['group'] != ''].set_index('key')['group'])
            wide['why'] = wide['why'].fillna(x.set_index('key')['reason_label'].groupby(level=0).first())
        conn.execute('CREATE TEMP TABLE IF NOT EXISTS k (k TEXT PRIMARY KEY)')
        conn.execute('DELETE FROM k')
        conn.executemany('INSERT INTO k VALUES (?)', [(k,) for k in wide.index])
        now = pd.read_sql(f'SELECT {key}, {", ".join(ctx)} FROM n.{t} JOIN k ON k.k = {key}', conn).set_index(key)
        keep = [c for c in ctx if c not in changed]
        full = now[keep].join(wide)
        for c in changed:   # value unchanged on this row: show the current value on both sides
            same = ~full.index.isin(x.loc[x['column'] == c, 'key'])
            for v in ('old', 'new'):
                full[f'{c}__{v}'] = full[f'{c}__{v}'].astype(object).where(~same, now[c].reindex(full.index).astype(object))
        text = [c for c in ('rad_impression',) if c in full]
        full = full[['columns_changed'] + (['why'] if 'why' in full else []) + [c for c in full if c not in ('columns_changed', 'why', *text)] + text]
        full.reset_index().to_sql(f'{t}_changed', res, index=False)
    for name, x in extra.items():
        x.to_sql(name, res, index=False)
    held = listed[listed['status'] != 'ready']
    held.to_sql('not_applied', res, index=False)
    pd.DataFrame(checked, columns=['table', 'columns_compared', 'rows_old', 'rows_new', 'rows_changed', 'values_changed',
                                   'rows_added', 'rows_removed']).to_sql('tables_compared', res, index=False)
    s = d.assign(old=d['old'].map(lambda v: 'empty' if v is None else str(v)), new=d['new'].map(lambda v: 'empty' if v is None else str(v)))
    many = s['column'].isin(['description', 'clock_pos', 'nipple_dist'])
    s.loc[many, 'new'] = 'text read from the image'
    s = s.groupby(['table', 'column', 'old', 'new', 'reason', 'group']).size().rename('values').reset_index()
    s.sort_values('values', ascending=False).to_sql('summary', res, index=False)
    res.commit()
    res.close()
    conn.close()
    if not ok:
        raise SystemExit('the differences are not the same as the list; see all_changes')
    print(f'-> {out}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('apply')
    for a in ('db', 'changes', 'out'):
        p.add_argument(f'--{a}', required=True)
    p = sub.add_parser('diff')
    for a in ('old', 'new', 'changes', 'out'):
        p.add_argument(f'--{a}', required=True)
    a = vars(ap.parse_args())
    {'apply': apply, 'diff': diff}[a.pop('cmd')](**a)


if __name__ == '__main__':
    main()
