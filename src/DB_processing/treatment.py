"""Treatment columns of an ultrasound, from Mayo's treatment records (dates of doses, not report text).

  treatment_status             before     no dose yet, the first one comes within 90 days
                               during     between two doses of a course, or just after a dose
                               finished   doses were given, the last one is longer ago
                               none recorded   nothing at Mayo; the patient may have been treated elsewhere, so never read it as "no"
  treatment_type               chemo, targeted, endocrine, radiation, infusion (chemotherapy visit, drug not named)
  treatment_drugs              drug names of that course
  treatment_start              first dose of the course
  treatment_last_dose          last dose on or before the exam
  cancer_surgery_before/after  nearest lumpectomy or mastectomy of this breast before / after the exam

These come from after-the-fact records: for sorting training data, never a model input.
"""
import re

import pandas as pd

COLUMNS = ['treatment_status', 'treatment_type', 'treatment_drugs', 'treatment_start', 'treatment_last_dose',
           'cancer_surgery_before', 'cancer_surgery_after']
NONE = 'none recorded'
DRUGS = ('ado-trastuzumab|trastuzumab|pertuzumab|pembrolizumab|atezolizumab|sacituzumab|lapatinib|neratinib|tucatinib|palbociclib|'
         'ribociclib|abemaciclib|olaparib|everolimus|bevacizumab|paclitaxel|docetaxel|doxorubic|epirubicin|cyclophosphamide|'
         'carboplatin|cisplatin|capecitabine|gemcitabine|eribulin|vinorelbine|fluorouracil|methotrexate|ixabepilone|tamoxifen|'
         'letrozole|anastrozole|exemestane|fulvestrant|goserelin|leuprolide|toremifene')
# days: a dose this recent is "during"; or a dose this recent AND the next one this soon; a longer gap starts a new course
RULES = {'chemo': (21, 45, 60), 'targeted': (21, 45, 60), 'infusion': (21, 45, 60), 'radiation': (3, 10, 21), 'endocrine': (365, 365, 400)}
BEFORE = 90


def drug_of(name):
    m = re.search(DRUGS, str(name).lower())
    return {'doxorubic': 'doxorubicin'}.get(m.group(), m.group()) if m else ''


def clean_events(ev):
    """One row per patient, day, kind and drug. A bare chemotherapy-visit code is dropped when that day has a named drug."""
    ev = ev[ev['kind'].isin(['chemo', 'targeted', 'endocrine', 'radiation'])].copy()
    ev['d'] = pd.to_datetime(ev['d'])
    ev['drug'] = ev['name'].map({n: drug_of(n) for n in ev['name'].unique()})
    ev.loc[(ev['kind'] == 'chemo') & (ev['drug'] == ''), 'kind'] = 'infusion'
    named = set(zip(ev.loc[ev['drug'] != '', 'pid'], ev.loc[ev['drug'] != '', 'd']))
    known = pd.Series([k in named for k in zip(ev['pid'], ev['d'])], index=ev.index, dtype=bool)
    ev = ev[(ev['kind'] != 'infusion') | ~known]
    return ev[['pid', 'd', 'kind', 'drug']].drop_duplicates().sort_values('d')


def _course(days, date, gap):
    """First day of the run of doses that leads up to `date`."""
    start = None
    for d in reversed([d for d in days if d <= date]):
        if start is not None and (start - d).days > gap:
            break
        start = d
    return start


def exam_columns(date, ev):
    """status, type, drugs, start, last dose for one exam. ev: this patient's clean_events rows."""
    kinds = {}
    for kind, g in ev.groupby('kind'):
        recent, near, gap = RULES[kind]
        days = sorted(g['d'].unique())
        past, future = [d for d in days if d <= date], [d for d in days if d > date]
        since = (date - past[-1]).days if past else None
        until = (future[0] - date).days if future else None
        if past and (since <= recent or (since <= near and until is not None and until <= near)):
            status = 'during'
        elif until is not None and until <= BEFORE:
            status = 'before'
        elif past:
            status = 'finished'
        else:
            continue
        kinds[kind] = (status, days, gap, past[-1] if past else None, future[0] if future else None)
    for status in ('during', 'before', 'finished'):
        k = {x: v for x, v in kinds.items() if v[0] == status}
        if not k:
            continue
        starts, lasts, drugs = [], [], set()
        for kind, (_, days, gap, last, nxt) in k.items():
            start = nxt if status == 'before' else _course(days, date, gap)
            end = start + pd.Timedelta(days=30) if status == 'before' else last
            starts.append(start)
            if status != 'before':
                lasts.append(last)
            g = ev[(ev['kind'] == kind) & (ev['d'] >= start) & (ev['d'] <= end)]
            drugs |= set(g['drug']) - {''}
        return [status, ', '.join(sorted(k)), ', '.join(sorted(drugs)) or None, min(starts), max(lasts) if lasts else None]
    return [NONE, None, None, None, None]


def treatment_columns(exams, ev, surgeries):
    """exams: pid, date, side. ev: clean_events. surgeries: pid, date, side. Returns COLUMNS, same index as exams."""
    ev_by, sx_by = dict(tuple(ev.groupby('pid'))), dict(tuple(surgeries.groupby('pid')))
    empty, out = ev.iloc[:0], []
    for r in exams.itertuples():
        row = exam_columns(r.date, ev_by.get(r.pid, empty))
        s = sx_by.get(r.pid)
        s = [] if s is None else s.loc[s['side'] == r.side, 'date']
        row += [max((d for d in s if d < r.date), default=None), min((d for d in s if d >= r.date), default=None)]
        out.append(row)
    return pd.DataFrame(out, columns=COLUMNS, index=exams.index)
