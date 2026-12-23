import pandas as pd

from src.DB_processing import treatment as t

D = pd.Timestamp
EV = t.clean_events(pd.DataFrame([
    ('1', '2022-01-10', 'chemo', 'PACLitaxeL 138 mg IVPB'), ('1', '2022-01-10', 'chemo', '96413 ADMINISTRATION OF CHEMOTHERAPY INTO VEIN'),
    ('1', '2022-01-31', 'chemo', 'DOXORUBIC HCL 10 MG VL CHEMO'), ('1', '2022-03-01', 'chemo', '96413 ADMINISTRATION'),
    ('1', '2022-09-01', 'endocrine', 'letrozole (Femara) 2.5 mg tablet')], columns=['pid', 'd', 'kind', 'name']))


def test_visit_code_is_dropped_only_when_the_drug_is_known():
    assert EV['kind'].tolist() == ['chemo', 'chemo', 'infusion', 'endocrine']


def test_status_over_time():
    f = lambda day: t.exam_columns(D(day), EV)
    assert f('2021-11-01')[0] == 'before' and f('2021-11-01')[3] == D('2022-01-10') and f('2021-11-01')[4] is None
    assert f('2021-06-01') == [t.NONE, None, None, None, None]
    assert f('2022-02-05') == ['during', 'chemo', 'doxorubicin, paclitaxel', D('2022-01-10'), D('2022-01-31')]
    assert f('2022-05-01')[:2] == ['finished', 'chemo, infusion']
    assert f('2022-12-01')[:3] == ['during', 'endocrine', 'letrozole']


def test_surgery_is_matched_to_the_breast():
    ex = pd.DataFrame({'pid': ['1', '1', '2'], 'date': D('2022-05-01'), 'side': ['LEFT', 'RIGHT', 'LEFT']})
    sx = pd.DataFrame({'pid': ['1', '1'], 'date': [D('2022-06-01'), D('2020-01-01')], 'side': ['LEFT', 'LEFT']})
    c = t.treatment_columns(ex, EV, sx)
    assert pd.isna(c.loc[1, 'cancer_surgery_before'])
    assert c.loc[0, 'cancer_surgery_before'] == D('2020-01-01') and c.loc[0, 'cancer_surgery_after'] == D('2022-06-01')
    assert c.loc[2, 'treatment_status'] == t.NONE
