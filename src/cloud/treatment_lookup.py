"""Treatment and breast surgery records of every patient on a list. Only reads Mayo's tables.

Runs inside the Mayo perimeter (src/cloud/launch_treatment_lookup.py). The list holds encrypted patient IDs, as in the database, and the
output has the same encrypted IDs. Every query is limited to the IRB window (src/irb.py). Insurance claims are not used.
Out: treatment_events.csv (drugs and radiation given), surgeries.csv (breast surgeries), patients_looked_up.csv
"""
import argparse
import os
import pickle

import pandas as pd

from src.irb import assert_in_irb_window, bq_date_filter

ETL = "ml-mps-adl-intudp-phi-p-d5cb.phi_udpwh_etl_us_p"
FHIR = "ml-mps-adl-intfhr-phi-p-3b6e.phi_secondary_use_fhir_clinicnumber_us_p"
ENDO = "TAMOXIFEN|LETROZOLE|ANASTROZOLE|EXEMESTANE|FULVESTRANT|GOSERELIN|LEUPROLIDE|TOREMIFENE"
TARGETED = ("TRASTUZUMAB|PERTUZUMAB|PEMBROLIZUMAB|ATEZOLIZUMAB|SACITUZUMAB|LAPATINIB|NERATINIB|TUCATINIB|PALBOCICLIB|RIBOCICLIB|"
            "ABEMACICLIB|OLAPARIB|EVEROLIMUS|BEVACIZUMAB")
CHEMO = ("PACLITAXEL|DOCETAXEL|DOXORUBICIN|EPIRUBICIN|CYCLOPHOSPHAMIDE|CARBOPLATIN|CISPLATIN|CAPECITABINE|GEMCITABINE|ERIBULIN|"
         "VINORELBINE|FLUOROURACIL|METHOTREXATE|IXABEPILONE")
GIVEN = ("COMPLET", "GIVEN EXTERNALLY", "STARTED")                         # status of a treatment day that took place


class BQ:
    def __init__(self, pids, max_query_gb, max_total_gb):
        from google.cloud import bigquery
        self.bq, self.client = bigquery, bigquery.Client()
        self.pids, self.max_q, self.left = sorted(pids), max_query_gb, max_total_gb

    def __call__(self, sql, name):
        par = [self.bq.ArrayQueryParameter("pids", "STRING", self.pids)] if "@pids" in sql else []
        dry = self.client.query(sql, job_config=self.bq.QueryJobConfig(query_parameters=par, dry_run=True, use_query_cache=False))
        gb = dry.total_bytes_processed / 1e9
        print(f"[{name}] reads {gb:,.1f} GB")
        if gb > min(self.max_q, self.left):
            raise RuntimeError(f"{name}: {gb:,.0f} GB is over the limit")
        self.left -= gb
        return self.client.query(sql, job_config=self.bq.QueryJobConfig(query_parameters=par)).to_dataframe(create_bqstorage_client=False)


def klass(col):
    c = f"UPPER({col})"
    return (f"CASE WHEN REGEXP_CONTAINS({c}, r'{TARGETED}') THEN 'targeted' WHEN REGEXP_CONTAINS({c}, r'{ENDO}') THEN 'endocrine' "
            f"WHEN REGEXP_CONTAINS({c}, r'{CHEMO}') THEN 'chemo' ELSE 'other' END")


OURS = f"""WITH pt AS (SELECT DISTINCT PATIENT_DK, CAST(PATIENT_CLINIC_NUMBER AS STRING) pid FROM `{ETL}.DIM_PATIENT`
  WHERE CAST(PATIENT_CLINIC_NUMBER AS STRING) IN UNNEST(@pids))"""
SQL = {
    "detail": f"""{OURS} SELECT DISTINCT pt.pid, DATE(t.TREATMENT_DTM) d, UPPER(t.TREATMENT_DAY_STATUS) status, {klass('t.ORDER_DISPLAY_NAME')} kind,
  IF({klass('t.ORDER_DISPLAY_NAME')} = 'other', NULL, t.ORDER_DISPLAY_NAME) name, t.TREATMENT_CYCLE_NUM cycle
FROM `{ETL}.FACT_TREATMENT_DETAIL` t JOIN pt USING (PATIENT_DK) WHERE {bq_date_filter('t.TREATMENT_DTM')}""",
    "proc": f"""{OURS}, f AS (SELECT pt.pid, DATE(t.PROCEDURE_DTM) d, UPPER(TRIM(c.PROCEDURE_CODE)) code, UPPER(c.PROCEDURE_DESCRIPTION) txt
  FROM `{ETL}.FACT_PROCEDURES` t JOIN pt USING (PATIENT_DK) JOIN `{ETL}.DIM_PROCEDURE_CODE` c ON c.PROCEDURE_CODE_DK = t.PROCEDURE_CODE_DK
  WHERE {bq_date_filter('t.PROCEDURE_DTM')})
SELECT DISTINCT pid, d, 'GIVEN' status, CASE WHEN REGEXP_CONTAINS(code, r'^(J9|Q)') THEN {klass('txt')}
  WHEN REGEXP_CONTAINS(code, r'^96(401|409|41[0-7])$') THEN 'chemo' ELSE 'radiation' END kind, txt name FROM f
WHERE REGEXP_CONTAINS(code, r'^96(401|409|41[0-7])$') OR (REGEXP_CONTAINS(code, r'^(J9|Q)') AND REGEXP_CONTAINS(txt, r'{TARGETED}|{ENDO}|{CHEMO}'))
  OR REGEXP_CONTAINS(code, r'^(77(38[5-7]|4(0[1-9]|1[0-2]))|775(2[0-5])|G60(0[3-9]|1[0-6]))$')""",
    "rx": f"""SELECT DISTINCT CAST(clinic_number AS STRING) pid, authored_on_date d, UPPER(status) status, 'endocrine' kind, med_codeable_concept_text name
FROM `{FHIR}.MedicationRequest` WHERE CAST(clinic_number AS STRING) IN UNNEST(@pids) AND {bq_date_filter('authored_on_date')}
  AND REGEXP_CONTAINS(UPPER(CONCAT(IFNULL(med_codeable_concept_text, ''), ' ', IFNULL(med_codeable_concept_coding_display, ''))), r'{ENDO}')""",
}
SURGERY = f"""{OURS} SELECT DISTINCT pt.pid, DATE(c.SURGICAL_CASE_DTM) d, UPPER(s.SURGICAL_PROCEDURE_DESCRIPTION) proc,
  p.SURGICAL_PROCEDURE_BILATERAL_CODE side
FROM `{ETL}.FACT_SURGICAL_CASE` c JOIN pt USING (PATIENT_DK)
JOIN `{ETL}.FACT_SURGICAL_CASE_PROCEDURE` p ON p.SURGICAL_CASE_FPK = c.SURGICAL_CASE_FPK
JOIN `{ETL}.DIM_SURGICAL_PROCEDURE` s ON s.SURGICAL_PROCEDURE_DK = p.SURGICAL_PROCEDURE_DK
WHERE {bq_date_filter('c.SURGICAL_CASE_DTM')}
  AND REGEXP_CONTAINS(UPPER(s.SURGICAL_PROCEDURE_DESCRIPTION), r'BREAST|MASTECTOMY|LUMPECTOMY')"""


def decrypt(key, enc):
    """Clinic number of an encrypted ID; None if it does not encrypt back to the same ID. decrypt_single_id drops leading zeros."""
    import pyffx
    from src.encrypt_keys import encrypt_single_id
    if not enc.isdigit():
        return None
    raw = str(pyffx.Integer(key, len(enc)).decrypt(int(enc)))
    return raw if encrypt_single_id(key, raw) == enc else None


def given(d, name):
    s = d["status"].fillna("")
    if name == "detail":
        return s.str.startswith(GIVEN)
    return ~s.str.contains("CANCEL|ERROR|DRAFT") if name == "rx" else pd.Series(True, index=d.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only this many patients (small test)")
    ap.add_argument("--max-query-gb", type=float, default=80)
    ap.add_argument("--max-total-gb", type=float, default=160)
    a = ap.parse_args()
    with open(a.key, "rb") as f:
        key = pickle.load(f)
    enc = sorted(set(pd.read_csv(a.patients, dtype=str)["pid"]))
    if a.limit:
        enc = sorted(pd.Series(enc).sample(min(a.limit, len(enc)), random_state=0))
    ids = {decrypt(key, x): x for x in enc}
    bad = len(enc) - len(set(ids) - {None})
    ids.pop(None, None)
    print(f"{len(enc):,} patients on the list, {bad} could not be decrypted")
    q, got = BQ(ids, a.max_query_gb, a.max_total_gb), []
    for name, sql in {**SQL, "surgery": SURGERY}.items():                  # one failure stops the job: an incomplete lookup looks like "none"
        d = q(sql, name)
        d["d"] = pd.to_datetime(d["d"])
        if len(d):
            assert_in_irb_window(d["d"], name)
        print(f"[{name}] {len(d):,} rows, {d['pid'].nunique():,} patients")
        if name == "surgery":
            sx = d
        else:
            got.append(d[given(d, name) & (d["kind"] != "other")].assign(source=name))
    ev = pd.concat(got, ignore_index=True)
    n = ev.groupby(["source", "kind"])["pid"].agg(["size", "nunique"])
    print(n[n["nunique"] >= 11].to_string())
    new = sx[~sx["proc"].str.contains("BREAST")]
    n = new.groupby("proc")["pid"].agg(["size", "nunique"]).sort_values("size", ascending=False)
    print(f"surgeries without BREAST in the name: {len(new):,} of {len(sx):,} rows; names with 11 or more patients:\n"
          + n[n["nunique"] >= 11].to_string())
    os.makedirs(a.out, exist_ok=True)
    for name, d in (("treatment_events", ev), ("surgeries", sx.rename(columns={"d": "date"}))):
        d.assign(pid=d["pid"].map(ids)).drop_duplicates().to_csv(f"{a.out}/{name}.csv", index=False)
    pd.Series(sorted(ids.values()), name="pid").to_csv(f"{a.out}/patients_looked_up.csv", index=False)


if __name__ == "__main__":
    main()
