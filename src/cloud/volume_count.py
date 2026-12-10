"""Monthly volume of breast ultrasound exams / patients in the Mayo data lake. Aggregate counts only, no identifiers.

Runs inside the Mayo perimeter (Vertex job as the Workbench SA: src/cloud/launch_volume_count.py). Standard library only.
Exam definition = the pipeline's radiology query (src/data_ingest/query.py): FACT_RADIOLOGY rows whose test name and
ImagingStudy description contain BREAST, female (birth sex not M), with an ultrasound series (modality US).
The date predicate is passed in by the launcher from src/irb.py (bq_date_filter), so nothing outside the IRB window is read.

Output (stdout -> volume_count.txt):
  monthly   month, exams, patients, new_patients (no breast-US exam earlier in the window)
  totals    per period: exams, patients, new_patients
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from order_reason_check import query, token  # noqa: E402   (uploaded next to this file)

DATE_PRED = os.environ["DATE_PRED"]          # e.g. DATE(r.RADIOLOGY_DTM) BETWEEN DATE('2018-01-01') AND DATE('2026-12-31')
FHIR = "ml-mps-adl-intfhr-phi-p-3b6e.phi_secondary_use_fhir_clinicnumber_us_p"
ETL = "ml-mps-adl-intudp-phi-p-d5cb.phi_udpwh_etl_us_p"

EXAMS = f"""
WITH pats AS (
  SELECT CLINIC_NUMBER, US_CORE_BIRTHSEX,
         ROW_NUMBER() OVER (PARTITION BY CLINIC_NUMBER ORDER BY CASE WHEN US_CORE_BIRTHSEX IS NOT NULL THEN 0 ELSE 1 END) rn
  FROM `{FHIR}.Patient`),
ex AS (
  SELECT DISTINCT r.ACCESSION_NBR AS acc, p.CLINIC_NUMBER AS pid, DATE(r.RADIOLOGY_DTM) AS d
  FROM `{ETL}.FACT_RADIOLOGY` r
  JOIN `{ETL}.DIM_PATIENT` dp ON dp.PATIENT_DK = r.PATIENT_DK
  JOIN pats p ON p.CLINIC_NUMBER = dp.PATIENT_CLINIC_NUMBER AND p.rn = 1 AND p.US_CORE_BIRTHSEX != 'M'
  JOIN `{ETL}.DIM_RADIOLOGY_TEST_NAME` t ON t.RADIOLOGY_TEST_NAME_DK = r.RADIOLOGY_TEST_NAME_DK
  JOIN `{FHIR}.ImagingStudy` s ON s.ACCESSION_IDENTIFIER_VALUE = r.ACCESSION_NBR
  JOIN `{FHIR}.ImagingStudySeries` ss ON ss.imaging_study_id = s.id
  WHERE t.RADIOLOGY_TEST_DESCRIPTION LIKE '%BREAST%' AND s.DESCRIPTION LIKE '%BREAST%'
    AND ss.SERIES_MODALITY_CODE = 'US' AND {DATE_PRED.replace('COL', 'r.RADIOLOGY_DTM')}),
e1 AS (SELECT acc, ANY_VALUE(pid) pid, MIN(d) d FROM ex GROUP BY acc),
first_seen AS (SELECT pid, MIN(d) d0 FROM e1 GROUP BY pid)
"""

MONTHLY = EXAMS + """
SELECT FORMAT_DATE('%Y-%m', e1.d) m, COUNT(DISTINCT e1.acc), COUNT(DISTINCT e1.pid),
       COUNT(DISTINCT IF(f.d0 >= DATE_TRUNC(e1.d, MONTH), e1.pid, NULL))
FROM e1 JOIN first_seen f USING (pid) WHERE e1.d >= DATE('2023-01-01') GROUP BY m ORDER BY m"""

TOTALS = EXAMS + """
SELECT per, COUNT(DISTINCT acc), COUNT(DISTINCT pid), COUNT(DISTINCT IF(f.d0 >= lo, pid, NULL))
FROM (SELECT e1.*, p.per, p.lo FROM e1 JOIN UNNEST([
        STRUCT('2024' AS per, DATE('2024-01-01') AS lo, DATE('2024-12-31') AS hi),
        STRUCT('2025', DATE('2025-01-01'), DATE('2025-12-31')),
        STRUCT('2026 to date', DATE('2026-01-01'), DATE('2026-12-31')),
        STRUCT('2025-2026', DATE('2025-01-01'), DATE('2026-12-31'))]) p ON e1.d BETWEEN p.lo AND p.hi) x
JOIN first_seen f USING (pid) GROUP BY per ORDER BY per"""


def main():
    H = {"Authorization": f"Bearer {token()}"}
    print("date predicate:", DATE_PRED)
    print("\n== monthly (2023-01 on): month, exams, patients, new_patients")
    for r in query(MONTHLY, H, max_wait_s=1200):
        print(",".join(map(str, r)))
    print("\n== totals: period, exams, patients, new_patients (first breast-US exam in the window falls in the period)")
    for r in query(TOTALS, H, max_wait_s=1200):
        print(",".join(map(str, r)))
    mx = query(EXAMS + "SELECT MAX(d) FROM e1", H)
    print("\nlatest exam date in the lake:", json.dumps(mx))


if __name__ == "__main__":
    main()
