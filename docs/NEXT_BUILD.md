# Next database update

Open ideas and the log of edits: `CHANGE_NOTES.md`.

Plan agreed with Tristan 2026-12-22: extend the current database (`cadbusi_2026_12_23.db`), do not rebuild. Download and process only
the DICOMs of new exams. Pathology and label rules stay as they are.

| # | Change | Status |
|---|---|---|
| 1 | Exams without a diagnosis are `has_malignant = -1`, not 0 | In code for new exams; existing rows corrected in `cadbusi_2026_12_23.db` |
| 2 | Axilla images that were never tagged: borrow the annotation box from the exam's other frames | In code, tested; existing images: repaired in `cadbusi_2026_12_23.db` |
| 3 | `--existing-db` recognises two-sided exams | In code, tested |
| 4 | The merge can refresh labels, two-sided exams included | In code, tested; **off by default**, it only reports what would change |
| 5 | GCP database job: `--existing-db` option, no 3-hour limit | In code; dry run only |
| 6 | Continue after a spot restart instead of starting over | Proposed |

Tests: `python -m pytest tests`. Changes 1 to 5 have not run in a full database build yet.

## Steps

1. Query **all text** again, not only new exams. An exam's label depends on what happened later (follow-up, pathology), so older exams
   gain labels and new exams need the patient's history. The full pull on 2026-12-09 took 2 hours and cost under $1.
2. Download only the new exams' DICOMs.
3. `python -m src.cloud.launch_database --run-id <run> --stage database --existing-db Databases/.../cadbusi_2026_12_23.db`
4. `python main.py --merge-db <new db> <copy of current db> --anon-data <run>/anon_data.csv`. This adds the new exams and writes
   `label_changes.csv` + `label_summary.txt` for the old ones without touching their labels. After review, run it again with
   `--apply-labels` to update them and correct 0 to -1.

Size: about 21,000 new exams (30,234 breast ultrasounds in Mayo's data for 2026, about 70% of which reach the database), about
210,000 images, about 60 GB. The existing 2.08 million images are about 590 GB and are not touched.

## Details

**1. Unknown stays unknown.** The rule is in `src/DB_processing/labels.py`. On the current data it changes exactly the 80,597 unlabelled
ultrasounds from 0 to -1. Exports must keep `exclude_unknown_label: true`.

**2. Untagged axilla.** `Images.area` comes from the text on the image. When the detector finds no annotation box, no text is read and the
area stays `unknown`. Production got the fix on 2026-12-09 (`ocr_features.py`); the database did not have it until now. In the current
database 15,943 images have no text, 10,205 of them in an exam where other frames do. Those can be repaired by re-reading only these
images (about 3 GB). How many are axilla is unknown until then. Also added: "xilla" and "armpit" now count as axilla (100 images,
fixable from the stored text without reading any image).

**3 and 4. Two-sided exams** are stored as `<acc>_L` / `<acc>_R`, while DICOM folders and the CSV use `<acc>`. Without the fix an update would
have reprocessed 31,555 exams (500,869 images) that are already in the database, and their labels would never have been refreshed.

**5. No time limit.** The job now asks for 7 days, the longest Vertex allows. The spend ledger counts that as $143 worst case; its cap is now
$500 (Tristan, 2026-12-22: well above $100).

**6. Spot restarts.** The new database is uploaded only at the end, so a reclaimed machine starts from zero.

## Treatment columns

`treatment_status`, `treatment_type`, `treatment_drugs`, `treatment_start`, `treatment_last_dose`, `cancer_surgery_before`, `cancer_surgery_after`
(rules in `src/DB_processing/treatment.py`). After an update, new patients have them empty. Then:

1. `python -m src.cloud.launch_treatment_lookup --db <db> [--submit]` (about 15 minutes, about $1) and download the results.
2. `python -m src.DB_processing.add_treatment --db <db> --records <folder> --pathology <pathology.csv> --out <new db>`

## How a side gets its label

From pathology. Each lettered part of a report is assigned LEFT or RIGHT from its own wording; parts naming both or neither are not
used for two-sided exams. Two-sided exams are labelled per side. In the May pull, 17,865 two-sided ultrasounds since 2018: both sides
labelled 7,633, one side 2,822, none 7,410. Of the 2,822 unlabelled sides, 2,527 have no pathology on that side within 240 days (not
biopsied). The other 295 do: 249 benign, left out because the exam's single BI-RADS is 4C, 5 or 6 (that rating belongs to the other
breast), and 46 malignant.
