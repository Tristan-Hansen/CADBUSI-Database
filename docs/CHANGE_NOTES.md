# Database change notes

Running notes on database problems, ideas and edits. Add new entries here. The plan for the next update is in `NEXT_BUILD.md`.

## Open ideas (nothing changed yet)

| # | Noted | Idea | Size | Where |
|---|---|---|---|---|
| 1 | 2026-12-22 | **Breasts with their own pathology but no label.** In two-sided ultrasounds, one breast is labelled and the other is not, although it has pathology within 240 days | 295 breasts (249 benign, 46 malignant), May 2026 pull, exams since 2018 | `check_from_next_diagnosis` in `src/data_ingest/classification.py` |
| 2 | 2026-12-22 | **BI-RADS 6 exams with no cancer pathology** stay unknown. Usually diagnosed outside Mayo. Decided 2026-12-22: leave the rule as it is | 1,334 ultrasounds since 2018 | `check_malignant_from_biopsy`, same file |
| 3 | 2026-12-20 | **Treatment status** (chemotherapy, endocrine therapy, after surgery) read from the report text, for sorting training data | Treatment mentioned in 79% of 38 exams known to be during treatment | new column; plan in `HANDOFF_TREATMENT_COLUMN.md` |
| 4 | 2026-12-22 | **Protect long GCP database runs from restarts.** Jobs run on spot machines, which Google can take back; the job then starts over. Simplest: run the big update on a regular (non-spot) machine, no pipeline change. Later: save after each step. Decided 2026-12-22: not now, restarting is acceptable | runs of a day or more | `src/cloud/jobs.py` (spot only today) |
| 5 | 2026-12-22 | **Temporary image copy on the job's disk**, so each image is downloaded once instead of about 7 times. Speed only | about 60 GB for the next update | `tools/storage_adapter.py` |
| 6 | 2026-12-22 | **Clean up the pipeline code** so it is easier to scale. Old, handwritten, many edge cases: write tests for the current behaviour first, then change small pieces. After the data fixes | whole pipeline | `main.py`, `src/` |
| 7 | 2026-12-23 | **`has_benign` is inconsistent for exams without a diagnosis**: some are −1, some 0. Give it the same rule as `has_malignant` | 80,597 ultrasounds: 23,010 are −1, 57,587 are 0 | `src/DB_processing/labels.py`, `split_bilateral.py` |

**More on 1.** The exam has one BI-RADS for both breasts, and the rule uses it for each breast. A benign biopsy is only used when that
BI-RADS is 1 to 4B. So when the exam is rated 4C, 5 or 6 because of one breast, a benign biopsy of the other breast is ignored (249).
The 46 malignant ones are on exams rated 1 to 4A (11 of them BI-RADS 4) where the other breast was labelled benign; a malignant result
needs BI-RADS 4 or higher and a biopsy exam on record. Possible fix: on two-sided exams, let each breast's own pathology decide.

## Log

**2026-12-22** (code only, not run on real data, not committed)
- No diagnosis is stored as `has_malignant = -1` instead of 0. The write step had been turning -1 into 0 (80,597 ultrasounds).
- Images with no annotation box borrow the box position from the exam's other images, so untagged axilla images get read. Production had
  this since 2026-12-09. "Armpit" and "xilla" count as axilla.
- `--existing-db` recognises two-sided exams (it would have reprocessed 500,869 images).
- `--merge-db` leaves existing labels alone and reports what would change; `--apply-labels` updates them.
- GCP database job: `--existing-db` option, 7-day limit instead of 3 hours, spending cap $500 instead of $100.
- Tests in `tests/`. Two report-only jobs started on the current database: label comparison and axilla re-read (`src/cloud/launch_cleanup.py`).

**2026-12-22, label comparison** (`Databases/runs/cleanup_labels_20261222/`; December query vs current database, nothing applied)
- 177,139 breast sides are in both; 7,839 labels differ (4.4%). 7,121 unknown -> benign and 19 unknown -> malignant (more follow-up,
  mostly 2024-2025 exams); 569 benign -> unknown (508 were "assumed benign" for BI-RADS 1-2, 60 for BI-RADS 3); 68 malignant -> unknown;
  55 malignant -> benign; 7 benign -> malignant.
- Malignant -> unknown: 56 of 68 are BI-RADS 6. Likely cause (not confirmed): their cancer pathology is from before 2018, outside the
  query's date window. Do not apply these.
- Malignant -> benign: 50 of 55 go from malignant to benign pathology. Pathology in the database could be matched for 19; 17 of those have
  no cancer in it, only benign results, atypia or LCIS (LCIS counts as benign since commit 9cb2814, 2026-05-14). 2 have invasive cancer: read them.
- 30,646 sides are only in the query: 3,419 malignant, 8,480 benign, 18,747 unknown.
- Agreed with Tristan 2026-12-22, for when labels are applied: malignant never becomes unknown; read the 55 malignant -> benign and the 7
  benign -> malignant first; take the rest. `--apply-labels` does not do this yet: it would apply every change.

**2026-12-22, axilla re-read** (`Databases/runs/cleanup_axilla_20261222/`; nothing applied)
- 10,052 of the 10,205 images without text were read (153 not in the bucket). Text found on 4,713; 648 images from 350 exams are axilla,
  1,823 name the breast. The other 5,339 still read nothing.
- Check on 1,000 images with known text, read without their own box: 490 of 500 axilla images found again, 1 of 500 others wrongly called axilla.
- Some of the new text is scanner settings, not the annotation ("ao% 100"). Take only fields that parse, not every text.

**2026-12-23**
- Full list of planned changes made with `src/DB_processing/planned_changes.py`; shown on `docs/database_changes.html` (built by
  `docs/build_change_page.py`). Not applied.
- From the re-read, 2,560 images are used: those whose text names an area, or a side and a clock position. 43 new values that disagree
  with a stored one are not used.
- Draft copy with the 106,805 `ready` changes, for Tristan to review: `D:\DATA\CADBUSI\db_cleanup\review\cadbusi_2026_12_22_draft.db`
  (local only, not in the bucket). `src/DB_processing/apply_changes.py` made it from `cadbusi_2026_12_9.db` and then compared every row of
  all 8 tables: the differences are exactly the list. Every changed row, old and new side by side: `changes.db` in the same folder.
- `has_malignant` 0 -> -1 (74,026): 73,457 never had a diagnosis; 569 had an assumed-benign label that is withdrawn. After the change every
  ultrasound with 0 has a benign diagnosis. 3,677 of the 73,457 are BI-RADS 4C, 5 or 6; 22,299 are dated before 2018 (outside the IRB window).
- 5,569 of the new benign labels are "assumed benign" for BI-RADS 1-2. The rule needs 6 months of follow-up (the 24-month check is commented
  out in `check_assumed_benign`); about 4,300 of them are 2025 or later exams, so they have less than 24 months.
- **Treatment (idea 3): Mayo's database does record it with dates.** Totals only, `Databases/runs/treatment_scout_20261222/`; code `src/cloud/treatment_scout.py`.
  Best tables, all in `phi_udpwh_etl_us_p`: `FACT_TREATMENT_PLAN` (plan name, start, status, reason stopped), `FACT_TREATMENT_DETAIL` (date and status of
  each treatment day, cycle, drug), `FACT_PROCEDURES` (chemotherapy and radiation given, by code). The two treatment tables are not counted for our patients yet.
  Chemotherapy given: 10,899 of our patients; 6,758 breast ultrasounds of 3,704 patients within 45 days after it (any cancer; includes hormone injections).
  Insurance claims are left out (Tristan).
- **Treatment columns, draft** (`src/DB_processing/treatment.py`, 7 columns, tests; `treatment_breast` dropped by Tristan 2026-12-23: worked out by us, not a Mayo field). Replaces the text-parsing design in `HANDOFF_TREATMENT_COLUMN.md`, which was never
  built. Not in the query or a database yet; Tristan reviews 100 examples first (`D:\DATA\CADBUSI\db_cleanup\treatment\treatment_examples.html`, local only).
  Check against known cases (`Databases/runs/treatment_validate_20261222/`): of 47 exams that pathology proves were after treatment started, the records find 41 (87%),
  the report text 31 (66%). Control: 1% of BI-RADS 1-2 exams of patients without a malignant label. BI-RADS 6 with chemo wording: a drug dose within a year before
  in 64% (Arizona 84%, Rochester 57%). Missing means "none recorded", often treated elsewhere.
  Still to do: count treatment days with status GIVEN EXTERNALLY as given (232 patients at most).
- **The surgery query misses mastectomies**: it only takes procedure names with "BREAST" (52 of 47,756 rows name a mastectomy). `prior_intervention` is affected too.
  Fix in `get_surgery_data` before the full pull. For the examples, surgery dates also come from pathology.
- **-1 was lost by accident in April 2026.** 84,993 rows had `has_malignant` = -1 in the 2026_3_4 to 2026_4_16 databases, none from 2026_4_20 on. A random 400 of them
  all became 0 while `has_benign` stayed -1. Likely cause: data selection saves only `has_malignant`, through a save step that treats it as yes/no
  (added in d267ff8). Fixed in the working copy, not committed. Tristan agreed to the 74,026 changes to -1 on 2026-12-23; nothing is to be committed yet.
- **Second draft with treatment columns**: `D:\DATA\CADBUSI\db_cleanup\review\cadbusi_2026_12_23_draft.db` = the 12_22 draft + the 7 treatment columns
  (`src/DB_processing/add_treatment.py`); every other value checked identical. Filled for 27,043 breast exams of patients with cancer. 150,430 ultrasound rows since 2018 are
  empty = not looked up (the test job only asked for cancer patients). `tools/treatment_examples_page.py` writes "none recorded" for those too: always use
  `patients_looked_up.csv` with it. The full query must ask for all patients.
- **Mastectomies**: `get_surgery_data` now also takes MASTECTOMY and LUMPECTOMY (not run yet). Fills `cancer_surgery_before/after` and `prior_intervention`.
- **The 62 label switches**: review page `D:\DATA\CADBUSI\db_cleanup\label_review\label_review.html` (`tools/label_review_page.py`, local only). Nothing applied.
  50 of the 55 malignant -> benign come from our own rule changes in May 2026 (LCIS 24; phyllodes, "no residual" and others 26): the same May pull gives malignant with the older rules.
  In 12 of the 55 the breast had cancer that was treated and gone at surgery: keep malignant.
- **Same problem in labels already stored (not changed)**: "none left after treatment" counts as benign. `check_pathology_override` lets the 2nd result replace the 1st: 163 breast
  rows since 2018 are benign although the 1st result is malignant. Another 41 are benign from pathology that describes a treated tumor. Lists in the `label_review` folder. Candidates, not all read.
- **Decided by Tristan 2026-12-23**: labels of exams with treated cancer stay as they are (the 163 + 41 rows are not changed; the 12 switches stay malignant).
  Exams before 2018 stay in the database but are not used in training: filter by date. Treatment lookup for all existing patients: go ahead once the cost is approved
  (`src/cloud/launch_treatment_lookup.py`, not submitted yet; first a test with 200 patients).
- **One-off scripts moved out of the repo** to `D:\DATA\CADBUSI\db_cleanup\old_code` (never committed): treatment scouting and validation, axilla re-read and label
  comparison jobs, planned changes, the example and review pages, the old handoffs. Kept: `apply_changes.py`, `add_treatment.py`, `treatment_lookup.py` and tests of code still in use.
- **The 62 switches**: Tristan agreed with the suggestions. 48 get the new label; 12 stay malignant (treated cancer); 2 unsure ones keep the old label.
- **`cadbusi_2026_12_23.db` uploaded** next to the other databases, with an entry in `db_changelog.json`. = `cadbusi_2026_12_9.db` + the ready changes + the 48 switches + 7 treatment
  columns for 177,469 ultrasound rows since 2018 (lookup of all 88,208 patients). Compared value by value: exactly the listed changes.
- **Bucket databases renamed** with two-digit months and days (`cadbusi_2026_12_9.db` -> `cadbusi_2026_12_09.db`). The labeling app and BUS_framework were switched to `cadbusi_2026_05_18.db`. Local copies keep the old names.

**2026-12-26**

- **Faster build**: later steps read images from the machine's disk instead of downloading them again (613,417 downloads -> 0 for 10,000 exams), and
  per-image GPU work runs in processes. Compared with the old code on 10,000 exams: identical (painted-out calipers: 1 grey level).
- **Text boxes**: images are always padded to a square, as in training. Before, the box depended on the other images in the batch. 2.7% of texts change.
- **Leading zeros**: encrypted patient IDs were read back as numbers and lost a leading zero, and decryption dropped it too. Fixed for new builds.
  `cadbusi_2026_12_26.db` = `cadbusi_2026_12_23.db` with 234 exams and 8,866 pathology rows corrected.
