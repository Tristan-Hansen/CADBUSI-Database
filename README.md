# CADBUSI-Database

SQLite database manager that is designed to process breast ultrasound data from Mayo Clinic and store it in a structured format, making it easy to anonymize, manipulate, label, analyze, and prepare for ML research.

## IRB scope (read before pulling any data)

All data in this repo falls under IRB protocol **#21-003545**, which approves records dated
**2018-01-01 through 2026-12-31** (inclusive). The end date was 2024-12-31 until a modification,
approved by expedited review on 2026-11-17, extended the date range of review through December 31, 2026
(start date unchanged). Before that approval an earlier build pulled exams dated 2025 and later, which
led to a reportable deviation.

- The window is defined in one place, `src/irb.py`. The `--query` BigQuery pulls (radiology,
  pathology, surgery) filter on it, and the run hard-fails if any radiology exam falls outside it.
- Do not pull new data scope (wider dates, new cohorts, new data elements) without PI approval
  via a further modification.
- Older databases (e.g. `cadbusi_2026_7_16.db`) may still contain out-of-window exams. Filter them
  before using them for anything new.

## Setup

- Create a GCP AI Factory instance with a T4 GPU
- Clone repository: `git clone https://github.com/Poofy1/CADBUSI-Database.git`
- Go into dir: `cd CADBUSI-Database`
- Install requirements: `pip install -r requirements.txt`
- Review `./config.py` (committed, shared) and add `./labelbox-credentials.env` if you use the Labelbox scripts (see Configuration)
- Obtain certificate `./src/dicom_downloader/CertEmulationCA.crt`
- Obtain Hugging Face credentials `./hf-credentials.env` (see below)
- Obtain user privileges: `gcloud auth application-default login --no-launch-browser`

## Hugging Face credentials

Model weights live in a private Hugging Face repo (`poofy38/CADBUSI`) and are
downloaded on first use into `src/ML_processing/models/`. The read token comes
from a gitignored `KEY=value` file at the repo root:

```bash
gsutil cp gs://shared-aif-bucket-87d1/Keys/hf-credentials.env .
```

`HF_TOKEN` set in the environment works too and always wins over the file.
Don't quote the value. Without it, the first weight download fails with an
explicit message rather than a bare HTTP error.

[src/credentials.py](src/credentials.py) is shared verbatim with
CADBUSI-Production — stdlib only, no local imports. Keep the copies identical
rather than editing one in place.

## Configuration

`./config.py` is committed and is the single shared configuration (project, Cloud Run, bucket,
`DATABASE_DIR`, etc.). Keep it identical on every machine: change it in git, not by hand on one box.

It holds no secrets. The Labelbox API key lives in a gitignored `labelbox-credentials.env` at the
repo root (same `KEY=value` format as `hf-credentials.env`, no quotes). The GCS copy is the
source of truth:

```bash
gsutil cp gs://shared-aif-bucket-87d1/Keys/labelbox-credentials.env .
```

A `LABELBOX_API_KEY` environment variable overrides the file. Only the `labeling/labelbox_api/`
scripts need it; the main pipeline runs without it.

## Usage
The pipeline is operated through a single command-line interface in main.py, which provides several functions. For general purpose, you should perform these commands in this order: 

```
python main.py --query [optional: --limit=N]
python main.py --deploy
python main.py --cleanup
python main.py --database [optional: --existing-db path/to/old_cadbusi.db]
python main.py --merge-db <src.db> <dest.db>   # manual merge after an incremental --database run
```



### Querying Data

To query breast imaging data:
`python main.py --query [optional: --limit=N]`

This will:
1. Run a query to retrieve breast imaging records
2. Filter and clean the radiology and pathology data
3. Create a final dataset for processing
4. Save results to `query_data/endpoint_data.csv`

Example with a limit:`python main.py --query --limit=100`

#### Query Diagram `--query [optional: limit=N]`
![CADBUSI Query](/demo/CADBUSI_Query.png)

### Querying Mayo data without the VPN (Vertex job inside the perimeter)

Mayo's BigQuery PHI datasets sit behind VPC Service Controls: from a laptop outside the Mayo network every query
fails with "VPC Service Controls: Request is prohibited by organization's policy". Do not try to get around it. Instead,
run the query as a **Vertex AI custom job** in `aif-usr-p-rad-brstai-87d1` (us-central1). The job runs inside the
perimeter, so BigQuery and GCS are reachable directly. Your machine only calls the Vertex REST API with Application
Default Credentials (`gcloud auth application-default login`): it submits the job, polls it and reads the output file
from the bucket. No Workbench VM and no custom image are needed. Verified 2026-11-13 (`launch_order_check.py`).

What makes it work (all handled by `src/cloud/jobs.py` `spec()` / `submit()`):

1. **Run as the Workbench service account:** `service_account=CONFIG["env"]["service_account_identity"]`. The default
   Vertex identity gets 403 on the PHI datasets.
2. **Set `GOOGLE_CLOUD_PROJECT=aif-usr-p-rad-brstai-87d1` in the job** (`spec()` does this). Otherwise BigQuery
   bills the Vertex tenant project (`...-tp`) and fails with "no bigquery.jobs.create permission".
3. **No internet in the job.** Workers can't reach PyPI, Hugging Face or GitHub, only Google APIs.
   - Use only the standard library plus what the image ships (`google-auth` is there; `order_reason_check.py` calls
     the BigQuery REST API with urllib), or a prebuilt cp310 wheelhouse in `Databases/runs/_shared/` installed with
     `pip install --no-index --find-links` (`launch_query.py`).
   - Model weights come from `gs://shared-aif-bucket-87d1/pretrained_weights/`.
4. **Use stock Google images:** `jobs.PY310_CPU_IMAGE` (`pytorch-xla.2-3.py310`) on `n2-standard-8` for CPU work.
   Vertex rejects GPU images on CPU machines; GPU jobs use `pytorch-gpu.2-3.py310` on a T4.
5. **Code in, results out through GCS.** Upload the script or a code tarball to `Databases/runs/<run_id>/_job/`. A bash
   boot script (`command: ["/bin/bash", "-c"]`) copies it in with `gsutil` and copies outputs back to
   `Databases/runs/<run_id>/` before it exits, since the job's disk is deleted afterwards.
   - The boot disk must be at least 100 GB, or Vertex rejects the job with HTTP 400.
6. **Cost controls:** spot only, a timeout, and the spend ledger with its budget gate (`src/cloud/ledger.py`).
   - A small query job costs a few cents and takes about 2 minutes to start.

Rules still apply:
- Show the dry run (worst-case cost) and get the user's OK before every submit.
- Every query filters to the IRB window (`src/irb.py`, `bq_date_filter()`).
- Read only the columns you need, never identifiers you don't need.
- Results stay in the Mayo bucket or on approved machines.

```bash
python -m src.cloud.launch_order_check --sample 3                  # dry run: prints the plan and worst-case cost
python -m src.cloud.launch_order_check --sample 3 --submit         # one small read-only scouting job
python -m src.cloud.vertex_api get <job_id>                        # state; logs: python -m src.cloud.vertex_api logs <job_id>
gsutil cp gs://shared-aif-bucket-87d1/Databases/runs/<run_id>/order_check.txt .
```

To write a new one-off query job, copy `src/cloud/launch_order_check.py` (a single script, stdlib only, one output
file). For the full pipeline pull, see `src/cloud/launch_query.py` (repo tarball + wheelhouse).

### Downloading DICOM Files

The tool offers Cloud Run deployment for efficient DICOM downloads. Dicoms will appear in specified GCP bucket storage:
```
# Deploy the FastAPI service to Cloud Run and start dicom data download (REQUIRED)
python main.py --deploy

# Resend the download requests to the pre-deployed service (OPTIONAL)
python main.py --rerun 

# Clean up Cloud Run resources when finished (REQUIRED)
python main.py --cleanup
```

IMPORTANT: After `python main.py --deploy` finishes execution, that does not mean the data transfer is complete. The download requests have been sent to Cloud Run. Check the bucket storage to see when population is finished. Only then should you run `python main.py --cleanup`

### Processing DICOM Files

To process the downloaded DICOM files into a complete database:

`python main.py --database [optional: --skip-inpaint]`

This will:
1. Generate encryption keys for safely anonymizing patient IDs
2. Deidentify DICOM files from `CONFIG['storage']['download_path']`
3. Process image files in the specified output directory in the destination bucket
4. `[optional: --skip-inpaint]` will skip the caliper removal process

Example:

`python main.py --database`

### Incremental Processing

To parse only DICOMs that aren't already in a previous database, pass `--existing-db`:

`python main.py --database --existing-db path/to/old_cadbusi.db`

This will:
1. Open the provided DB read-only and collect every `(patient_id, accession_number)` pair in `StudyCases`.
2. Skip any DICOM whose pair is already present, so only new data is parsed.
3. Write a fresh `cadbusi.db` to `CONFIG["DATABASE_DIR"]/cadbusi.db` containing only the new cases.

The old DB is never modified. Use the same encryption key as the previous run — the DB stores encrypted IDs.

### Merging Databases

After verifying an incremental run, merge the new subset into the old DB:

`python main.py --merge-db path/to/new_subset.db path/to/old_cadbusi.db [--anon-data path/to/anon_data.csv]`

This copies every row from each table in `new_subset.db` into `old_cadbusi.db` via `INSERT OR IGNORE` (existing rows are kept).

If `--anon-data` is provided, after the table-by-table merge the destination's `StudyCases` rows get refreshed from the CSV: clinical fields (`left_diagnosis`, `right_diagnosis`, `bi_rads`, `findings`, etc.) on accession_numbers that already exist in the destination are updated to the CSV's values. Rows in the CSV whose accession_number is not already in the destination are skipped — no placeholder rows are inserted.

Only the `.db` is merged — you are responsible for copying the corresponding `images/` and `videos/` files from the new run's `DATABASE_DIR` into the destination's `images/` and `videos/` folders so the DB rows still point at files that exist on disk.

## Labels Database

Annotation labels (`ImageLabels`, `LesionLabels`, `CaliperLabels`) live in a separate `cadbusi_labels.db`, managed via `src/DB_processing/labels_database.py`.

**Sync with GCS bucket:**

Downloads from / uploads to `gs://<bucket_name>/databases/cadbusi_labels.db`. The local working copy is saved to `CONFIG["DATABASE_DIR"]/cadbusi_labels.db`.

```python
from src.DB_processing.labels_database import open_labels_db_from_bucket, update_labels_db_in_bucket
from tools.storage_adapter import StorageClient
from config import CONFIG

StorageClient.get_instance(bucket_name=CONFIG["storage"]["bucket_name"]) # Example: "DATABASE_DIR": "Databases/database_2026_1_13_main/",

# Download latest version
db = open_labels_db_from_bucket()

# Edit database
db.insert_image_labels_batch([{"dicom_hash": "abc123", "cyst": 1, "version": "v1"}])
db.close()

# Upload new database
update_labels_db_in_bucket()
```

Override the local path or bucket path via `local_path=` / `bucket_path=` on any call.

## Data Pipeline
- [CADBUSI-Database](https://github.com/Poofy1/CADBUSI-Database)
- [CADBUSI-Training](https://github.com/Poofy1/CADBUSI-Training)
