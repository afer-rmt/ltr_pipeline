# End-to-End Pipeline Guide (Simple)

This is a practical, copy-paste guide for your full workflow:

1. Send CV data to APIs / Vespa-compatible output
2. Build LTR inputs
3. Run LTR pipeline (Phase 1/2/3)
4. Update candidate labels in Vespa
5. Search candidates per job
6. Export results to CSV

---

## 0) Prerequisites

From project root:

```bash
cd /home/coldstrel/Documents/dataset
source .venv/bin/activate
```

Your `.env` should include at least:

```bash
CLIENT_ID=...
CLIENT_SECRET=...
TOKEN_URL=...
API_BASE_URL=...
VESPA_URL=...
VESPA_NAMESPACE=cvparser

GOOGLE_CLOUD_PROJECT=...
GOOGLE_CLOUD_LOCATION=...
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_APPLICATION_CREDENTIALS=./service-account.json
```

---

## 1) Ingest CVs (API extraction step)

If you have a CSV of CV URLs (example: `data/raw/cvs_test.csv`):

```bash
python scripts/cv_ingestion.py \
  --input data/raw/cvs_test.csv \
  --output data/processed/cv_test_output \
  --url-column url
```

Output: multiple files like:
- `data/processed/cv_test_output/cv_1.json`
- `data/processed/cv_test_output/cv_2.json`

---

## 2) Build Phase 1 LTR inputs

### 2.1 Build CV JSONL from processed CV files

```bash
python scripts/build_ltr_cv_input_from_processed.py \
  --input-dir data/processed/cv_test_output \
  --output-jsonl data/ltr_test/phase1/cv_normalized.jsonl
```

### 2.2 Build JD JSONL from jobs JSONL

```bash
python scripts/build_ltr_jd_input_from_jobs.py \
  --input-jsonl data/raw/jobs.jsonl \
  --output-jsonl data/ltr_test/phase1/jd_normalized.jsonl
```

If you already have Vespa job mapping, keep:
- `data/ltr_test/phase1/jd_vespa.json`

---

## 3) Run LTR pipeline (full)

Use the orchestrator:

```bash
python -m ltr_pipeline.run_pipeline \
  --jd-input data/ltr_test/phase1/jd_normalized.jsonl \
  --cv-input data/ltr_test/phase1/cv_normalized.jsonl \
  --output-dir data/ltr_test \
  --top-k 200 \
  --use-llm \
  --jd-vespa data/ltr_test/phase1/jd_vespa.json
```

Main outputs:
- `data/ltr_test/phase1_output/...`
- `data/ltr_test/phase2_output/jd_cv_mapping.json`
- `data/ltr_test/phase3_output/grades.json`
- `data/ltr_test/phase3_output/ltr_dataset_final.csv`

---

## 4) Update labels in Vespa + search candidates

### Option A: one-step workflow (recommended)

Run for all jobs in grades:

```bash
python scripts/sync_and_search.py \
  --grades data/ltr_test/phase3_output/grades.json \
  --output-dir data/ltr/search_results \
  --limit 200
```

What it does per job:
1. PUT label update in Vespa for each candidate:
   - `/document/v1/{namespace}/candidate/docid/{candidate_id}`
2. POST search:
   - `/api/v1/jobs/{job_id}/search-candidates`
3. Saves:
   - `job_1.json`, `job_2.json`, ...
   - `job_1_meta.json`, ...
   - `summary.json`

Dry-run:

```bash
python scripts/sync_and_search.py \
  --grades data/ltr_test/phase3_output/grades.json \
  --output-dir data/ltr/search_results \
  --limit 200 \
  --dry-run
```

### Option B: only label sync (no search)

```bash
python scripts/sync_ltr_labels_to_vespa.py \
  --labels-file data/ltr_test/phase3_output/grades.json \
  --aggregate last
```

Single job only:

```bash
python scripts/sync_ltr_labels_to_vespa.py \
  --labels-file data/ltr_test/phase3_output/grades.json \
  --job-id <JOB_ID> \
  --aggregate last
```

---

## 5) Convert `job_{i}.json` search outputs to one CSV

```bash
python scripts/search_results_to_csv.py \
  --input-dir data/ltr/search_results \
  --output-csv data/ltr/search_results/search_results_flat.csv
```

CSV columns:
- `job_id`
- `candidate_id`
- `rank`
- `label`
- `score`
- all `XGBoost_features` flattened as columns

---

## 6) Model training and analysis notebooks

Suggested order:

1. `notebooks/06_labelling.ipynb` (feature exploration / PCA)
2. `notebooks/07_model_training.ipynb` (baseline ranker)
3. `notebooks/08_high_impact_ltr_improvements.ipynb` (robust CV + tuned model)
4. `notebooks/09_feature_importance_audit.ipynb` (keep/drop features)

---

## 7) Quick sanity checks

### Check labels correspond to search outputs
- Compare `data/ltr/search_results/job_1_meta.json` vs `job_1.json`
- Candidate ID in search output is usually `document_id`

### Expected endpoint payload

`POST /api/v1/jobs/{job_id}/search-candidates`

```json
{
  "limit": 200,
  "userProfileIds": []
}
```

---

## 8) Common issues

- `TOKEN_URL is None`:
  - `.env` not loaded / missing vars
- `TypeError: float cannot be interpreted as integer` in XGBoost:
  - cast `n_estimators`, `max_depth`, `min_child_weight` to `int`
- `HTTP 404` on Vespa label update:
  - candidate ID not present in live Vespa
- `HTTP 500` on search endpoint:
  - backend-side issue (request is reaching API but service fails)

---

## 9) Minimal full run example

```bash
cd /home/coldstrel/Documents/dataset
source .venv/bin/activate

# 1) Ingest CVs
python scripts/cv_ingestion.py --input data/raw/cvs_test.csv --output data/processed/cv_test_output

# 2) Build LTR inputs
python scripts/build_ltr_cv_input_from_processed.py --input-dir data/processed/cv_test_output --output-jsonl data/ltr_test/phase1/cv_normalized.jsonl
python scripts/build_ltr_jd_input_from_jobs.py --input-jsonl data/raw/jobs.jsonl --output-jsonl data/ltr_test/phase1/jd_normalized.jsonl

# 3) Run LTR
python -m ltr_pipeline.run_pipeline --jd-input data/ltr_test/phase1/jd_normalized.jsonl --cv-input data/ltr_test/phase1/cv_normalized.jsonl --output-dir data/ltr_test --use-llm --jd-vespa data/ltr_test/phase1/jd_vespa.json

# 4) Sync labels + search
python scripts/sync_and_search.py --grades data/ltr_test/phase3_output/grades.json --output-dir data/ltr/search_results --limit 200

# 5) Flatten search results
python scripts/search_results_to_csv.py --input-dir data/ltr/search_results --output-csv data/ltr/search_results/search_results_flat.csv
```

