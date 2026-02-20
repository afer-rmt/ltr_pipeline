# Candidate Ranking ML Pipeline

Production-ready machine learning pipeline for candidate-job matching and ranking.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Pipeline Stages](#pipeline-stages)
4. [Data Flow](#data-flow)
5. [Configuration](#configuration)
6. [Running the Pipeline](#running-the-pipeline)
7. [Model Artifacts](#model-artifacts)
8. [Monitoring & Logging](#monitoring--logging)
9. [Deployment](#deployment)

---

## Project Overview

This pipeline extracts candidate CVs, processes them through Vespa, generates ranking features, and trains an XGBoost model for Learning-to-Rank (LTR) candidate matching.

### Key Components

| Component | Description |
|-----------|-------------|
| **Data Ingestion** | Fetch CVs and candidate data from external APIs |
| **Feature Engineering** | Extract ranking features from Vespa search results |
| **Model Training** | Train XGBoost ranker with labelled data |
| **Evaluation** | Evaluate model performance with NDCG, MAP metrics |
| **Serving** | Export model for production inference |

---

## Folder Structure

```
candidate-ranking/
│
├── config/
│   ├── config.yaml              # Main configuration
│   ├── features.yaml            # Feature definitions
│   └── credentials.env          # API credentials (gitignored)
│
├── data/
│   ├── raw/                     # Immutable raw data
│   │   ├── candidates.json      # Raw candidate metadata
│   │   ├── jobs.json            # Job definitions
│   │   ├── curriculums.csv      # CV URLs
│   │   └── ranking/             # Raw ranking API responses
│   │       ├── job_1.json
│   │       ├── job_2.json
│   │       └── ...
│   │
│   ├── processed/               # Cleaned & transformed data
│   │   ├── cv_vespa/            # Processed CV extractions
│   │   │   ├── cv_1.json
│   │   │   └── ...
│   │   └── ranking/
│   │       └── all_jobs_candidates.csv
│   │
│   └── features/                # Feature matrices ready for ML
│       ├── train.csv
│       ├── test.csv
│       └── feature_metadata.json
│
├── src/
│   ├── __init__.py
│   │
│   ├── ingestion/               # Data collection scripts
│   │   ├── __init__.py
│   │   ├── fetch_candidates.py  # Fetch from Vespa API
│   │   ├── fetch_cvs.py         # Extract CVs via API
│   │   └── fetch_rankings.py    # Get ranking results
│   │
│   ├── processing/              # Data transformation
│   │   ├── __init__.py
│   │   ├── clean_features.py    # Handle NaN, outliers, scaling
│   │   ├── feature_engineering.py
│   │   └── prepare_dataset.py   # Create train/test splits
│   │
│   ├── training/                # Model training
│   │   ├── __init__.py
│   │   ├── train_xgboost.py     # XGBoost LTR training
│   │   ├── hyperparameter_tuning.py
│   │   └── cross_validation.py
│   │
│   ├── evaluation/              # Model evaluation
│   │   ├── __init__.py
│   │   ├── metrics.py           # NDCG, MAP, MRR calculations
│   │   └── analysis.py          # Feature importance, error analysis
│   │
│   └── utils/
│       ├── __init__.py
│       ├── auth.py              # Token management
│       ├── api_client.py        # HTTP client wrapper
│       └── logging_config.py
│
├── models/                      # Trained model artifacts
│   ├── xgboost_ranker_v1.json   # Model weights
│   ├── scaler.pkl               # StandardScaler
│   ├── feature_columns.json     # Feature order for inference
│   └── training_metadata.json   # Hyperparams, metrics, timestamp
│
├── notebooks/                   # Exploration & analysis (not production)
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_model_experiments.ipynb
│   └── 04_evaluation_report.ipynb
│
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_processing.py
│   └── test_training.py
│
├── scripts/                     # CLI entry points
│   ├── run_ingestion.py
│   ├── run_training.py
│   └── run_evaluation.py
│
├── logs/                        # Pipeline logs
│   └── .gitkeep
│
├── Makefile                     # Common commands
├── requirements.txt             # Python dependencies
├── requirements-dev.txt         # Dev dependencies
├── pyproject.toml               # Project metadata
├── .env.example                 # Environment template
├── .gitignore
└── README.md
```

---

## Pipeline Stages

### Stage 1: Data Ingestion

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   External API  │────▶│  Fetch Scripts  │────▶│   data/raw/     │
│  (Vespa, IAM)   │     │                 │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

**Scripts:**
- `fetch_candidates.py` → `data/raw/candidates.json`
- `fetch_cvs.py` → `data/raw/curriculums.csv`
- `fetch_rankings.py` → `data/raw/ranking/job_*.json`

### Stage 2: Data Processing

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   data/raw/     │────▶│  Processing     │────▶│  data/processed │
│                 │     │  Scripts        │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

**Key transformations:**
1. Parse JSON responses into tabular format
2. Extract XGBoost features from ranking results
3. Handle missing values and outliers
4. Remove zero-variance and extreme-value columns
5. Create train/test splits with stratification

### Stage 3: Feature Engineering

```python
# Features to KEEP (clean, meaningful)
VALID_FEATURES = [
    'bm25_headline',
    'bm25_searchText', 
    'closeness_field_candidateEmbedding',
    'contract_type_match',
    'education_level_match',
    'experience_level_match',
    'experience_years_diff',
    'experience_years_in_range',
    'location_compatible',
    'nn_distance',
    'nn_distance_sq',
    'nn_exp_neg_distance',
    'cand_skills_l1',
    'job_skills_l1',
    'skills_dot',
    'must_have_dot',
    'nice_to_have_dot',
    'skills_job_coverage',
    'skills_candidate_precision',
    'must_have_coverage',
    'nice_to_have_coverage',
    'skills_weighted_jaccard',
    'skills_cosine',
    'must_have_missing_l1',
    'must_have_missing_rate',
]

# Features to DROP (garbage/placeholder values from Vespa)
DROP_FEATURES = [
    'attribute_continent',           # Contains 1e-92 placeholders
    'attribute_currentCompany',      # Contains 1e+196 placeholders
    'attribute_experienceLevel',     # Contains extreme values
    'attribute_highestEducationLevel',
    'attribute_residenceCountryCode',
    'query_job_continent',           # All zeros (zero variance)
    'query_job_contract_type',
    'query_job_country_code',
    'query_job_domain_tags_count',
    'query_job_education_level',
    'query_job_experience_level',    # Contains extreme values
    'query_job_remote_policy',       # Contains extreme values
    'vespa.summaryFeatures.cached',  # Always 0
]
```

### Stage 4: Model Training

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│ data/features/  │────▶│  XGBoost LTR    │────▶│    models/      │
│  train.csv      │     │  Training       │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

**XGBoost Configuration:**
```python
params = {
    'objective': 'rank:ndcg',
    'eval_metric': 'ndcg@10',
    'learning_rate': 0.1,
    'max_depth': 6,
    'n_estimators': 100,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
}
```

### Stage 5: Evaluation

**Metrics:**
- **NDCG@k**: Normalized Discounted Cumulative Gain
- **MAP**: Mean Average Precision
- **MRR**: Mean Reciprocal Rank
- **Precision@k**: Precision at k

---

## Data Flow

```
                    ┌──────────────────────────────────────────────────────┐
                    │                    DATA FLOW                          │
                    └──────────────────────────────────────────────────────┘

┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│  APIs   │───▶│   Raw   │───▶│ Process │───▶│ Feature │───▶│  Model  │
│         │    │  Data   │    │  Data   │    │ Matrix  │    │Training │
└─────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘
     │              │              │              │              │
     ▼              ▼              ▼              ▼              ▼
  Vespa         JSON/CSV      Clean CSV      train.csv     model.json
  IAM API       files         files          test.csv      scaler.pkl
```

---

## Configuration

### config/config.yaml

```yaml
api:
  base_url: "http://api-smooth.rmt-labs.local"
  token_url: "https://iam-smooth.rmt-labs.dev/realms/dev/protocol/openid-connect/token"
  timeout: 120

data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  features_dir: "data/features"

model:
  output_dir: "models"
  experiment_name: "xgboost_ranker"

training:
  test_size: 0.2
  random_state: 42
  cv_folds: 5

features:
  drop_zero_variance: true
  drop_extreme_values: true
  extreme_threshold: 1e10
```

### config/credentials.env

```bash
# DO NOT COMMIT - Add to .gitignore
CLIENT_ID=ai-backend
CLIENT_SECRET=your_secret_here
```

---

## Running the Pipeline

### Using Makefile

```bash
# Install dependencies
make install

# Run full pipeline
make pipeline

# Individual stages
make ingest      # Stage 1: Data ingestion
make process     # Stage 2: Data processing  
make train       # Stage 3: Model training
make evaluate    # Stage 4: Evaluation

# Development
make test        # Run tests
make lint        # Run linters
make clean       # Clean artifacts
```

### Using Python Scripts

```bash
# Full pipeline
python scripts/run_pipeline.py --config config/config.yaml

# Individual stages
python scripts/run_ingestion.py --output data/raw/
python scripts/run_processing.py --input data/raw/ --output data/processed/
python scripts/run_training.py --input data/features/ --output models/
python scripts/run_evaluation.py --model models/xgboost_ranker.json
```

---

## Model Artifacts

After training, the following artifacts are saved:

| File | Description |
|------|-------------|
| `xgboost_ranker_v1.json` | Trained XGBoost model |
| `scaler.pkl` | Fitted StandardScaler |
| `feature_columns.json` | Ordered list of feature names |
| `training_metadata.json` | Training config, metrics, timestamp |
| `feature_importance.csv` | Feature importance scores |

### training_metadata.json Example

```json
{
  "model_version": "v1",
  "trained_at": "2026-02-13T12:00:00Z",
  "git_commit": "abc123",
  "hyperparameters": {
    "objective": "rank:ndcg",
    "max_depth": 6,
    "learning_rate": 0.1
  },
  "metrics": {
    "ndcg@10": 0.85,
    "map": 0.78,
    "mrr": 0.82
  },
  "training_samples": 1200,
  "features_count": 25
}
```

---

## Monitoring & Logging

### Logging Configuration

```python
# src/utils/logging_config.py
import logging

def setup_logging(log_file='logs/pipeline.log'):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
```

### Key Metrics to Monitor

- **Data Quality**: Missing values, outliers, schema drift
- **Model Performance**: NDCG@10, MAP over time
- **Latency**: Inference time per request
- **API Health**: Success rate, response times

---

## Deployment

### Export for Production

```python
# Export model for Vespa/production
import xgboost as xgb
import json

model = xgb.XGBRanker()
model.load_model('models/xgboost_ranker.json')

# Export to ONNX for faster inference (optional)
# model.save_model('models/xgboost_ranker.onnx')
```

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY models/ models/
COPY config/ config/

CMD ["python", "scripts/run_inference.py"]
```

### CI/CD Pipeline

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Pipeline

on:
  push:
    branches: [main]
  schedule:
    - cron: '0 0 * * 0'  # Weekly retraining

jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run pipeline
        run: make pipeline
      - name: Upload model artifacts
        uses: actions/upload-artifact@v3
        with:
          name: model-artifacts
          path: models/
```

---

## Quick Start

```bash
# 1. Clone and setup
git clone <repo>
cd candidate-ranking
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure credentials
cp .env.example .env
# Edit .env with your credentials

# 3. Run pipeline
make pipeline

# 4. Check results
cat models/training_metadata.json
```

---

## Troubleshooting

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| `NaN in PCA` | Extreme values from Vespa | Drop columns with values > 1e10 |
| `Zero variance` | Constant feature columns | Drop columns where std == 0 |
| `401 Unauthorized` | Token expired | Refresh token before API calls |
| `404 Not Found` | Wrong API endpoint | Check API_URL in config |

---

## Contact

For questions or issues, contact the ML team.
