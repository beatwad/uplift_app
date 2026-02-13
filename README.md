## Uplift Campaign Demo

This repository contains a minimal pipeline for running an uplift-based marketing campaign experiment on historical transactional data. It builds an uplift model, forms treatment/control groups, simulates campaign assignment, and calculates business metrics.

## Project structure

- **learn.ipynb**: notebook with code for model training, also contains logic for model comparsion using relative ttest
- **uplift_campaign/**: main package with CLI entry point and campaign logic  
  - **run.py**: script to run a full campaign simulation (data loading → flow → metrics)  
  - **upcampaign/**: internal library (data connection, feature engineering, campaign flow, metrics, utilities)
- **configs/**: JSON configs for experiments and system paths  
  - `basic_exp300.json`: example experiment configuration (model artifacts, groups, metrics)  
  - `system-vahe.json`: local paths to data, runs and artifacts
- **data/**: input data (CSV/Parquet) required by `run.py`  
- **artifacts/**: model and transformation configs/artifacts (e.g. `n1_serving_extract_config.json`)  
- **result_campaign.csv**: example campaign result file (one row per client)  
- **metrics.json**: JSON file where metrics for each run are accumulated

## Dependencies

Python 3.8+ is recommended.

Install Python dependencies for the `uplift_campaign` package:

```bash
cd L5_app_live
pip install -r uplift_campaign/requirements.txt
```

## Data layout

`uplift_campaign/run.py` expects the following tables under the `database.root_path` from `configs/system-vahe.json`:

- `receipts.parquet`
- `campaigns.csv`
- `client_profile.csv`
- `purchases.parquet`
- `products.csv`

You can use the sample CSVs under `data/sample/` as a reference for schema and basic debugging.

## Running an uplift campaign

From the repository root:

```bash
cd L5_app_live
python -m uplift_campaign.run \
  --run-id exp300_demo \
  --config configs/basic_exp300.json \
  --system-config configs/system-vahe.json \
  --date-to 2019-03-19 \
  -o result_campaign.csv
```

Arguments:

- **`--run-id`**: identifier for the run (used as a key in `metrics.json` and for directory names under `runs_root_path`)  
- **`--config`**: path to experiment config (e.g. `configs/basic_exp300.json`)  
- **`--system-config`**: path to system config with data and artifacts paths (e.g. `configs/system-vahe.json`)  
- **`--date-to`**: cutoff date for data extraction (string, passed into the pipeline; e.g. `2019-03-19`)  
- **`-o/--output`**: optional path for saving the resulting campaign table as CSV

## Outputs

Running `run.py` produces:

- **campaign result table** (CSV) with assigned treatments and targets (path from `-o/--output`)  
- **metrics in `metrics.json`** with per-run values for:
  - `ate`: average treatment effect in business units (uses revenue, discounts, margin, communication cost)  
  - `uplift`: uplift-at-k based on the configured score column and top-k share

