# CSCI323 Project

Ridership forecasting and schedule optimization pipeline.

## Data + Output Directories

All dataset files are expected in `cleaned_data/`.

- Inputs/intermediate data: `cleaned_data/`
- Final model/schedule outputs: `results/`

The scripts now use project-relative paths, so you can run them from the repository root without changing directories.

## Repository Structure

```
.
|-- README.md
|-- cleaned_data/
|   |-- combine_datasets.py
|   |-- daily_line_ridership_24_clean.csv
|   |-- daily_line_ridership_25_clean.csv
|   |-- daily_line_ridership_combined.csv
|   |-- hourly_line_ridership_24_clean.csv
|   |-- hourly_line_ridership_25_clean.csv
|   |-- hourly_line_ridership_combined.csv
|   |-- hourly_line_features_combined.csv
|-- results/
|-- scripts/
|   |-- validate_daily.py
|   |-- clean_hourly.py
|   |-- 5_feature_engineering_hourly_line_2025.py
|   |-- 6_train_forecast_and_make_schedule.py
|   |-- RL.py
|-- src/
```

## Pipeline

### 1) Optional data prep

- `cleaned_data/combine_datasets.py`
  - Inputs: `daily_line_ridership_24_clean.csv`, `daily_line_ridership_25_clean.csv`, `hourly_line_ridership_24_clean.csv`, `hourly_line_ridership_25_clean.csv`
  - Outputs: `daily_line_ridership_combined.csv`, `hourly_line_ridership_combined.csv`

### 2) Feature engineering

- `scripts/5_feature_engineering_hourly_line_2025.py`
  - Input: `cleaned_data/hourly_line_ridership_combined.csv`
  - Output: `cleaned_data/hourly_line_features_combined.csv`

### 3) Forecast + base schedule

- `scripts/6_train_forecast_and_make_schedule.py`
  - Input: `cleaned_data/hourly_line_features_combined.csv`
  - Output: `results/dynamic_schedule_recommendations_combined.csv`

### 4) RL optimization

- `scripts/RL.py`
  - Input: `results/dynamic_schedule_recommendations_combined.csv`
  - Output: `results/rl_optimized_schedule_combined.csv`

## Dependencies

- `pandas`
- `numpy`
- `scikit-learn`

Install:

```bash
pip install pandas numpy scikit-learn
```

## Run Order

```bash
python cleaned_data/combine_datasets.py
python scripts/5_feature_engineering_hourly_line_2025.py
python scripts/6_train_forecast_and_make_schedule.py
python scripts/RL.py
```

`validate_daily.py` and `clean_hourly.py` are kept for the older raw-data cleaning flow, but they now also read/write from `cleaned_data/`.