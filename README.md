# CSCI323 Project

This repository contains a ridership forecasting and schedule optimization pipeline for 2025 transit data.

## Current Project Status

The active codebase is in the `scripts/` folder. It includes:

- Data validation and cleaning scripts
- Feature engineering for hourly ridership
- Next-hour demand forecasting with Random Forest
- Rule-based dynamic headway recommendation
- Reinforcement learning (Q-learning) schedule refinement

The `src/` and `results/` folders currently exist but are empty.

## Current Repository Structure

```
.
|-- .gitattributes
|-- README.md
|-- results/
|-- scripts/
|   |-- 5_feature_engineering_hourly_line_2025.py
|   |-- 6_train_forecast_and_make_schedule.py
|   |-- clean_hourly.py
|   |-- RL.py
|   |-- validate_daily.py
|-- src/
```

## Script Pipeline

Run scripts in this order:

1. `validate_daily.py`
	- Input: `daily_line_ridership_2025.csv`
	- Output: `daily_line_ridership_2025_clean.csv`
	- Purpose: removes incomplete days using a ridership threshold (`50000`).

2. `clean_hourly.py`
	- Inputs:
	  - `daily_line_ridership_2025_clean.csv`
	  - `hourly_line_ridership_2025.csv`
	  - `hourly_station_ridership_2025.csv`
	- Outputs:
	  - `hourly_line_ridership_2025_clean.csv`
	  - `hourly_station_ridership_2025_clean.csv`
	- Purpose: keeps only hourly records from valid dates.

3. `5_feature_engineering_hourly_line_2025.py`
	- Input: `hourly_line_ridership_2025_clean.csv`
	- Output: `hourly_line_features_2025.csv`
	- Purpose: creates calendar, holiday/Ramadan, lag, and rolling-window features.

4. `6_train_forecast_and_make_schedule.py`
	- Input: `hourly_line_features_2025.csv`
	- Output: `dynamic_schedule_recommendations_2025.csv`
	- Purpose: trains a Random Forest model to predict next-hour ridership and generates recommended frequency (minutes).

5. `RL.py`
	- Input: `dynamic_schedule_recommendations_2025.csv`
	- Output: `rl_optimized_schedule_2025.csv`
	- Purpose: applies Q-learning to produce RL-optimized frequency recommendations.

## Dependencies

Python packages used by the scripts:

- `pandas`
- `numpy`
- `scikit-learn`

Install with:

```bash
pip install pandas numpy scikit-learn
```

## Notes

- Scripts use `YEAR = 2025` and expect input CSV files in the working directory.
- Output CSV files are written to the working directory unless paths are modified in the scripts.