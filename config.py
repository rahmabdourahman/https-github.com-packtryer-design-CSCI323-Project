
# Central configuration file
# All file paths, constants, feature lists, and model settings are
# defined here so every other script imports from one single source.
# If we need to change a path, year, or feature list, do it here only.

from pathlib import Path

# Directory structure
# BASE_DIR is the root of the project (wherever this file lives).
# All other directories are relative to it.

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR      = BASE_DIR / "data"           # all data files live here
RAW_DIR       = DATA_DIR / "raw"            # original unprocessed RTA CSV files
PROCESSED_DIR = DATA_DIR / "processed"     # cleaned and engineered datasets
MODELS_DIR    = BASE_DIR / "models"         # saved trained model files (.pkl)
OUTPUTS_DIR   = BASE_DIR / "outputs"        # results CSVs, comparisons, schedules
PLOTS_DIR     = OUTPUTS_DIR / "plots"       # all generated charts and figures

# Create all directories automatically if they don't already exist
for folder in [DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Train / Test year split
# We train all models on 2024 data and evaluate on 2025 data.
# This is a temporal split, it prevents data leakage and mirrors how the
# system would work in production (train on past, predict the future).

TRAIN_YEAR = 2024
TEST_YEAR  = 2025

# Feature definitions
# CATEGORICAL_FEATURES are encoded using pd.get_dummies (one hot encoding).
# NUMERIC_FEATURES are passed directly to the model after MinMaxScaler.
# Both lists are used by build_feature_matrix() in utils.py to ensure every
# script uses exactly the same feature set.
CATEGORICAL_FEATURES = ["line_name"]  # Red Line / Green Line binary encoded

NUMERIC_FEATURES = [
    "hour",           # hour of day (0–23)
    "dow",            # day of week (0=Monday, 6=Sunday)
    "is_weekend",     # 1 if Saturday or Sunday, 0 otherwise
    "month",          # month of year (1–12)
    "day",            # day of month (1–31)
    "year",           # calendar year (2024 or 2025)
    "is_peak_hour",   # 1 if hour is in [7,8,9,16,17,18,19], 0 otherwise
    "is_holiday",     # 1 if date is a UAE public holiday, 0 otherwise
    "is_ramadan",     # 1 if date falls within Ramadan period, 0 otherwise
    "hour_sin",       # sine encoding of hour — captures circular time of day pattern
    "hour_cos",       # cosine encoding of hour — paired with hour_sin
    "month_sin",      # sine encoding of month — captures seasonal patterns
    "month_cos",      # cosine encoding of month — paired with month_sin
    "lag_1h",         # ridership from 1 hour ago (strong short term predictor)
    "lag_24h",        # ridership from same hour yesterday (captures daily pattern)
    "roll_3h",        # rolling mean of last 3 hours (smoothed recent trend)
    "roll_24h",       # rolling mean of last 24 hours (smoothed daily trend)
]

# Regression and classification target column names
TARGET_REGRESSION     = "ridership"     # continuous target for forecasting models
TARGET_CLASSIFICATION = "crowd_level"   # 0=Low, 1=Medium, 2=High crowd level


# RL Scheduling actions and their corresponding train headway (gap between trains)
# Headway is in minutes, smaller headway = more frequent trains

ACTION_TO_HEADWAY = {
    "Reduce Frequency":  10,   # less demand → trains every 10 minutes
    "Maintain Frequency": 6,   # normal demand → trains every 6 minutes
    "Add Train":          3,   # high demand → trains every 3 minutes
}

# List of valid actions used by the Q Learning agent
ACTIONS = list(ACTION_TO_HEADWAY.keys())


# Round trip duration per line (minutes)
# Used to calculate how many trains are needed given a headway.
# Formula: trains_needed = round_trip_minutes / headway_minutes
# Red Line is longer so it has a longer round trip.

ROUND_TRIP_MINUTES = {
    "Red Line":   120,
    "Green Line":  90,
}
DEFAULT_ROUND_TRIP_MINUTES = 100  # fallback if line name is not recognised


# Minimum daily ridership threshold for validation (Script 02)
# Any day with total ridership below this is considered incomplete data
# (like a partial day, system outage) and is removed from the dataset.

MIN_DAILY_THRESHOLD_DEFAULT = 50000


# Processed data file path helpers
# Functions instead of plain variables so each year gets its own file.

def daily_file(year: int):
    """Raw aggregated daily ridership per line for a given year."""
    return PROCESSED_DIR / f"daily_line_ridership_{year}.csv"

def daily_clean_file(year: int):
    """Daily ridership after removing incomplete/low-ridership days."""
    return PROCESSED_DIR / f"daily_line_ridership_{year}_clean.csv"

def hourly_file(year: int):
    """Raw aggregated hourly ridership per line for a given year."""
    return PROCESSED_DIR / f"hourly_line_ridership_{year}.csv"

def hourly_clean_file(year: int):
    """Hourly ridership filtered to only validated daily dates."""
    return PROCESSED_DIR / f"hourly_line_ridership_{year}_clean.csv"

# Combined multi-year files (output of Script 04)
DAILY_COMBINED_FILE  = PROCESSED_DIR / "daily_line_ridership_combined.csv"
HOURLY_COMBINED_FILE = PROCESSED_DIR / "hourly_line_ridership_combined.csv"

# Feature engineered dataset (output of feature_engineering.py, input to all ML scripts)
FEATURE_FILE = PROCESSED_DIR / "hourly_line_features_combined.csv"


# Saved model and results file paths
FORECAST_MODEL_FILE         = MODELS_DIR / "best_forecast_model.pkl"
CLASSIFIER_MODEL_FILE       = MODELS_DIR / "best_classifier_model.pkl"
CLASSIFIER_THRESHOLDS_FILE  = MODELS_DIR / "crowd_thresholds.csv"
RL_POLICY_FILE              = MODELS_DIR / "rl_policy.pkl"
RL_QTABLE_FILE              = MODELS_DIR / "rl_qtable.pkl"

FORECAST_RESULTS_FILE        = OUTPUTS_DIR / "forecast_model_comparison.csv"
CLASSIFIER_RESULTS_FILE      = OUTPUTS_DIR / "classifier_model_comparison.csv"
FORECAST_PREDICTIONS_FILE    = OUTPUTS_DIR / "forecast_test_predictions.csv"
CLASSIFICATION_PREDICTIONS_FILE = OUTPUTS_DIR / "classification_test_predictions.csv"
SCHEDULE_OUTPUT_FILE         = OUTPUTS_DIR / "schedule_recommendations.csv"