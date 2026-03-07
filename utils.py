# Shared utility functions used across multiple scripts in the pipeline.
# Importing from here ensures consistent feature building, evaluation metrics,
# and helper logic throughout the project.

import math
import joblib
import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ROUND_TRIP_MINUTES,
    DEFAULT_ROUND_TRIP_MINUTES,
)


def add_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines the 'date' and 'hour' columns into a single datetime 'timestamp'
    column. Used for sorting data chronologically before time series operations
    like TimeSeriesSplit and lag feature creation.

    Example: date='2024-03-15', hour=9 → timestamp='2024-03-15 09:00:00'
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["timestamp"] = out["date"] + pd.to_timedelta(out["hour"], unit="h")
    return out


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the feature matrix X from a dataframe by:
    1. Selecting only the defined CATEGORICAL and NUMERIC feature columns
    2. One hot encoding categorical columns (line_name to line_name_Red Line etc.)

    This function is called  in every training and inference script
    to guarantee the same feature structure everywhere.
    """
    x = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()
    #  converts 'line_name' into binary columns, one per category
    x = pd.get_dummies(x, columns=CATEGORICAL_FEATURES, drop_first=False)
    return x


def align_feature_columns(x: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """
    Ensures a feature matrix has exactly the same columns as the training set,
    in the same order. This is critical at inference time, if the inference
    data is missing a column (for ex. only one line is being predicted) or has
    extra columns, the model will silently fail or crash.

    - Missing columns are added with value 0
    - Extra columns are dropped
    - All columns are reordered to match training order
    """
    out = x.copy()

    # Adding any columns that exist in training but are missing here
    for col in feature_columns:
        if col not in out.columns:
            out[col] = 0

    # Removing any columns that weren't in the training set
    extra_cols = [c for c in out.columns if c not in feature_columns]
    if extra_cols:
        out = out.drop(columns=extra_cols)

    # Reordering to exactly match training column order
    return out[feature_columns]


def mape(y_true, y_pred) -> float:
    """
    Mean Absolute Percentage Error to measures forecast accuracy as a percentage.
    Formula: mean(|actual - predicted| / actual) × 100

    The denominator guard (np.where) replaces any zero actual values with 1
    to avoid division by zero (like late night hours with no ridership).
    Lower MAPE = better model. A MAPE of 10 means predictions are off by around 10% on average.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.where(y_true == 0, 1, y_true)  # avoid division by zero
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def rmse(y_true, y_pred) -> float:
    """
    Root Mean Squared Error  penalises large errors more heavily than MAE.
    Formula: sqrt(mean((actual - predicted)²))

    Useful for detecting models that make occasional very large mistakes
    (like completely missing a peak hour surge). Lower RMSE = better.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def hour_to_bucket(hour: int) -> str:
    """
    Maps a raw hour (0–23) to a named time of day bucket.
    Used as part of the RL state space  instead of 24 individual hour states,
    the agent works with 4 broader buckets which generalise better.

    Buckets:
      morning_peak  → 06:00–10:00 (commuters heading to work)
      midday        → 11:00–15:00 (off peak, leisure, business travel)
      evening_peak  → 16:00–20:00 (commuters heading home)
      off_peak      → 21:00–05:00 (late night / early morning, low demand)
    """
    if 6 <= hour <= 10:
        return "morning_peak"
    if 11 <= hour <= 15:
        return "midday"
    if 16 <= hour <= 20:
        return "evening_peak"
    return "off_peak"


def trains_needed(line_name: str, headway: int) -> int:
    """
    Calculates the minimum number of trains required to maintain a given
    headway (gap between trains) on a metro line.

    Formula: trains_needed = ceil(round_trip_duration / headway)

    Example: Red Line round trip = 120 min, headway = 6 min
             → trains_needed = ceil(120/6) = 20 trains

    This gives RTA operators a concrete operational output not just
    "add a train" but exactly how many trains to deploy.
    """
    round_trip = ROUND_TRIP_MINUTES.get(line_name, DEFAULT_ROUND_TRIP_MINUTES)
    return int(math.ceil(round_trip / headway))


def save_bundle(path, **kwargs):
    """Saves any set of named objects to a single .pkl file using joblib."""
    joblib.dump(kwargs, path)


def load_bundle(path):
    """Loads a bundle of objects previously saved with save_bundle()."""
    return joblib.load(path)