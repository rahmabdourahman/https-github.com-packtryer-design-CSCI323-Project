# The end-to-end inference pipeline that combines all three trained models
# (forecasting → classification → RL policy) to produce concrete scheduling
# recommendations for RTA operators.
#
# Two modes of operation:
#   schedule_from_existing_rows()
#     Uses dates already in the feature dataset (historical analysis or
#     evaluation on specific past dates) and faster
#
#   forecast_next_day()
#     Builds a brand new forecast for tomorrow by predicting
#     hour by hour, feeding each prediction back as the lag feature for the next.
#     This is the live operational mode.
#
# Pipeline for each hour:
#   1. Forecast ridership using the best regression model
#   2. Classify ridership into Low / Medium / High crowd level
#   3. Look up the RL policy: (line, hour_bucket, crowd_level) → action
#   4. Map action to headway (minutes between trains) and trains needed
#
# Output columns:
#   date, hour, line_name, predicted_ridership, predicted_crowd_label,
#   recommended_action, headway_minutes, trains_needed


import joblib
import numpy as np
import pandas as pd
from collections import deque

from config import (
    FEATURE_FILE,
    FORECAST_MODEL_FILE,
    CLASSIFIER_THRESHOLDS_FILE,
    RL_POLICY_FILE,
    SCHEDULE_OUTPUT_FILE,
    ACTION_TO_HEADWAY,
)
from utils import align_feature_columns, build_feature_matrix, hour_to_bucket, trains_needed

# Import holiday and Ramadan data from the single source.
# This avoids duplicating the date lists and ensures inference always uses
# the same calendar definitions as the training scripts.
from feature_engineering import HOLIDAY_DATES, RAMADAN_RANGES, build_ramadan_dates

# Pre-build the Ramadan date set once at module load time for fast lookups
_RAMADAN_DATES = build_ramadan_dates()


def _is_holiday(date: pd.Timestamp) -> int:
    """Returns 1 if the given date is a UAE public holiday, 0 otherwise."""
    return int(date.strftime("%Y-%m-%d") in HOLIDAY_DATES)


def _is_ramadan(date: pd.Timestamp) -> int:
    """Returns 1 if the given date falls within a Ramadan period, 0 otherwise."""
    return int(date.strftime("%Y-%m-%d") in _RAMADAN_DATES)


def threshold_crowd(predicted_ridership, p33, p67):
    """
    Converts a continuous predicted ridership value into a crowd level (0, 1, 2)
    using the same percentile thresholds that were computed from training data.
    This mirrors exactly what the classifier does, but applied to forecast output.
    """
    if predicted_ridership <= p33:
        return 0  # Low
    if predicted_ridership <= p67:
        return 1  # Medium
    return 2      # High


def crowd_label(level):
    """Converts a numeric crowd level (0/1/2) to a human-readable string."""
    return {0: "Low", 1: "Medium", 2: "High"}[int(level)]


def load_artifacts():
    """
    Loads all three trained model artefacts from disk:
      - forecast_bundle: the best regression model + feature column list
      - policy: the RL Q-Learning policy (state → best action)
      - thresholds: per-line crowd level percentile thresholds (p33, p67)
    """
    forecast_bundle = joblib.load(FORECAST_MODEL_FILE)
    policy          = joblib.load(RL_POLICY_FILE)
    thresholds      = pd.read_csv(CLASSIFIER_THRESHOLDS_FILE)
    return forecast_bundle, policy, thresholds


def schedule_from_existing_rows(line_name=None, target_date=None, export_path=SCHEDULE_OUTPUT_FILE):
    """
    Generates scheduling recommendations for rows already present in the
    feature dataset. Useful for evaluating the system on historical dates
    or demonstrating recommendations for a specific past day.

    Args:
        line_name:   Filter to a specific line (like "Red Line"). None = both lines.
        target_date: Filter to a specific date string (like "2025-07-01"). None = all dates.
        export_path: Where to save the output CSV.

    Returns:
        DataFrame with scheduling recommendations.
    """
    forecast_bundle, policy, thresholds = load_artifacts()
    model           = forecast_bundle["model"]
    feature_columns = forecast_bundle["feature_columns"]

    df = pd.read_csv(FEATURE_FILE)

    # Apply filters
    if line_name:
        df = df[df["line_name"] == line_name].copy()
    if target_date:
        df = df[df["date"] == target_date].copy()

    if df.empty:
        raise ValueError("No matching rows found for the requested filters.")

    # Build feature matrix and align to training columns
    x     = build_feature_matrix(df)
    x     = align_feature_columns(x, feature_columns)
    preds = model.predict(x)

    # Merge thresholds to classify predictions
    merged                          = df.merge(thresholds, on="line_name", how="left")
    merged["predicted_ridership"]   = preds
    merged["predicted_crowd_level"] = merged.apply(
        lambda r: threshold_crowd(r["predicted_ridership"], r["p33"], r["p67"]),
        axis=1
    )
    merged["predicted_crowd_label"] = merged["predicted_crowd_level"].map(
        {0: "Low", 1: "Medium", 2: "High"}
    )

    def choose_action(row):
        """Look up the RL policy for this row's state. Default to Maintain if unseen."""
        state = (row["line_name"], hour_to_bucket(int(row["hour"])), int(row["predicted_crowd_level"]))
        return policy.get(state, "Maintain Frequency")

    merged["recommended_action"] = merged.apply(choose_action, axis=1)
    merged["headway_minutes"]    = merged["recommended_action"].map(ACTION_TO_HEADWAY)
    merged["trains_needed"]      = merged.apply(
        lambda r: trains_needed(r["line_name"], r["headway_minutes"]),
        axis=1
    )

    out_cols = [
        "date", "hour", "line_name",
        "predicted_ridership", "predicted_crowd_label",
        "recommended_action", "headway_minutes", "trains_needed"
    ]
    result = merged[out_cols].sort_values(["date", "line_name", "hour"]).reset_index(drop=True)
    result.to_csv(export_path, index=False)
    return result


def forecast_next_day(line_name=None, export_path=SCHEDULE_OUTPUT_FILE):
    """
    Forecasts ridership for the next day after the latest date in the dataset,
    then generates scheduling recommendations for every hour.

    This function uses AUTOREGRESSIVE forecasting so each hour's predicted
    ridership is fed back as the lag_1h feature for the next hour. This mimics
    real world deployment where we don't have actual future ridership values.

    The rolling history window (last 24 hours) is maintained using a deque,
    which efficiently drops old values as new predictions are appended.


    Args:
        line_name:   Forecast for a specific line only. None = both lines.
        export_path: Where to save the output CSV.

    Returns:
        DataFrame with hourly scheduling recommendations for tomorrow.
    """
    forecast_bundle, policy, thresholds = load_artifacts()
    model           = forecast_bundle["model"]
    feature_columns = forecast_bundle["feature_columns"]

    df = pd.read_csv(FEATURE_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["line_name", "date", "hour"]).reset_index(drop=True)

    lines   = [line_name] if line_name else sorted(df["line_name"].unique())
    outputs = []

    for line in lines:
        line_df = df[df["line_name"] == line].copy().sort_values(["date", "hour"]).reset_index(drop=True)
        if line_df.empty:
            continue

        # Determine the next date to forecast
        latest_date = line_df["date"].max()
        next_date   = latest_date + pd.Timedelta(days=1)

        # Get crowd thresholds for this line
        threshold_row = thresholds[thresholds["line_name"] == line]
        if threshold_row.empty:
            continue

        p33 = float(threshold_row["p33"].iloc[0])
        p67 = float(threshold_row["p67"].iloc[0])

        # Initialise rolling history with the last 24 hours of actual ridership
        # This gives the autoregressive loop a realistic starting point.
        history = deque(line_df["ridership"].tail(24).tolist(), maxlen=24)

        # Build a lookup of yesterday's hourly ridership for lag_24h feature
        previous_day_same_hour = {
            int(row["hour"]): float(row["ridership"])
            for _, row in line_df[line_df["date"] == latest_date].iterrows()
        }

        # Forecast each hour of the next day
        for hour in range(24):
            # Build lag and rolling features from history 
            lag_1h  = history[-1]   # most recent hour in the rolling window
            lag_24h = previous_day_same_hour.get(hour, float(np.mean(history)))
            roll_3h  = float(np.mean(list(history)[-3:]))
            roll_24h = float(np.mean(history))

            dow   = next_date.dayofweek
            month = next_date.month
            day   = next_date.day
            year  = next_date.year

            # Construct feature row for this hour 
            row = pd.DataFrame([{
                "line_name":    line,
                "hour":         hour,
                "dow":          dow,
                "is_weekend":   int(dow in [5, 6]),
                "month":        month,
                "day":          day,
                "year":         year,
                "is_peak_hour": int(hour in [7, 8, 9, 16, 17, 18, 19]),
                # Use actual date aware holiday/Ramadan checks 
                "is_holiday":   _is_holiday(next_date),
                "is_ramadan":   _is_ramadan(next_date),
                "hour_sin":     np.sin(2 * np.pi * hour  / 24),
                "hour_cos":     np.cos(2 * np.pi * hour  / 24),
                "month_sin":    np.sin(2 * np.pi * month / 12),
                "month_cos":    np.cos(2 * np.pi * month / 12),
                "lag_1h":       lag_1h,
                "lag_24h":      lag_24h,
                "roll_3h":      roll_3h,
                "roll_24h":     roll_24h,
            }])

            x    = build_feature_matrix(row)
            x    = align_feature_columns(x, feature_columns)
            pred = float(model.predict(x)[0])

            # Add this hour's prediction to history so the next hour can use it
            history.append(pred)

            # Classify predicted ridership into crowd level
            crowd_level = threshold_crowd(pred, p33, p67)

            # Look up RL policy for this state
            state  = (line, hour_to_bucket(hour), crowd_level)
            action = policy.get(state, "Maintain Frequency")
            headway = ACTION_TO_HEADWAY[action]

            outputs.append({
                "date":                   next_date.strftime("%Y-%m-%d"),
                "hour":                   hour,
                "line_name":              line,
                "predicted_ridership":    pred,
                "predicted_crowd_label":  crowd_label(crowd_level),
                "recommended_action":     action,
                "headway_minutes":        headway,
                "trains_needed":          trains_needed(line, headway),
            })

    result = pd.DataFrame(outputs).sort_values(["date", "line_name", "hour"]).reset_index(drop=True)
    result.to_csv(export_path, index=False)
    return result


if __name__ == "__main__":
    # Default: forecast next day for both lines and print the schedule
    df = forecast_next_day()
    print(df.to_string(index=False))
    print(f"\nSaved recommendations to: {SCHEDULE_OUTPUT_FILE}")