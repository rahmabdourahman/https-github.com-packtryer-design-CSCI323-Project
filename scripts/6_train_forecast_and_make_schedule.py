import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "cleaned_data"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT = DATA_DIR / "hourly_line_features_combined.csv"
OUTPUT = RESULTS_DIR / "dynamic_schedule_recommendations_combined.csv"

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])

# Predict next hour ridership per line (shift target)
df = df.sort_values(["line_name", "date", "hour"])
df["target_next_hour"] = df.groupby("line_name")["ridership"].shift(-1)
df = df.dropna(subset=["target_next_hour"])

# Features
FEATURES = [
    "hour", "dow", "is_weekend", "month", "day",
    "is_peak_hour", "is_holiday", "is_ramadan",
    "lag_1h", "lag_24h", "roll_3h", "roll_24h"
]

# One hot encode line_name
df = pd.get_dummies(df, columns=["line_name"], drop_first=False)

line_cols = [c for c in df.columns if c.startswith("line_name_")]
X = df[FEATURES + line_cols]
y = df["target_next_hour"]

# Time-based split (train first 80%, test last 20%)
df = df.sort_values(["date", "hour"])
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
print("Average demand:", y_test.mean())
print("MAE %:", (mae / y_test.mean()) * 100)

print(f"Model MAE (next-hour ridership): {mae:,.2f}")

from sklearn.metrics import mean_absolute_error

naive_pred = df.iloc[split:]["lag_1h"]
naive_mae = mean_absolute_error(y_test, naive_pred)

print("Naive MAE:", naive_mae)
print("Model MAE:", mae)


# ----------------------------
# dynamic scheduling policy
# ----------------------------
# Convert predicted demand into frequency tiers per line.

def recommended_headway_minutes(pred_total_line_hourly,
                                 train_capacity=696,
                                 load_factor=0.85,
                                 assume_two_directions=True,
                                 min_headway=2.5,
                                 max_headway=8.0):

    effective_capacity = train_capacity * load_factor

    # Split demand if ridership is both directions combined
    if assume_two_directions:
        pred_per_direction = pred_total_line_hourly / 2
    else:
        pred_per_direction = pred_total_line_hourly

    required_trains_per_hour = pred_per_direction / effective_capacity

    if required_trains_per_hour <= 0:
        return max_headway

    headway = 60 / required_trains_per_hour

    # Clamp within operational limits
    headway = max(min_headway, min(max_headway, headway))

    return round(headway, 2)


# Create recommendations for the last test window
out = df.iloc[split:].copy()
out["pred_next_hour"] = pred
out["recommended_frequency_min"] = out["pred_next_hour"].apply(recommended_headway_minutes)


keep_cols = ["date", "hour", "pred_next_hour", "recommended_frequency_min"] + line_cols
out[keep_cols].to_csv(OUTPUT, index=False)

print(f"Saved: {OUTPUT}")
