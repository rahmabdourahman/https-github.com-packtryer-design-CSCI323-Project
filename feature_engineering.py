# Transforms the combined raw hourly ridership data into a  feature dataset
# ready for machine learning. This script adds calendar features, cyclic time
# encodings, UAE specific holiday and Ramadan flags, and temporal lag/rolling
# features that capture recent ridership trends.
#
# Input:  hourly_line_ridership_combined.csv  (output of 04_combine_years)
# Output: hourly_line_features_combined.csv   (input for all ML scripts 05–08)
#
# This file is also importable as a module. inference_pipeline.py imports
# HOLIDAY_DATES, RAMADAN_RANGES, and build_ramadan_dates() from here so that
# holiday/Ramadan logic is defined in one place only.

import numpy as np
import pandas as pd

from config import HOURLY_COMBINED_FILE, FEATURE_FILE

# UAE Public Holidays
# These are official RTA relevant public holidays where metro ridership
# behaves significantly differently from normal days. Eid Al Fitr, Eid Al Adha,
# National Day (Dec 1–2), and New Year see high leisure and event ridership.

HOLIDAY_DATES = {
    # 2024 holidays
    "2024-01-01",                                           # New Year's Day
    "2024-04-08", "2024-04-09", "2024-04-10",              # Eid Al Fitr
    "2024-06-15", "2024-06-16", "2024-06-17",              # Eid Al Adha
    "2024-07-07",                                           # Islamic New Year
    "2024-09-15",                                           # Prophet's Birthday
    "2024-12-01", "2024-12-02",                            # UAE National Day
    # 2025 holidays
    "2025-01-01",                                           # New Year's Day
    "2025-03-30", "2025-03-31", "2025-04-01", "2025-04-02",# Eid Al Fitr
    "2025-06-05", "2025-06-06", "2025-06-07", "2025-06-08",# Eid Al Adha
    "2025-09-05",                                           # Islamic New Year
    "2025-12-01", "2025-12-02",                            # UAE National Day
}

# Ramadan Periods
# During Ramadan, ridership patterns shift significantly:
#   - Morning peak (07–09) is suppressed as fasting hours reduce early commuting
#   - Late night (20–23) sees a surge due to Iftar gatherings and Taraweeh prayers
# Capturing this with a binary flag allows models to learn these patterns.

RAMADAN_RANGES = [
    ("2024-03-11", "2024-04-09"),   # Ramadan 2024
    ("2025-03-01", "2025-03-29"),   # Ramadan 2025
]


def build_ramadan_dates():
    """
    Expands RAMADAN_RANGES into a set of individual date strings.
    Returns a set for O(1) membership lookup when flagging each row.
    """
    dates = pd.DatetimeIndex([])
    for start, end in RAMADAN_RANGES:
        dates = dates.append(pd.date_range(start, end))
    return set(dates)


def main():
    #  Load combined hourly data 
    df = pd.read_csv(HOURLY_COMBINED_FILE)
    df["date"] = pd.to_datetime(df["date"])

    # Sort by line then chronologically — essential for correct lag/rolling calculations
    df = df.sort_values(["line_name", "date", "hour"]).reset_index(drop=True)

    # Calendar features 
    df["dow"]         = df["date"].dt.dayofweek          # 0=Monday, 6=Sunday
    df["is_weekend"]  = df["dow"].isin([5, 6]).astype(int) # Friday=5, Saturday=6 in UAE
    df["month"]       = df["date"].dt.month
    df["day"]         = df["date"].dt.day
    df["year"]        = df["date"].dt.year

    # Peak hours: morning rush (7–9am) and evening rush (4–7pm)
    df["is_peak_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    #  Cyclic time encodings 
    # Raw hour (0–23) is not cyclic . hour 23 and hour 0 are adjacent but
    # far apart. Sine/cosine encoding wraps the values into a
    # circle so models understand temporal proximity correctly.
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # UAE-specific calendar flags 
    df["is_holiday"] = df["date"].dt.strftime("%Y-%m-%d").isin(HOLIDAY_DATES).astype(int)

    ramadan_dates    = build_ramadan_dates()
    df["is_ramadan"] = df["date"].isin(ramadan_dates).astype(int)

    #  Lag features 
    # Lag features capture the most recent ridership values, the strongest
    # predictors of what ridership will be in the near future.

    # lag_1h:  ridership exactly 1 hour ago (same line)
    # lag_24h: ridership at the same hour yesterday (captures daily pattern)
    #          grouped by (line_name, hour) so the shift is by 1 day, not 1 row
    df["lag_1h"]  = df.groupby("line_name")["ridership"].shift(1)
    df["lag_24h"] = df.groupby(["line_name", "hour"])["ridership"].shift(1)

    #Rolling average features 
    # Rolling averages smooth out noise and capture recent trends.
    # We shift(1) BEFORE rolling to prevent data leakage, the current hour's
    # ridership must not contribute to its own rolling average.
    shifted_ridership = df.groupby("line_name")["ridership"].shift(1)

    # 3-hour rolling mean: captures short term momentum (like an ongoing event)
    df["roll_3h"] = (
        shifted_ridership.groupby(df["line_name"])
        .rolling(3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 24-hour rolling mean: captures the overall daily ridership level
    df["roll_24h"] = (
        shifted_ridership.groupby(df["line_name"])
        .rolling(24)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Drop rows with NaN lag/rolling values 
    # The first few rows per line will have NaN lags (no history yet).
    # These rows cannot be used for training and are removed.
    df = df.dropna(subset=["lag_1h", "lag_24h", "roll_3h", "roll_24h"]).reset_index(drop=True)

    # Convert date back to string for CSV storage
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    #Save 
    df.to_csv(FEATURE_FILE, index=False)
    print(f"Saved: {FEATURE_FILE} | rows={len(df)}")


if __name__ == "__main__":
    main()