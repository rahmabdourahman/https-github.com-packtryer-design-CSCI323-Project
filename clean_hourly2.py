"""
Filters hourly ridership datasets to only retain rows whose dates appear in
the cleaned daily dataset produced by validate_daily.py.

This ensures consistency between the daily and hourly data, if a day was
flagged as incomplete and removed from the daily file, all hourly records for
that day are also removed here. This prevents the model from training on
partial day hourly patterns that would not reflect real ridership behaviour.

Inputs:
    daily_line_ridership_{YEAR}_clean.csv     — output of validate_daily.py
    hourly_line_ridership_{YEAR}.csv          — raw hourly ridership by line
    hourly_station_ridership_{YEAR}.csv       — raw hourly ridership by station

Outputs:
    hourly_line_ridership_{YEAR}_clean.csv    — cleaned hourly line data
    hourly_station_ridership_{YEAR}_clean.csv — cleaned hourly station data
"""

import pandas as pd

#Configuration

# Year to process — change to 2024 or 2025 as needed
YEAR = 2025

#Load valid dates from cleaned daily dataset

print("Loading cleaned daily dataset...")
daily_clean = pd.read_csv(f"daily_line_ridership_{YEAR}_clean.csv")

# Extract the set of valid dates — only hours on these dates will be kept.
# Using a set for O(1) membership lookup when filtering large hourly files.
valid_dates = set(daily_clean["date"])

print("Valid dates count:", len(valid_dates))

# Clean hourly line dataset 

# The hourly line file contains ridership broken down by metro line and hour.
# We keep only rows whose date exists in the validated daily dataset.
print("Cleaning hourly line dataset...")
hourly_line = pd.read_csv(f"hourly_line_ridership_{YEAR}.csv")

hourly_line_clean = hourly_line[
    hourly_line["date"].isin(valid_dates)
]

hourly_line_clean.to_csv(
    f"hourly_line_ridership_{YEAR}_clean.csv",
    index=False
)

print("Hourly line cleaned.")

#Clean hourly station dataset 

# The hourly station file contains ridership broken down by individual station
# and hour. Same filtering logic applies, remove any incomplete dates.
print("Cleaning hourly station dataset...")
hourly_station = pd.read_csv(f"hourly_station_ridership_{YEAR}.csv")

hourly_station_clean = hourly_station[
    hourly_station["date"].isin(valid_dates)
]

hourly_station_clean.to_csv(
    f"hourly_station_ridership_{YEAR}_clean.csv",
    index=False
)

print("Hourly station cleaned.")

print("All hourly datasets cleaned successfully.")