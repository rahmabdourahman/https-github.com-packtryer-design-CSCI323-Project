"""
Cleans the raw daily ridership CSV for a given year by removing incomplete
days, defined as days where total ridership falls below a minimum threshold.

Incomplete days typically occur when the RTA data export was cut off midday
 or when a service disruption caused
abnormally low counts. Keeping them would distort daily averages and introduce
noise into downstream feature engineering and model training.

Input:  daily_line_ridership_{YEAR}.csv
Output: daily_line_ridership_{YEAR}_clean.csv
"""

import pandas as pd

# Configuration 

# Year to process — change to 2024 or 2025 as needed
YEAR = 2025

# Minimum total ridership for a day to be considered complete.
# Days below this threshold are assumed to be partial records and are removed.
MIN_DAILY_THRESHOLD = 50000

# Load raw daily data 

df = pd.read_csv(f"daily_line_ridership_{YEAR}.csv")

print("Original rows:", len(df))

#Identify incomplete days

# Any day with total ridership below the threshold is flagged as incomplete.
# These are typically the first or last day of the dataset where the export
# was truncated, or days with known service disruptions.
incomplete = df[df["ridership"] < MIN_DAILY_THRESHOLD]

print("Incomplete days detected:")
print(incomplete)

#Remove incomplete days 

# Keep only rows where ridership meets or exceeds the threshold.
df_clean = df[df["ridership"] >= MIN_DAILY_THRESHOLD]

print("Rows after cleaning:", len(df_clean))

#Save cleaned dataset 

# The cleaned CSV is used downstream by clean_hourly.py to filter hourly data
# to only those dates that have complete daily records.
df_clean.to_csv(f"daily_line_ridership_{YEAR}_clean.csv", index=False)

print("Cleaned dataset saved.")