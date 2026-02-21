import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "cleaned_data"

INPUT = DATA_DIR / "hourly_line_ridership_combined.csv"
OUTPUT = DATA_DIR / "hourly_line_features_combined.csv"

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])

# Calendar basics 
df["dow"] = df["date"].dt.dayofweek              # Mon=0 ... Sun=6
df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)  
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["is_peak_hour"] = df["hour"].isin([7,8,9,16,17,18,19]).astype(int)

#  UAE holiday flags (2025) 
# New Year’s Day
# Ramadan start confirmed as March 1, 2025 
# Eid Al Fitr holiday announced (Mar 30–Apr 1, with possible extension to Apr 2)
# Eid Al Adha (June 6–8) and Arafat Day (June 5) 
# Prophet’s Birthday holiday announced for Sep 5, 2025
# Eid Al Etihad holiday announced for Dec 1–2, 2025

holiday_dates = set([
    "2025-01-01",                      # New Year
    "2025-03-30", "2025-03-31", "2025-04-01",  # Eid Al Fitr 
    "2025-04-02",                      # possible extension day 
    "2025-06-05",                      # Arafat Day 
    "2025-06-06", "2025-06-07", "2025-06-08",  # Eid Al Adha 
    "2025-09-05",                      # Prophet’s Birthday 
    "2025-12-01", "2025-12-02",         # Eid Al Etihad 
])

df["is_holiday"] = df["date"].dt.strftime("%Y-%m-%d").isin(holiday_dates).astype(int)

# Ramadan period 
ramadan = pd.date_range("2025-03-01", "2025-03-29")
df["is_ramadan"] = df["date"].isin(ramadan).astype(int)

#  Sort features 
df = df.sort_values(["line_name", "date", "hour"])

# previous hour ridership 
df["lag_1h"] = df.groupby("line_name")["ridership"].shift(1)

# previous day same hour 
df["lag_24h"] = df.groupby(["line_name", "hour"])["ridership"].shift(1)

# rolling means 
df["roll_3h"] = df.groupby("line_name")["ridership"].rolling(3).mean().reset_index(level=0, drop=True)
df["roll_24h"] = df.groupby("line_name")["ridership"].rolling(24).mean().reset_index(level=0, drop=True)

# Drop rows that don't have lag history yet
df = df.dropna(subset=["lag_1h", "lag_24h", "roll_3h", "roll_24h"])

df.to_csv(OUTPUT, index=False)
print(f"Saved: {OUTPUT} | rows={len(df)}")
