import pandas as pd
from pathlib import Path

YEAR = 2025
MIN_DAILY_THRESHOLD = 50000  

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "cleaned_data"

df = pd.read_csv(DATA_DIR / f"daily_line_ridership_{YEAR}.csv")

print("Original rows:", len(df))

# Identify incomplete days
incomplete = df[df["ridership"] < MIN_DAILY_THRESHOLD]

print("Incomplete days detected:")
print(incomplete)

# Remove incomplete days
df_clean = df[df["ridership"] >= MIN_DAILY_THRESHOLD]

print("Rows after cleaning:", len(df_clean))

df_clean.to_csv(DATA_DIR / f"daily_line_ridership_{YEAR}_clean.csv", index=False)

print("Cleaned dataset saved.")
