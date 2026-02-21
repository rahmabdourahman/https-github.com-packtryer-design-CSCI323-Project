import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

# Combines 2024 and 2025 clean files into one dataset
# Train on 2024, test on 2025 in the model

print("Combining daily files...")
daily = pd.concat([
    pd.read_csv(DATA_DIR / "daily_line_ridership_24_clean.csv"),
    pd.read_csv(DATA_DIR / "daily_line_ridership_25_clean.csv")
]).sort_values(["line_name", "date"])
daily.to_csv(DATA_DIR / "daily_line_ridership_combined.csv", index=False)
print(f"  Saved: daily_line_ridership_combined.csv | rows={len(daily)}")

print("Combining hourly files...")
hourly = pd.concat([
    pd.read_csv(DATA_DIR / "hourly_line_ridership_24_clean.csv"),
    pd.read_csv(DATA_DIR / "hourly_line_ridership_25_clean.csv")
]).sort_values(["line_name", "date", "hour"])
hourly.to_csv(DATA_DIR / "hourly_line_ridership_combined.csv", index=False)
print(f"  Saved: hourly_line_ridership_combined.csv | rows={len(hourly)}")

print("Done.")