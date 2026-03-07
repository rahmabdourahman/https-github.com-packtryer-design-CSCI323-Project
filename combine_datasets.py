import pandas as pd

# Combines 2024 and 2025 clean files into one dataset
# Train on 2024, test on 2025 in the model

print("Combining daily files...")
daily = pd.concat([
    pd.read_csv("daily_line_ridership_24_clean.csv"),
    pd.read_csv("daily_line_ridership_25_clean.csv")
]).sort_values(["line_name", "date"])
daily.to_csv("daily_line_ridership_combined.csv", index=False)
print(f"  Saved: daily_line_ridership_combined.csv | rows={len(daily)}")

print("Combining hourly files...")
hourly = pd.concat([
    pd.read_csv("hourly_line_ridership_24_clean.csv"),
    pd.read_csv("hourly_line_ridership_25_clean.csv")
]).sort_values(["line_name", "date", "hour"])
hourly.to_csv("hourly_line_ridership_combined.csv", index=False)
print(f"  Saved: hourly_line_ridership_combined.csv | rows={len(hourly)}")

print("Done.")