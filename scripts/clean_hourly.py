import pandas as pd

YEAR = 2025

print("Loading cleaned daily dataset...")
daily_clean = pd.read_csv(f"daily_line_ridership_{YEAR}_clean.csv")

# Get valid dates
valid_dates = set(daily_clean["date"])

print("Valid dates count:", len(valid_dates))

# Clean hourly line dataset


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


# Clean hourly station dataset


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
