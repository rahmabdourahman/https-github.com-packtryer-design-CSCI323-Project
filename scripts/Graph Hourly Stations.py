import pandas as pd
import matplotlib.pyplot as plt


cleaned_file = 'results/Metro_Ridership_2026-01-10_00-00-00_cleaned.csv'
df = pd.read_csv(cleaned_file)

#Convert txn_time to datetime and get hour.
df['txn_time'] = pd.to_datetime(df['txn_time'], format='%H:%M:%S')
df['hour'] = df['txn_time'].dt.hour


#Count people going to each station by the hour.
station_hour_counts = df.groupby(['hour', 'end_location']).size().reset_index(name='count')

# Get the top 10 stations by total ridership
top_stations = df['end_location'].value_counts().head(10).index.tolist()

# Filter to only include top stations
station_hour_counts = station_hour_counts[station_hour_counts['end_location'].isin(top_stations)]

#Create a pivot table.
pivot_table = station_hour_counts.pivot(index='hour', columns='end_location', values='count').fillna(0)


#Create the graph.
plt.figure(figsize=(14, 8))
for station in pivot_table.columns:
    plt.plot(pivot_table.index, pivot_table[station], marker='o', label=station, linewidth=2)


plt.xlabel('Hour of Day', fontsize=12)
plt.ylabel('Number of People', fontsize=12)
plt.title('Metro Station Usage by Hour', fontsize=14, fontweight='bold')
plt.xticks(range(0, 24))
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
