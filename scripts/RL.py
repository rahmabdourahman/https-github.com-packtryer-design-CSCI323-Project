import numpy as np
import random
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load predicted demand file
df = pd.read_csv(RESULTS_DIR / "dynamic_schedule_recommendations_combined.csv")

actions = [2, 2.5, 3, 4, 5, 6, 8, 10]
states = 4

Q = np.zeros((states, len(actions)))

alpha = 0.1
gamma = 0.9
epsilon = 0.2

def demand_to_state(demand):
    if demand < 8000:
        return 0
    elif demand < 15000:
        return 1
    elif demand < 25000:
        return 2
    else:
        return 3

for episode in range(2000):
    for _, row in df.iterrows():

        demand = row["pred_next_hour"]
        state = demand_to_state(demand)

        if random.uniform(0,1) < epsilon:
            action_index = random.randint(0,len(actions)-1)
        else:
            action_index = np.argmax(Q[state])

        frequency = actions[action_index]
        trains_per_hour = 60 / frequency
        capacity = trains_per_hour * 696

        overcrowding = max(0, demand - capacity) * 5
        unused = max(0, capacity - demand)
        cost = trains_per_hour * 3

        reward = - (overcrowding + unused + cost)

        Q[state, action_index] = Q[state, action_index] + alpha * (
            reward + gamma * np.max(Q[state]) - Q[state, action_index]
        )

# Apply learned policy
optimized_freq = []

for _, row in df.iterrows():
    demand = row["pred_next_hour"]
    state = demand_to_state(demand)
    best_action = np.argmax(Q[state])
    optimized_freq.append(actions[best_action])

df["rl_recommended_frequency"] = optimized_freq
df.to_csv(RESULTS_DIR / "rl_optimized_schedule_combined.csv", index=False)

print("RL scheduling complete.")