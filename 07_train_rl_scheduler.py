# Trains a Q-Learning Reinforcement Learning agent to learn the optimal
# train frequency scheduling policy for the Dubai Metro.
#
# Unlike the supervised models in scripts 05 and 06 which learn from labelled
# examples, the RL agent learns by interacting with the environment — it tries
# different scheduling actions, receives rewards or penalties, and gradually
# improves its policy through trial and error.
#
#   - The agent maintains a Q-table: Q[state][action] = expected future reward
#   - At each step it either explores (random action) or exploits (best known action)
#   - After each action it updates the Q-table using the equation:
#       Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
#   - Over 500 episodes it learns which actions maximise long term reward
#
# State space: (line_name, hour_bucket, crowd_level) = 2 × 4 × 3 = 24 states
# Actions:     Reduce Frequency | Maintain Frequency | Add Train
# Rewards:     defined by REWARD_MATRIX based on crowd level and chosen action
# Input:  hourly_line_features_combined.csv
# Output: rl_policy.pkl, rl_qtable.pkl,
#         rl_training_curve.csv, rl_policy_summary.csv


import joblib
import numpy as np
import pandas as pd
from collections import defaultdict

from config import (
    ACTIONS,
    FEATURE_FILE,
    OUTPUTS_DIR,
    RL_POLICY_FILE,
    RL_QTABLE_FILE,
    TRAIN_YEAR,
)
from utils import add_timestamp, hour_to_bucket

# Hyperparameters
# These control how the Q Learning agent learns.
ALPHA         = 0.1    # learning rate — how much each new experience updates Q values
                       # (0 = never learn, 1 = overwrite completely)
GAMMA         = 0.9    # discount factor — how much future rewards are valued vs immediate
                       # (0 = only care about now, 1 = value future equally)
EPSILON_START = 1.0    # initial exploration rate — start fully random to discover all states
EPSILON_END   = 0.05   # minimum exploration rate — always keep 5% exploration even when trained
EPSILON_DECAY = 0.995  # multiply epsilon by this after each episode (gradual shift to exploitation)
EPISODES      = 500    # number of full passes through the training data



# Reward matrix
# Defines the immediate reward the agent receives for each (crowd_level, action) pair.
# The agent learns to maximise total reward over time  so these values shape its policy.
#
#   Low crowd + Reduce Frequency  , +6  (efficient, fewer empty trains)
#   Low crowd + Add Train         , -4  (wasteful, unnecessary capacity)
#   High crowd + Add Train        , +8  (correct response, reduces overcrowding)
#   High crowd + Reduce Frequency , -10 (dangerous, makes overcrowding worse)
REWARD_MATRIX = {
    0: {"Reduce Frequency":  6,  "Maintain Frequency":  3,  "Add Train": -4},  # Low crowd
    1: {"Reduce Frequency": -3,  "Maintain Frequency":  5,  "Add Train":  2},  # Medium crowd
    2: {"Reduce Frequency": -10, "Maintain Frequency": -2,  "Add Train":  8},  # High crowd
}


def reward_function(crowd_level: int, action: str) -> float:
    """Returns the immediate reward for taking an action in a given crowd state."""
    return REWARD_MATRIX[int(crowd_level)][action]


def epsilon_greedy(q_table: dict, state: tuple, epsilon: float) -> str:
    """
    Epsilon greedy action selection — the core exploration/exploitation trademoff.

    With probability epsilon:  choose a random action (EXPLORE)
       Discovers new states and actions the agent hasn't tried before
    With probability 1-epsilon: choose the best known action (EXPLOIT)
       Uses what the agent has already learned

    If the state has never been seen before, always explore (no Q-values yet).
    As training progresses, epsilon decays so the agent exploits more.
    """
    if np.random.rand() < epsilon or state not in q_table:
        return np.random.choice(ACTIONS)   # explore
    return max(q_table[state], key=q_table[state].get)  # exploit


def main():
    # Load training data 
    df = pd.read_csv(FEATURE_FILE)
    df = add_timestamp(df)

    # Use only 2024 training data — the agent learns from historical patterns
    df = df[df["year"] == TRAIN_YEAR].copy()
    df = df.sort_values(["line_name", "timestamp"]).reset_index(drop=True)

    #Compute crowd level labels 
    # Same percentile based labelling as the classifier script.
    # Thresholds computed only on training data to prevent leakage.
    thresholds = (
        df.groupby("line_name")["ridership"]
        .quantile([0.33, 0.67])
        .unstack()
        .rename(columns={0.33: "p33", 0.67: "p67"})
        .reset_index()
    )
    df = df.merge(thresholds, on="line_name", how="left")

    def label(row):
        if row["ridership"] <= row["p33"]:
            return 0
        elif row["ridership"] <= row["p67"]:
            return 1
        return 2

    df["crowd_level"] = df.apply(label, axis=1)

    #  Initialise Q-table 
    # defaultdict initialises every new state with Q-values of 0.0 for all actions.
    # Q-table structure: {(line, hour_bucket, crowd_level): {action: Q-value}}
    q_table = defaultdict(lambda: {a: 0.0 for a in ACTIONS})

    epsilon         = EPSILON_START
    episode_rewards = []
    epsilon_history = []

    np.random.seed(42)  # reproducibility

    print(f"Training Q-Learning agent for {EPISODES} episodes ...")
    print(f"  α={ALPHA}  γ={GAMMA}  ε: {EPSILON_START} → {EPSILON_END}  decay={EPSILON_DECAY}")

    # Training loop 
    for episode in range(EPISODES):
        total_reward = 0.0

        # Process each metro line separately, states are per line
        for _line_name, group in df.groupby("line_name"):
            group = group.sort_values("timestamp").reset_index(drop=True)

            # Step through every consecutive hour pair in the training data
            for i in range(len(group) - 1):
                current = group.iloc[i]
                nxt     = group.iloc[i + 1]

                # Current state: (line, time bucket, crowd level)
                state = (
                    current["line_name"],
                    hour_to_bucket(int(current["hour"])),
                    int(current["crowd_level"]),
                )
                # Next state: what the environment transitions to
                next_state = (
                    nxt["line_name"],
                    hour_to_bucket(int(nxt["hour"])),
                    int(nxt["crowd_level"]),
                )

                # Select action using epsilon-greedy policy
                action = epsilon_greedy(q_table, state, epsilon)

                # Get immediate reward for this (state, action) pair
                reward = reward_function(int(current["crowd_level"]), action)

                # Q-Learning Bellman Update
                # Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
                #
                # the difference between
                # what we expected (old Q-value) and what we actually got
                # (reward + discounted best future Q-value).
                old_q       = q_table[state][action]
                best_next_q = max(q_table[next_state].values())
                q_table[state][action] = old_q + ALPHA * (
                    reward + GAMMA * best_next_q - old_q
                )

                total_reward += reward

        # Decay epsilon after each full episode, gradually shift from exploration to exploitation
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        episode_rewards.append(total_reward)
        epsilon_history.append(epsilon)

        # Print progress every 100 episodes
        if (episode + 1) % 100 == 0:
            recent_avg = np.mean(episode_rewards[-100:])
            print(f"  Episode {episode+1:>4}/{EPISODES}  "
                  f"avg_reward(last 100)={recent_avg:>10.1f}  ε={epsilon:.4f}")

    # Extract greedy policy
    # For each state, pick the action with the highest Q value.
    # This is the final policy the inference pipeline will use.
    policy = {
        state: max(scores, key=scores.get)
        for state, scores in q_table.items()
    }

    #Save model artefacts 
    joblib.dump(policy, RL_POLICY_FILE)     # the greedy policy: state, best action
    joblib.dump(dict(q_table), RL_QTABLE_FILE)  # full Q table for analysis

    # Training curve — useful for showing convergence 
    curve_df = pd.DataFrame({
        "episode":          range(1, EPISODES + 1),
        "total_reward":     episode_rewards,
        "epsilon":          epsilon_history,
        "rolling_avg_100":  pd.Series(episode_rewards).rolling(100, min_periods=1).mean().values,
    })
    curve_path = OUTPUTS_DIR / "rl_training_curve.csv"
    curve_df.to_csv(curve_path, index=False)

    # Human readable policy summary — shows recommended action and Q values per state
    LABEL_MAP = {0: "Low", 1: "Medium", 2: "High"}
    policy_rows = []
    for (line, bucket, crowd_int), action in sorted(policy.items()):
        q_vals = q_table[(line, bucket, crowd_int)]
        policy_rows.append({
            "line":               line,
            "hour_bucket":        bucket,
            "crowd_level":        LABEL_MAP.get(crowd_int, str(crowd_int)),
            "recommended_action": action,
            "q_add_train":        round(q_vals.get("Add Train", 0), 4),
            "q_maintain":         round(q_vals.get("Maintain Frequency", 0), 4),
            "q_reduce":           round(q_vals.get("Reduce Frequency", 0), 4),
        })
    policy_df   = pd.DataFrame(policy_rows).sort_values(["line", "hour_bucket", "crowd_level"])
    policy_path = OUTPUTS_DIR / "rl_policy_summary.csv"
    policy_df.to_csv(policy_path, index=False)

    #Print summary 
    print(f"\nTraining complete.")
    print(f"  States learned : {len(policy)}")
    print(f"  Final epsilon  : {epsilon:.4f}")
    print(f"  Avg reward (last 100 episodes): {np.mean(episode_rewards[-100:]):.1f}")
    print(f"\nOptimal Policy:")
    print(policy_df.to_string(index=False))
    print(f"\nSaved policy        : {RL_POLICY_FILE}")
    print(f"Saved Q-table       : {RL_QTABLE_FILE}")
    print(f"Saved training curve: {curve_path}")
    print(f"Saved policy summary: {policy_path}")


if __name__ == "__main__":
    main()