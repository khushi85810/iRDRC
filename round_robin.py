# Round Robin Baseline

import os
import sys
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs import IRDRCEnv

NUM_EPISODES = 100

env = IRDRCEnv()

results = []

for episode in range(NUM_EPISODES):

    obs, _ = env.reset()

    done = False

    step = 0

    while not done:

       
        # Round Robin Policy
        # 0 = Communication
        # 1 = Radar 

        action = step % 2

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        step += 1

    results.append({
        "episode": episode + 1,
        "reward": info["total_reward"],
        "throughput": info["total_throughput"],
        "detected": info["detected_events"],
        "missed": info["missed_events"],
        "overflow": info["total_overflow"]
    })

results = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results.to_csv(
    "results/round_robin_results.csv",
    index=False
)

print("=" * 60)
print("Round Robin Results")
print("=" * 60)

print(results.describe())