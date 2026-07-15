import os
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import DQN
import configs
from envs import IRDRCEnv

model = DQN.load(
    os.path.join(configs.MODEL_DIR, "irdrc_dqn")
)

env = IRDRCEnv()

NUM_EPISODES = 100

results = []

for episode in range(NUM_EPISODES):

    obs, _ = env.reset()

    done = False

    while not done:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

    results.append({
        "episode": episode + 1,
        "reward": info["total_reward"],
        "throughput": info["total_throughput"],
        "detected": info["detected_events"],
        "missed": info["missed_events"],
        "overflow": info["total_overflow"]
    })

df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

csv_path = "results/dqn_results.csv"

df.to_csv(csv_path, index=False)

print(df.describe())

print(f"\nResults saved to: {csv_path}")