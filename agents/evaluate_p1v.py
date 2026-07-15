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


# P1v values

P1v_values = np.arange(
    0.05,
    0.55,
    0.05
)

# Result Lists

reward_results = []

throughput_results = []

miss_results = []

# Evaluate for each P1v

NUM_EPISODES = 100

for p1v in P1v_values:

    print("=" * 50)
    print(f"Testing P1v = {p1v:.2f}")

    # Change probability
    configs.SPEED_BAD = p1v

    # Create a fresh environment
    env = IRDRCEnv()

    # Load model with new environment
    model = DQN.load(
        os.path.join(
            configs.MODEL_DIR,
            "irdrc_dqn"
        ),
        env=env
    )

    # Variables for this P1v
    total_reward = 0
    total_throughput = 0
    total_events = 0
    total_missed = 0

    for episode in range(NUM_EPISODES):

        state, _ = env.reset()

        done = False

        while not done:

            action, _ = model.predict(
                state,
                deterministic=True
            )

            state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

        # Collect statistics from this episode
        total_reward += info["total_reward"]

        total_throughput += info["total_throughput"]

        total_events += info["total_events"]

        total_missed += info["missed_events"]


    # Compute averages

    avg_reward = total_reward / NUM_EPISODES

    avg_throughput = total_throughput / NUM_EPISODES

    if total_events > 0:
        miss_rate = 100 * total_missed / total_events
    else:
        miss_rate = 0

    reward_results.append(avg_reward)

    throughput_results.append(avg_throughput)

    miss_results.append(miss_rate)

    print(
        f"Reward={avg_reward:.2f}, "
        f"Throughput={avg_throughput:.2f}, "
        f"Miss={miss_rate:.2f}%"
    )


results = pd.DataFrame({

    "P1v": P1v_values,

    "Average Reward": reward_results,

    "Average Throughput": throughput_results,

    "Miss Detection (%)": miss_results

})

results.to_csv(
    "results/p1v_results.csv",
    index=False
)

print(results)

print("\nResults saved to results/p1v_results.csv")