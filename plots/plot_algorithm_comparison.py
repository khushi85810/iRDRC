import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# Load data

dqn = pd.read_csv("results/dqn_results.csv")
q = pd.read_csv("results/qlearning_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")

# Compute averages

avg_reward = [
    dqn["reward"].mean(),
    q["reward"].mean(),
    rr["reward"].mean()
]

avg_throughput = [
    dqn["throughput"].mean(),
    q["throughput"].mean(),
    rr["throughput"].mean()
]

miss_rate = [
    100*dqn["missed"].sum()/(dqn["detected"].sum()+dqn["missed"].sum()),
    100*q["missed"].sum()/(q["detected"].sum()+q["missed"].sum()),
    100*rr["missed"].sum()/(rr["detected"].sum()+rr["missed"].sum())
]

algorithms = [
    "DQN",
    "Q-Learning",
    "Round Robin"
]

# Average Reward

plt.figure(figsize=(6,5))

plt.bar(algorithms, avg_reward)

plt.ylabel("Average Reward")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "figures/avg_reward_algorithms.png",
    dpi=300
)

# Throughput

plt.figure(figsize=(6,5))

plt.bar(algorithms, avg_throughput)

plt.ylabel("Average Throughput")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "figures/throughput_algorithms.png",
    dpi=300
)

# Miss Detection

plt.figure(figsize=(6,5))

plt.bar(algorithms, miss_rate)

plt.ylabel("Miss Detection (%)")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "figures/miss_detection_algorithms.png",
    dpi=300
)

plt.show()