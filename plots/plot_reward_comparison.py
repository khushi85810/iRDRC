import os
import pandas as pd
import matplotlib.pyplot as plt

# Create figures folder
os.makedirs("figures", exist_ok=True)

# Load result files

dqn = pd.read_csv("results/dqn_results.csv").iloc[:100].copy()
qlearning = pd.read_csv("results/qlearning_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")

# Smooth reward

window = 20

dqn["reward"] = dqn["reward"].rolling(window, min_periods=1).mean()
qlearning["reward"] = qlearning["reward"].rolling(window, min_periods=1).mean()
rr["reward"] = rr["reward"].rolling(window, min_periods=1).mean()

# Plot

plt.figure(figsize=(7,5))

plt.plot(
    dqn["episode"],
    dqn["reward"],
    linewidth=2,
    label="Priority DQN"
)

plt.plot(
    qlearning["episode"],
    qlearning["reward"],
    linewidth=2,
    label="Q-Learning"
)

plt.plot(
    rr["episode"],
    rr["reward"],
    linewidth=2,
    label="Round Robin"
)

plt.xlabel("Episode", fontsize=13)
plt.ylabel("Average Reward", fontsize=13)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "figures/reward_comparison.png",
    dpi=300
)

plt.show()