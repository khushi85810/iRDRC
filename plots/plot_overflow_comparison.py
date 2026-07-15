import os
import pandas as pd
import matplotlib.pyplot as plt

# Create figures folder
os.makedirs("figures", exist_ok=True)

# Load result files

dqn = pd.read_csv("results/dqn_results.csv").iloc[:100].copy()
qlearning = pd.read_csv("results/qlearning_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")

# Smooth overflow

window = 20

dqn["overflow"] = dqn["overflow"].rolling(window, min_periods=1).mean()
qlearning["overflow"] = qlearning["overflow"].rolling(window, min_periods=1).mean()
rr["overflow"] = rr["overflow"].rolling(window, min_periods=1).mean()

# Plot

plt.figure(figsize=(7,5))

plt.plot(
    range(1, len(dqn)+1),
    dqn["overflow"],
    linewidth=2,
    label="Priority DQN"
)

plt.plot(
    range(1, len(qlearning)+1),
    qlearning["overflow"],
    linewidth=2,
    label="Q-Learning"
)

plt.plot(
    range(1, len(rr)+1),
    rr["overflow"],
    linewidth=2,
    label="Round Robin"
)

plt.xlabel("Episode", fontsize=13)
plt.ylabel("Average Queue Overflow", fontsize=13)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "figures/overflow_comparison.png",
    dpi=300
)

plt.show()