import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

dqn = pd.read_csv("results/dqn_results.csv").iloc[:100].copy()
q = pd.read_csv("results/qlearning_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")

window = 20

dqn["throughput"] = dqn["throughput"].rolling(window, min_periods=1).mean()
q["throughput"] = q["throughput"].rolling(window, min_periods=1).mean()
rr["throughput"] = rr["throughput"].rolling(window, min_periods=1).mean()

plt.figure(figsize=(7,5))

plt.plot(range(1,101), dqn["throughput"], linewidth=2, label="Priority DQN")
plt.plot(range(1,101), q["throughput"], linewidth=2, label="Q-Learning")
plt.plot(range(1,101), rr["throughput"], linewidth=2, label="Round Robin")

plt.xlabel("Episode")
plt.ylabel("Average Throughput")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "figures/throughput_comparison.png",
    dpi=300
)

plt.show()