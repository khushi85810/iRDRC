import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

dqn = pd.read_csv("results/dqn_results.csv").iloc[:100].copy()
q = pd.read_csv("results/qlearning_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")

window = 20

dqn["missed"] = dqn["missed"].rolling(window, min_periods=1).mean()
q["missed"] = q["missed"].rolling(window, min_periods=1).mean()
rr["missed"] = rr["missed"].rolling(window, min_periods=1).mean()

plt.figure(figsize=(7,5))

plt.plot(range(1,101), dqn["missed"], linewidth=2, label="Priority DQN")
plt.plot(range(1,101), q["missed"], linewidth=2, label="Q-Learning")
plt.plot(range(1,101), rr["missed"], linewidth=2, label="Round Robin")

plt.xlabel("Episode")
plt.ylabel("Missed Events")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "figures/miss_detection_comparison.png",
    dpi=300
)

plt.show()