import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("results/training_metrics.csv")

# Smooth curve

df["reward_smooth"] = df["reward"].rolling(
    window=50,
    min_periods=1
).mean()

plt.figure(figsize=(7,5))

plt.plot(
    df["episode"],
    df["reward_smooth"],
    linewidth=2
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "figures/Figure1_TotalReward_vs_Episode.png",
    dpi=300
)
