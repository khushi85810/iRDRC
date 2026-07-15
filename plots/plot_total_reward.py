import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("results/training_metrics.csv")

df["Reward"] = df["reward"].rolling(window=20, min_periods=1).mean()

plt.figure(figsize=(6.2,4.4))

plt.plot(
    df["episode"],
    df["Reward"],
    linewidth=2.5,
    color="black"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    "figures/Fig1_TotalReward_vs_Episode.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()