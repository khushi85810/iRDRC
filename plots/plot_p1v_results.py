import pandas as pd
import matplotlib.pyplot as plt

# Load results

df = pd.read_csv("results/p1v_results.csv")

# Figure 1 Average Reward vs P1v

plt.figure(figsize=(7,5))

plt.plot(
    df["P1v"],
    df["Average Reward"],
    marker="o",
    linewidth=2
)

plt.xlabel(r"$P_{1v}$")
plt.ylabel("Average Reward")

plt.grid(True)

plt.tight_layout()

plt.savefig("figures/average_reward_vs_p1v.png", dpi=300)

plt.show()

# Figure 2 Throughput & Miss Detection vs P1v

fig, ax1 = plt.subplots(figsize=(7,5))

# Throughput

ax1.plot(
    df["P1v"],
    df["Average Throughput"],
    marker="o",
    linewidth=2,
    label="Throughput"
)

ax1.set_xlabel(r"$P_{1v}$")
ax1.set_ylabel("Throughput")

ax1.grid(True)

# Second axis

ax2 = ax1.twinx()

ax2.plot(
    df["P1v"],
    df["Miss Detection (%)"],
    marker="s",
    linewidth=2,
    label="Miss Detection"
)

ax2.set_ylabel("Miss Detection (%)")

plt.tight_layout()

plt.savefig(
    "figures/throughput_vs_miss_detection.png",
    dpi=300
)

plt.show()