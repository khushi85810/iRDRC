import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# Load Results

dqn = pd.read_csv("results/dqn_results.csv")
rr = pd.read_csv("results/round_robin_results.csv")
ql = pd.read_csv("results/qlearning_results.csv")

WINDOW = 10

# Helper Function

def smooth(series):
    return series.rolling(window=WINDOW, min_periods=1).mean()

# Plot Function

def make_plot(metric, ylabel, filename):

    plt.figure(figsize=(8,5))

    plt.plot(
        dqn["episode"],
        smooth(dqn[metric]),
        label="DQN",
        linewidth=2
    )

    plt.plot(
        ql["episode"],
        smooth(ql[metric]),
        label="Q-Learning",
        linewidth=2
    )

    plt.plot(
        rr["episode"],
        smooth(rr[metric]),
        label="Round Robin",
        linewidth=2
    )

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(ylabel)

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(f"figures/{filename}")

    plt.close()

# Generate Figures

make_plot(
    "reward",
    "Average Reward",
    "reward_comparison.png"
)

make_plot(
    "throughput",
    "Throughput",
    "throughput_comparison.png"
)

make_plot(
    "detected",
    "Detected Events",
    "detection_comparison.png"
)

make_plot(
    "missed",
    "Missed Events",
    "missed_comparison.png"
)

make_plot(
    "overflow",
    "Overflow",
    "overflow_comparison.png"
)

print("="*60)
print("Comparison Figures Saved")
print("="*60)








