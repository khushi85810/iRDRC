import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"]="Times New Roman"
plt.rcParams["font.size"]=12

os.makedirs("figures",exist_ok=True)

df=pd.read_csv("results/p1v_results.csv")

plt.figure(figsize=(6.2,4.4))

plt.plot(
    df["P1v"],
    df["Average Reward"],
    marker="o",
    linewidth=2.5,
    markersize=6,
    color="black"
)

plt.xlabel(r"$P_{1v}$")
plt.ylabel("Average Reward")

plt.grid(True,linestyle="--",alpha=0.4)

plt.tight_layout()

plt.savefig(
    "figures/Fig2_AverageReward_vs_P1v.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()