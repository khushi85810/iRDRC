import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"]="Times New Roman"
plt.rcParams["font.size"]=12

os.makedirs("figures",exist_ok=True)

df=pd.read_csv("results/p1v_results.csv")

fig,ax1=plt.subplots(figsize=(6.4,4.5))

ax1.plot(
    df["P1v"],
    df["Average Throughput"],
    marker="s",
    linewidth=2.5,
    color="black",
    label="Throughput"
)

ax1.set_xlabel(r"$P_{1v}$")
ax1.set_ylabel("Average Throughput")

ax1.grid(True,linestyle="--",alpha=0.4)

ax2=ax1.twinx()

ax2.plot(
    df["P1v"],
    df["Miss Detection (%)"],
    marker="o",
    linewidth=2.5,
    linestyle="--",
    color="gray",
    label="Miss Detection"
)

ax2.set_ylabel("Miss Detection (%)")

lines1,labels1=ax1.get_legend_handles_labels()
lines2,labels2=ax2.get_legend_handles_labels()

ax1.legend(
    lines1+lines2,
    labels1+labels2,
    loc="best",
    frameon=True
)

plt.tight_layout()

plt.savefig(
    "figures/Fig3_Throughput_MissDetection_vs_P1v.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()