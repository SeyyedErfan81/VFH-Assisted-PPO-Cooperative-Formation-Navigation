"""Redraw reported convergence totals; never infer or fabricate learning curves."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
with (root/"results/paper_training_summary.csv").open() as f:
    data=list(csv.DictReader(f))
values=[int(r["reported_interaction_steps"]) for r in data]
reduction=100*(1-values[1]/values[0])
fig,ax=plt.subplots(figsize=(7,4.4),layout="constrained")
bars=ax.barh(["Pure PPO","VFH-assisted PPO"],[v/1e6 for v in values],color=["#78899D","#087E83"])
ax.invert_yaxis()
for bar,val in zip(bars,values):
    ax.text(bar.get_width()+.04,bar.get_y()+bar.get_height()/2,f"{val:,}",va="center")
ax.set_xlim(0,3.05);ax.set_xlabel("Reported interaction steps (millions)")
ax.set_title(f"Reported convergence steps | {reduction:.1f}% reduction",loc="left",weight="bold")
ax.spines[["top","right","left"]].set_visible(False)
ax.grid(axis="x",alpha=.22);ax.set_axisbelow(True)
fig.text(.02,.015,"Source: paper Section 6.4. Redrawn totals, not new training data.",fontsize=8,color=".35")
fig.savefig(root/"results/reported_convergence.png",dpi=180)
