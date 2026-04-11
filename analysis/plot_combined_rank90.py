"""
Combined rank-90 bar chart: Parity + DMS in one plot.
4 groups (M=20,40,60,80), each with 4 bars:
  Parity Direct, Parity G-net, DMS Direct, DMS G-net
"""
import sys
import pickle
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# ── Load pickles ─────────────────────────────────────────────────────

pickles_dir = project_root / "notebooks" / "pickles"

dms_pkl = pickles_dir / "compression_df_dms.pkl"
parity_pkl = pickles_dir / "compression_df_all.pkl"
if not parity_pkl.exists():
    parity_pkl = project_root / "notebooks" / "parity_pickles" / "pickles" / "compression_df_all.pkl"

with open(dms_pkl, 'rb') as f:
    dms_df = pickle.load(f)

with open(parity_pkl, 'rb') as f:
    parity_df = pickle.load(f)
parity_df = parity_df[parity_df['NET_SIZE'] <= 80]

# ── Plot style ───────────────────────────────────────────────────────

mpl.rcParams.update({
    "font.family": "serif", "font.size": 14,
    "axes.titlesize": 14, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 11, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

# ── Compute stats ────────────────────────────────────────────────────

M_sizes = [20, 40, 60, 80]

# 4 conditions: parity-direct, parity-gnet, dms-direct, dms-gnet
conditions = [
    ("Parity Direct",  parity_df, "control",  "#B2182B", "///"),
    ("Parity G-net",   parity_df, "hypernet", "#2166AC", "///"),
    ("DMS Direct",     dms_df,    "control",  "#E08080", ""),
    ("DMS G-net",      dms_df,    "hypernet", "#80B0E0", ""),
]

fig, ax = plt.subplots(figsize=(8, 5))

n_cond = len(conditions)
width = 0.18
x = np.arange(len(M_sizes))

for i, (label, df, exp, color, hatch) in enumerate(conditions):
    means, sems = [], []
    for M in M_sizes:
        subset = df[(df['NET_SIZE'] == M) & (df['exp_name'] == exp)]
        vals = subset['svd_temporal_rank90'].values
        means.append(np.mean(vals))
        sems.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
    offset = (i - (n_cond - 1) / 2) * width
    ax.bar(x + offset, means, width, yerr=sems, capsize=3,
           color=color, hatch=hatch, edgecolor='white',
           alpha=0.85, label=label)

ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in M_sizes])
ax.set_xlabel("Module size (M)")
ax.set_ylabel("SVD rank-90")
ax.legend(loc='upper left', ncol=2)

plt.tight_layout()
out = project_root / "notebooks" / "Combined_Rank90.pdf"
plt.savefig(out)
print(f"Saved: {out}")
plt.show()
