"""
Final Figure 5: Across-module compressibility.
  A: Correlation heatmap (Direct, parity M=60)
  B: Correlation heatmap (g-net, parity M=60)
  C: Weight traces (Direct)
  D: Weight traces (g-net)
  E: Combined rank-90 bar chart (parity + DMS)

Layout uses subplot_mosaic matching the original:
    CCCBBBBAAA
    FFFEEEEAAA
"""
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "notebooks"))

from met_brewer import met_brew

colors_nizami = met_brew('Nizami', n=7, brew_type="continuous")
cmap_nizami = LinearSegmentedColormap.from_list('Nizami_r', colors_nizami[::-1], N=50)

colors_hokusai = met_brew('Hokusai1', n=7, brew_type="continuous")
cmap_hokusai = LinearSegmentedColormap.from_list('Hokusai_r', colors_hokusai[::-1], N=50)

colors_hiroshige = met_brew('Hiroshige', n=4, brew_type="continuous")

CTRL_COLOR = "#305864"
HNET_COLOR = "#893c2e"

mpl.rcParams.update({
    "font.family": "serif", "font.size": 17,
    "axes.titlesize": 18, "axes.labelsize": 17,
    "xtick.labelsize": 17, "ytick.labelsize": 17,
    "legend.fontsize": 17, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

# ── Load data ────────────────────────────────────────────────────────

with open(project_root / "notebooks" / "parity_pickles" / "pickles" / "compression_df_all.pkl", "rb") as f:
    parity_df = pickle.load(f)
parity_df = parity_df[parity_df['NET_SIZE'] <= 80]

with open(project_root / "notebooks" / "pickles" / "compression_df_dms.pkl", "rb") as f:
    dms_df = pickle.load(f)

# Match original Figure 5: iloc[0] = control M=80, iloc[-1] = hypernet M=80
ctrl_row = parity_df.iloc[0]   # control, M=80
hnet_row = parity_df.iloc[-1]  # hypernet, M=80
print(f"Panel A-D data: ctrl={ctrl_row['exp_name']} M={ctrl_row['NET_SIZE']}, "
      f"hnet={hnet_row['exp_name']} M={hnet_row['NET_SIZE']}")

NWF = ctrl_row['weight_array']  # (60, 60, 29)
HWF = hnet_row['weight_array']

NWF_flat = NWF.reshape(-1, NWF.shape[-1])  # (3600, 29)
HWF_flat = HWF.reshape(-1, HWF.shape[-1])

HN_max = 29

# ── Plot ─────────────────────────────────────────────────────────────

fig = plt.figure(constrained_layout=True, figsize=(16, 5.8))
axes = fig.subplot_mosaic(
    """
    CCCBBBBAAA
    FFFEEEEAAA
    """
)

# Panels C, F: Correlation heatmaps
im_C = axes['C'].imshow(np.corrcoef(NWF_flat.T), cmap=cmap_hokusai, vmax=1.0)
axes['C'].set_ylabel('Pre Module')
axes['C'].set_title('Direct', fontsize=14)

im_F = axes['F'].imshow(np.corrcoef(HWF_flat.T), cmap=cmap_hokusai, vmax=1.0)
axes['F'].set_title('Indirect', fontsize=14)
axes['F'].set_ylabel('Pre Module')
axes['F'].set_xlabel('Post Module')

cb_C = plt.colorbar(im_C, ax=axes['C'], shrink=0.97, pad=0.04)
cb_C.set_label("Correlation", rotation=90, fontsize=14)
cb_C.ax.yaxis.set_label_position('left')

cb_F = plt.colorbar(im_F, ax=axes['F'], shrink=0.97, pad=0.04)
cb_F.set_label("Correlation", rotation=90, fontsize=14)
cb_F.ax.yaxis.set_label_position('left')

# Panels B, E: Weight traces
axes['B'].plot(NWF_flat[:30, :HN_max].T, CTRL_COLOR, alpha=0.74)
axes['B'].axhline(y=0, linestyle='--', linewidth=2., color='k', alpha=0.8)
axes['B'].set_xlabel('Module')
axes['B'].set_ylabel(r'$W^F$')
axes['B'].set_title('Direct', fontsize=14)

axes['E'].plot(HWF_flat[:30, :HN_max].T, HNET_COLOR, alpha=0.74)
axes['E'].axhline(y=0, linestyle='--', linewidth=2., color='k', alpha=0.8)
axes['E'].set_xlabel('Module')
axes['E'].set_ylabel(r'$W^F$')
axes['E'].set_title('Indirect', fontsize=14)

# Panel A: Combined rank-90 bar chart (parity + DMS)
M_sizes = [20, 40, 60, 80]
conditions = [
    ("Parity Direct",  parity_df, "control",  "#305864", "///"),
    ("Parity Indirect",   parity_df, "hypernet", "#893c2e", "///"),
    ("DMS Direct",     dms_df,    "control",  "#80B0C0", ""),
    ("DMS Indirect",      dms_df,    "hypernet", "#E09080", ""),
]

x = np.arange(len(M_sizes))
width = 0.18
n_cond = len(conditions)

for i, (label, df, exp, color, hatch) in enumerate(conditions):
    means, sems = [], []
    for M in M_sizes:
        subset = df[(df['NET_SIZE'] == M) & (df['exp_name'] == exp)]
        vals = subset['svd_temporal_rank90'].values
        means.append(np.mean(vals))
        sems.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
    offset = (i - (n_cond - 1) / 2) * width
    axes['A'].bar(x + offset, means, width, yerr=sems, capsize=3,
                  color=color, hatch=hatch, edgecolor='white',
                  alpha=0.85, label=label)

axes['A'].set_xticks(x)
axes['A'].set_xticklabels([str(m) for m in M_sizes])
axes['A'].set_xlabel("Module Size")
axes['A'].set_ylabel("Dimensionality (SVD rank-90)")
axes['A'].set_ylim(0, 32)
axes['A'].legend(loc='upper left', fontsize=9, ncol=1)
axes['A'].grid(False)

# Panel labels
axes['C'].text(-0.45, 1.05, 'A', fontsize=18, weight='bold', transform=axes['C'].transAxes)
axes['F'].text(-0.45, 1.05, 'B', fontsize=18, weight='bold', transform=axes['F'].transAxes)
axes['B'].text(-0.05, 1.05, 'C', fontsize=18, weight='bold', transform=axes['B'].transAxes)
axes['E'].text(-0.05, 1.05, 'D', fontsize=18, weight='bold', transform=axes['E'].transAxes)
axes['A'].text(-0.05, 1.07, 'E', fontsize=18, weight='bold', transform=axes['A'].transAxes)

sns.despine()

out = project_root / "notebooks" / "Final_Figure_5.pdf"
plt.savefig(out)
print(f"Saved: {out}")
plt.show()
