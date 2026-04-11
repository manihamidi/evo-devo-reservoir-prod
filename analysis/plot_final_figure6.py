"""
Final Figure 6: Within-module compressibility.
  Panel A: Clustered weight heatmaps (Direct vs g-net, parity M=60, layer=20)
  Panel B: Combined layerwise SVD by method (Direct left, Indirect right)
           with parity=solid, DMS=dash-dot, zoom indicator

Layout: top row = heatmaps, bottom row = layerwise SVD (2 panels side-by-side)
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
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, to_hex
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "notebooks"))

from met_brewer import met_brew

colors_hiroshige = met_brew('Hiroshige', n=4, brew_type="continuous")
cmap_hiroshige = LinearSegmentedColormap.from_list('Hiroshige4', colors_hiroshige, N=400)

colors_nizami = met_brew('Nizami', n=566, brew_type="continuous")
cmap_nizami = LinearSegmentedColormap.from_list('Nizami_r', colors_nizami[::-1], N=400)

M_RANGE = [20, 40, 60, 80]
m_colors = {M: c for M, c in zip(M_RANGE, colors_hiroshige)}

mpl.rcParams.update({
    "font.family": "serif", "font.size": 17,
    "axes.titlesize": 18, "axes.labelsize": 17,
    "xtick.labelsize": 17, "ytick.labelsize": 17,
    "legend.fontsize": 14, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

# ── Load data ────────────────────────────────────────────────────────

with open(project_root / "notebooks" / "parity_pickles" / "pickles" / "compression_df_all.pkl", "rb") as f:
    parity_df = pickle.load(f)
parity_df = parity_df[parity_df['NET_SIZE'] <= 80]

with open(project_root / "notebooks" / "pickles" / "compression_df_dms.pkl", "rb") as f:
    dms_df = pickle.load(f)


# ── Heatmap helpers ──────────────────────────────────────────────────

def get_clustered_order(W, method='average', metric='cosine'):
    g = sns.clustermap(W, method=method, metric=metric, cmap="vlag",
                       xticklabels=False, yticklabels=False, figsize=(1, 1))
    plt.close(g.fig)
    return g.dendrogram_row.reordered_ind, g.dendrogram_col.reordered_ind


def plot_weight_heatmap(ax, W, title="", cmap=None, cbar_ax=None):
    row_order, col_order = get_clustered_order(W)
    W_ordered = W[np.ix_(row_order, col_order)]
    sns.heatmap(W_ordered, ax=ax, cmap=cmap or cmap_nizami, center=0.0,
                xticklabels=False, yticklabels=False,
                cbar_ax=cbar_ax, cbar=True,
                cbar_kws={'orientation': 'horizontal'})
    ax.set_title(title)


# ── Layerwise SVD helper ─────────────────────────────────────────────

def get_layerwise_stats(df, exp_name, net_size):
    sub = df[(df['exp_name'] == exp_name) & (df['NET_SIZE'] == net_size)]
    if sub.empty:
        return None, None, None
    arrays = np.array([np.array(r) for r in sub['svd_layerwise_ranks90']])
    depths = np.arange(1, arrays.shape[1] + 1)
    mean = np.mean(arrays, axis=0)
    sem = np.std(arrays, axis=0) / np.sqrt(arrays.shape[0])
    return depths, mean, sem


# ── Extract heatmap data ─────────────────────────────────────────────

NET_SIZE = 60
LAYER_INDEX = 20
INDEX = 3

n_ctrl = len(parity_df[(parity_df['NET_SIZE'] == NET_SIZE) & (parity_df['exp_name'] == 'control')])
n_hnet = len(parity_df[(parity_df['NET_SIZE'] == NET_SIZE) & (parity_df['exp_name'] == 'hypernet')])
index = min(INDEX, n_ctrl - 1, n_hnet - 1)

W_control = parity_df[(parity_df['NET_SIZE'] == NET_SIZE) & (parity_df['exp_name'] == 'control')].iloc[index]['weight_array'][:, :, LAYER_INDEX]
W_hnet = parity_df[(parity_df['NET_SIZE'] == NET_SIZE) & (parity_df['exp_name'] == 'hypernet')].iloc[index]['weight_array'][:, :, LAYER_INDEX]


# ── Plot ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(10, 10))
gs = GridSpec(6, 2, height_ratios=[1.0, 0.12, 0.04, 0.04, 0.08, 1.2],
              hspace=0.12, wspace=0.25)

ax_heat_ctrl = fig.add_subplot(gs[0, 0])
ax_heat_hnet = fig.add_subplot(gs[0, 1])
ax_legend_style = fig.add_subplot(gs[2, :])  # linestyle legend row
ax_legend_color = fig.add_subplot(gs[3, :])  # M color legend row
ax_svd_direct = fig.add_subplot(gs[5, 0])
ax_svd_indirect = fig.add_subplot(gs[5, 1])

# ─── Panel A: Clustered heatmaps ────

# Use the same colormap as the original Figure 6
# Version 1: separate colorbars
plot_weight_heatmap(ax_heat_ctrl, W_control, title="Directly Trained", cbar_ax=None)
plot_weight_heatmap(ax_heat_hnet, W_hnet, title="Indirectly Trained", cbar_ax=None)

# Add W^F_ij label to colorbars
for ax_h in [ax_heat_ctrl, ax_heat_hnet]:
    cbar = ax_h.collections[0].colorbar
    if cbar is not None:
        cbar.set_label(r"$W^{F}_{ij}$", fontsize=16)

ax_heat_ctrl.set_xlabel("Source node (i)")
ax_heat_ctrl.set_ylabel("Target node (j)")
ax_heat_hnet.set_xlabel("Source node (i)")
ax_heat_hnet.set_ylabel("")

# ─── Legends in two rows between panels ────

ax_legend_style.axis('off')
ax_legend_color.axis('off')

style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="gray", lw=2, ls="-."),
]
ax_legend_style.legend(style_handles, ["Parity", "DMS"],
                       loc='center', ncol=2, fontsize=15, frameon=False)

colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
ax_legend_color.legend(colour_handles, [f"M={m}" for m in M_RANGE],
                       loc='center', ncol=4, fontsize=15, frameon=False)

# ─── Panel B: Layerwise SVD by method ────

for M in M_RANGE:
    color = m_colors[M]

    # Direct panel
    depths, mean, sem = get_layerwise_stats(parity_df, 'control', M)
    if depths is not None:
        ax_svd_direct.plot(depths, mean, color=color, ls='-', lw=2.5, alpha=0.9)
        ax_svd_direct.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.15)
    depths, mean, sem = get_layerwise_stats(dms_df, 'control', M)
    if depths is not None:
        ax_svd_direct.plot(depths, mean, color=color, ls='-.', lw=2, alpha=0.6)
        ax_svd_direct.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.08)

    # Indirect panel
    depths, mean, sem = get_layerwise_stats(parity_df, 'hypernet', M)
    if depths is not None:
        ax_svd_indirect.plot(depths, mean, color=color, ls='-', lw=2.5, alpha=0.9)
        ax_svd_indirect.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.15)
    depths, mean, sem = get_layerwise_stats(dms_df, 'hypernet', M)
    if depths is not None:
        ax_svd_indirect.plot(depths, mean, color=color, ls='-.', lw=2, alpha=0.6)
        ax_svd_indirect.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.08)

ax_svd_direct.set_title("Direct", fontstyle='italic')
ax_svd_indirect.set_title("Indirect", fontstyle='italic')
ax_svd_direct.set_xlabel("Module depth")
ax_svd_indirect.set_xlabel("Module depth")
ax_svd_direct.set_ylabel("Dimensionality (SVD rank-90)")

# Zoom indicator
b_ymin, b_ymax = ax_svd_indirect.get_ylim()
zoom_color = '#888888'

ax_svd_direct.axhspan(b_ymin, b_ymax, color=zoom_color, alpha=0.12, zorder=0)
ax_svd_indirect.axhspan(b_ymin, b_ymax, color=zoom_color, alpha=0.08, zorder=0)

a_xmax = ax_svd_direct.get_xlim()[1]
ax_svd_direct.annotate('', xy=(a_xmax - 0.5, b_ymax), xytext=(a_xmax - 0.5, b_ymin),
                       annotation_clip=False,
                       arrowprops=dict(arrowstyle='<->', color='#555555', lw=2, shrinkA=0, shrinkB=0),
                       zorder=10)

b_xmin = ax_svd_indirect.get_xlim()[0]
ax_svd_indirect.annotate('', xy=(b_xmin + 0.75, b_ymax), xytext=(b_xmin + 0.75, b_ymin),
                         annotation_clip=False,
                         arrowprops=dict(arrowstyle='<->', color='#555555', lw=2, shrinkA=2, shrinkB=2),
                         zorder=10)

# Panel labels
ax_heat_ctrl.text(-0.15, 1.05, 'A', fontsize=18, weight='bold', transform=ax_heat_ctrl.transAxes)
ax_svd_direct.text(-0.08, 1.05, 'B', fontsize=18, weight='bold', transform=ax_svd_direct.transAxes)

sns.despine()

out = project_root / "notebooks" / "Final_Figure_6.pdf"
plt.savefig(out)
print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
# VERSION 2: Single shared colorbar between heatmaps
# ══════════════════════════════════════════════════════════════════════

fig2 = plt.figure(figsize=(7, 10))
gs2 = GridSpec(6, 5, height_ratios=[1.0, 0.18, 0.04, 0.04, 0.08, 1.3],
               width_ratios=[1, 0.08, 0.04, 0.04, 1],
               hspace=0.10, wspace=0.08)

ax2_heat_ctrl = fig2.add_subplot(gs2[0, 0])
ax2_cbar = fig2.add_subplot(gs2[0, 2])  # thin center column for colorbar
ax2_heat_hnet = fig2.add_subplot(gs2[0, 4])
ax2_leg_style = fig2.add_subplot(gs2[2, :])
ax2_leg_color = fig2.add_subplot(gs2[3, :])
ax2_svd_direct = fig2.add_subplot(gs2[5, 0:2])  # span left columns
ax2_svd_indirect = fig2.add_subplot(gs2[5, 3:5])  # span right columns

# Heatmaps with shared vertical colorbar in between
# First, find common vmin/vmax
vmin = min(W_control.min(), W_hnet.min())
vmax = max(W_control.max(), W_hnet.max())
vlim = max(abs(vmin), abs(vmax))

# Plot left heatmap (cosine clustering like original)
row_o1, col_o1 = get_clustered_order(W_control, metric='cosine')
sns.heatmap(W_control[np.ix_(row_o1, col_o1)], ax=ax2_heat_ctrl, cmap=cmap_nizami,
            center=0.0, vmin=-vlim, vmax=vlim,
            xticklabels=False, yticklabels=False, cbar=False)
ax2_heat_ctrl.set_title("Directly Trained", fontsize=18)

# Thick dashed border on direct heatmap
for spine in ax2_heat_ctrl.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(2.5)
    spine.set_linestyle('--')
    spine.set_color('black')

# Plot right heatmap
row_o2, col_o2 = get_clustered_order(W_hnet, metric='cosine')
sns.heatmap(W_hnet[np.ix_(row_o2, col_o2)], ax=ax2_heat_hnet, cmap=cmap_nizami,
            center=0.0, vmin=-vlim, vmax=vlim,
            xticklabels=False, yticklabels=False, cbar=False)
ax2_heat_hnet.set_title("Indirectly Trained", fontsize=18)

# Thick solid border on g-net heatmap
for spine in ax2_heat_hnet.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(2.5)
    spine.set_color('black')

# Vertical colorbar in between
import matplotlib.cm as cm
norm = mpl.colors.Normalize(vmin=-vlim, vmax=vlim)
sm = cm.ScalarMappable(cmap=cmap_nizami, norm=norm)
sm.set_array([])
cb = fig2.colorbar(sm, cax=ax2_cbar, orientation='vertical')
ax2_cbar.yaxis.set_ticks_position('left')
ax2_cbar.yaxis.set_label_position('left')
ax2_cbar.tick_params(labelsize=9, rotation=90)
ax2_cbar.set_title(r"$W^{F}_{ij}$", fontsize=18, pad=8)

ax2_heat_ctrl.set_xlabel("Source node (i)")
ax2_heat_ctrl.set_ylabel("Target node (j)")
ax2_heat_hnet.set_xlabel("Source node (i)")
ax2_heat_hnet.set_ylabel("")

# Legends
ax2_leg_style.axis('off')
ax2_leg_color.axis('off')
ax2_leg_style.legend(style_handles, ["Parity", "DMS"],
                     loc='center', ncol=2, fontsize=15, frameon=False)
ax2_leg_color.legend(colour_handles, [f"M={m}" for m in M_RANGE],
                     loc='center', ncol=4, fontsize=15, frameon=False)

# SVD panels (same as version 1)
for M in M_RANGE:
    color = m_colors[M]
    for ax_svd, exp in [(ax2_svd_direct, 'control'), (ax2_svd_indirect, 'hypernet')]:
        depths, mean, sem = get_layerwise_stats(parity_df, exp, M)
        if depths is not None:
            ax_svd.plot(depths, mean, color=color, ls='-', lw=2.5, alpha=0.9)
            ax_svd.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.15)
        depths, mean, sem = get_layerwise_stats(dms_df, exp, M)
        if depths is not None:
            ax_svd.plot(depths, mean, color=color, ls='-.', lw=2, alpha=0.6)
            ax_svd.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.08)

ax2_svd_direct.set_title("Direct", fontstyle='italic')
ax2_svd_indirect.set_title("Indirect", fontstyle='italic')
ax2_svd_direct.set_xlabel("Module depth")
ax2_svd_indirect.set_xlabel("Module depth")
ax2_svd_direct.set_ylabel("Dimensionality (SVD rank-90)")

# Move indirect y-axis to the right
ax2_svd_indirect.yaxis.tick_right()
ax2_svd_indirect.yaxis.set_label_position('right')
ax2_svd_indirect.set_ylabel("Dimensionality (SVD rank-90)")

# Zoom indicator with connecting lines
b_ymin2, b_ymax2 = ax2_svd_indirect.get_ylim()
ax2_svd_direct.axhspan(b_ymin2, b_ymax2, color='#888888', alpha=0.12, zorder=0)
ax2_svd_indirect.axhspan(b_ymin2, b_ymax2, color='#888888', alpha=0.08, zorder=0)

# Small double arrow on direct panel (right edge, inside plot)
a_xmax2 = ax2_svd_direct.get_xlim()[1]
ax2_svd_direct.annotate('', xy=(a_xmax2 - 1.0, b_ymax2), xytext=(a_xmax2 - 1.0, b_ymin2),
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle='<->', color='#555555', lw=2, shrinkA=0, shrinkB=0),
                        zorder=10)

# Large double arrow on indirect panel (left edge, inside plot)
b_xmin2 = ax2_svd_indirect.get_xlim()[0]
ax2_svd_indirect.annotate('', xy=(b_xmin2 + 0.75, b_ymax2), xytext=(b_xmin2 + 0.75, b_ymin2),
                          annotation_clip=False,
                          arrowprops=dict(arrowstyle='<->', color='#555555', lw=2, shrinkA=2, shrinkB=2),
                          zorder=10)

# Draw connecting lines between the arrows using figure-level coordinates
import matplotlib.transforms as transforms

# Get the positions of arrow endpoints in figure coordinates
def data_to_fig(ax, x, y):
    """Convert data coordinates to figure coordinates."""
    display = ax.transData.transform((x, y))
    return fig2.transFigure.inverted().transform(display)

top_left = data_to_fig(ax2_svd_direct, a_xmax2 - 1.0, b_ymax2)
top_right = data_to_fig(ax2_svd_indirect, b_xmin2 + 0.75, b_ymax2)
bot_left = data_to_fig(ax2_svd_direct, a_xmax2 - 1.0, b_ymin2)
bot_right = data_to_fig(ax2_svd_indirect, b_xmin2 + 0.75, b_ymin2)

# Draw lines in figure coordinates
from matplotlib.lines import Line2D as FigLine
fig2.add_artist(FigLine([top_left[0], top_right[0]], [top_left[1], top_right[1]],
                        transform=fig2.transFigure, color='#555555', lw=1.2,
                        ls=':', alpha=0.6, clip_on=False))
fig2.add_artist(FigLine([bot_left[0], bot_right[0]], [bot_left[1], bot_right[1]],
                        transform=fig2.transFigure, color='#555555', lw=1.2,
                        ls=':', alpha=0.6, clip_on=False))

ax2_heat_ctrl.text(-0.15, 1.05, 'A', fontsize=18, weight='bold', transform=ax2_heat_ctrl.transAxes)
ax2_svd_direct.text(-0.08, 1.05, 'B', fontsize=18, weight='bold', transform=ax2_svd_direct.transAxes)

sns.despine(ax=ax2_svd_direct)
sns.despine(ax=ax2_svd_indirect, left=True, right=False)

out2 = project_root / "notebooks" / "Final_Figure_6_v14.pdf"
plt.savefig(out2)
print(f"Saved: {out2}")
plt.show()
