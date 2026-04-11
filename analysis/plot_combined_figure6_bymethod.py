"""
Combined Figure 6B: Layerwise SVD rank-90, split by training method.
Panel A: Direct — parity (solid) vs DMS (dash-dot)
Panel B: Indirect (g-net) — parity (solid) vs DMS (dash-dot)

Usage:
    python analysis/plot_combined_figure6_bymethod.py
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

from met_brewer import met_brew

colors_hiroshige = met_brew('Hiroshige', n=4, brew_type="continuous")

mpl.rcParams.update({
    "font.family": "serif", "font.size": 14,
    "axes.titlesize": 14, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 10, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

M_RANGE = [20, 40, 60, 80]
m_colors = {M: c for M, c in zip(M_RANGE, colors_hiroshige)}

# ── Load data ────────────────────────────────────────────────────────

with open(project_root / "notebooks" / "parity_pickles" / "pickles" / "compression_df_all.pkl", "rb") as f:
    parity_df = pickle.load(f)
parity_df = parity_df[parity_df['NET_SIZE'] <= 80]

with open(project_root / "notebooks" / "pickles" / "compression_df_dms.pkl", "rb") as f:
    dms_df = pickle.load(f)


def get_layerwise_stats(df, exp_name, net_size):
    sub = df[(df['exp_name'] == exp_name) & (df['NET_SIZE'] == net_size)]
    if sub.empty:
        return None, None, None
    arrays = np.array([np.array(r) for r in sub['svd_layerwise_ranks90']])
    depths = np.arange(1, arrays.shape[1] + 1)
    mean = np.mean(arrays, axis=0)
    sem = np.std(arrays, axis=0) / np.sqrt(arrays.shape[0])
    return depths, mean, sem


# ── Plot ─────────────────────────────────────────────────────────────

fig, (ax_direct, ax_indirect) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

for M in M_RANGE:
    color = m_colors[M]

    # Direct panel — parity solid, DMS dash-dot
    depths, mean, sem = get_layerwise_stats(parity_df, 'control', M)
    if depths is not None:
        ax_direct.plot(depths, mean, color=color, ls='-', lw=2.5, alpha=0.9)
        ax_direct.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.15)

    depths, mean, sem = get_layerwise_stats(dms_df, 'control', M)
    if depths is not None:
        ax_direct.plot(depths, mean, color=color, ls='-.', lw=2, alpha=0.6)
        ax_direct.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.08)

    # Indirect panel — parity solid, DMS dash-dot
    depths, mean, sem = get_layerwise_stats(parity_df, 'hypernet', M)
    if depths is not None:
        ax_indirect.plot(depths, mean, color=color, ls='-', lw=2.5, alpha=0.9)
        ax_indirect.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.15)

    depths, mean, sem = get_layerwise_stats(dms_df, 'hypernet', M)
    if depths is not None:
        ax_indirect.plot(depths, mean, color=color, ls='-.', lw=2, alpha=0.6)
        ax_indirect.fill_between(depths, mean - sem, mean + sem, color=color, alpha=0.08)

ax_direct.set_title("Direct", fontstyle='italic', fontsize=14)
ax_indirect.set_title("Indirect (g-net)", fontstyle='italic', fontsize=14)
ax_direct.set_xlabel("Module depth")
ax_indirect.set_xlabel("Module depth")
ax_direct.set_ylabel("SVD rank-90")

# Legends — on panel A, spread horizontally
colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
leg1 = ax_direct.legend(colour_handles, [str(m) for m in M_RANGE],
                        title="M", title_fontsize=11,
                        loc="upper left", ncol=4)
ax_direct.add_artist(leg1)
style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="gray", lw=2, ls="-."),
]
ax_direct.legend(style_handles, ["Parity", "DMS"],
                 loc="upper right", bbox_to_anchor=(0.85, 1.0))

ax_direct.text(-0.08, 1.05, 'A', fontsize=18, weight='bold', transform=ax_direct.transAxes)
ax_indirect.text(-0.08, 1.05, 'B', fontsize=18, weight='bold', transform=ax_indirect.transAxes)

# Remove panel B y-axis label (range indicator replaces it)
# ax_indirect.set_ylabel("")

plt.tight_layout()

# Add zoom indicator: matching shaded bands + double arrows on both panels
b_ymin, b_ymax = ax_indirect.get_ylim()
zoom_color = '#888888'  # neutral grey

# Shaded band on panel A (the zoomed range)
ax_direct.axhspan(b_ymin, b_ymax,
                  color=zoom_color, alpha=0.12, zorder=0, clip_on=True)

# Matching shaded band on panel B (full y-range)
ax_indirect.axhspan(b_ymin, b_ymax,
                    color=zoom_color, alpha=0.08, zorder=0, clip_on=True)

# Double arrow on panel A right edge
a_xmax = ax_direct.get_xlim()[1]
ax_direct.annotate('', xy=(a_xmax + 0.5, b_ymax), xytext=(a_xmax + 0.5, b_ymin),
                   annotation_clip=False,
                   arrowprops=dict(arrowstyle='<->', color='#555555',
                                   lw=2, shrinkA=0, shrinkB=0),
                   zorder=10)

# Double arrow on panel B inside left edge
b_xmin = ax_indirect.get_xlim()[0]
ax_indirect.annotate('', xy=(b_xmin + 0.75, b_ymax), xytext=(b_xmin + 0.75, b_ymin),
                     annotation_clip=False,
                     arrowprops=dict(arrowstyle='<->', color='#555555',
                                     lw=2, shrinkA=2, shrinkB=2),
                     zorder=10)

out = project_root / "notebooks" / "Combined_Figure_6_layerwise_bymethod_v11.pdf"
plt.savefig(out)
print(f"Saved: {out}")
plt.show()
