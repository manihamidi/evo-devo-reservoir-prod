"""
Combined Figure 3: Parity + DMS efficiency comparison.
Option A: 2x2 grid (top=parity, bottom=DMS)
Option B: Overlaid on same axes (solid=parity, thin/dashed=DMS)
Generates both versions.
"""
import sys
import json
import pickle
import matplotlib as mpl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "notebooks"))

from param_counts import g_net_param_count, p_net_param_count
from met_brewer import met_brew

# ── Style ────────────────────────────────────────────────────────────

colors = met_brew('Hiroshige', n=4, brew_type="continuous")
cmap = LinearSegmentedColormap.from_list('Hiroshige4', colors, N=4)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 17,
    "axes.titlesize": 18, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 14, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "lines.linewidth": 3.0, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

M_RANGE = (20, 40, 60, 80)

# ── Data loading ─────────────────────────────────────────────────────

def load_checkpoint_stats(exp_dir):
    exp_dir = Path(exp_dir)
    stats, configs = [], []
    for subdir in sorted(exp_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith('.'):
            continue
        cfg_path = subdir / 'configs.json'
        if not cfg_path.exists():
            continue
        stats_files = sorted(subdir.glob('*_stats.npy'))
        if not stats_files:
            continue
        with open(cfg_path, 'r') as f:
            cd = json.load(f)
            cd['subdir'] = subdir
        sd = np.load(stats_files[0], allow_pickle=True).item()
        sd['subdir'] = subdir
        sd['len_accuracies'] = [len(a) if isinstance(a, (list, np.ndarray)) else 1
                                for a in sd['accuracy']]
        configs.append(cd)
        stats.append(sd)
    return stats, configs


def build_master_df(paths):
    dfs = []
    for exp_name, path in paths.items():
        stats, configs = load_checkpoint_stats(path)
        df = pd.merge(pd.DataFrame(configs), pd.DataFrame(stats), on='subdir')
        df['exp_name'] = exp_name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def resolve_param_count(r):
    if r['HYPERNET_EXPERIMENT']:
        kw = dict(E=r['IDX_EMBEDDING_DIM'], D=r['HYPER_DEPTH'],
                  H=r['HYPER_HIDDEN_DIM'], M=r['NET_SIZE'],
                  num_embed_m=r['N_MAX'], share_node_embeddings=False,
                  hh_frozen=True, input_frozen=True, include_output=False)
        pc = [g_net_param_count(**kw, N_max=al) for al in r['len_accuracies']]
    else:
        kw = dict(M=r['NET_SIZE'], hh_frozen=True, input_frozen=True,
                  include_output=False)
        pc = [p_net_param_count(N_max=al, **kw) for al in r['len_accuracies']]
    pr = [al / pc[i] for i, al in enumerate(r['len_accuracies'])]
    return pc, pr


def build_param_curves(num_embed_m, N_range, M_range, E=10, D=3, H=16):
    recs = []
    for M in M_range:
        gc = g_net_param_count(E, D, H, M, num_embed_m, share_node_embeddings=False)
        for N in N_range:
            recs.append(dict(N_max=N, M=M, gnet_params=gc,
                             pnet_params=p_net_param_count(N, M)))
    return pd.DataFrame.from_records(recs)


def pad_sequences(y_seqs, x_seqs):
    ml = max(len(s) for s in y_seqs)
    yp = np.full((len(y_seqs), ml), np.nan)
    xp = np.full((len(x_seqs), ml), np.nan)
    for i, (ys, xs) in enumerate(zip(y_seqs, x_seqs)):
        n = len(ys)
        yp[i, :n] = ys
        xp[i, :n] = xs
    return yp, xp


# ── Load DMS from checkpoints ────────────────────────────────────────

TRAINED = project_root / "trained_models"
dms_paths = {
    'hypernet': TRAINED / 'SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_36_02',
    'control':  TRAINED / 'SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_37_46',
}
dms_df = build_master_df(dms_paths)
dms_df[['param_count', 'n_per_param']] = dms_df.apply(
    lambda r: pd.Series(resolve_param_count(r)), axis=1)

# ── Load parity from pickle ─────────────────────────────────────────

parity_lc_pkl = project_root / "notebooks" / "parity_pickles" / "pickles" / "df_learning_curves_pretty.pkl"
with open(parity_lc_pkl, 'rb') as f:
    parity_df = pickle.load(f)

# Compute param counts for parity
parity_df[['param_count', 'n_per_param']] = parity_df.apply(
    lambda r: pd.Series(resolve_param_count(r)), axis=1)

# ── Parameter count curves ───────────────────────────────────────────

parity_params = build_param_curves(num_embed_m=50, N_range=range(2, 50), M_range=M_RANGE)
dms_params = build_param_curves(num_embed_m=80, N_range=range(2, 55), M_range=M_RANGE)


# ── Plot efficiency curves ───────────────────────────────────────────

def plot_efficiency(ax, df_runs, norm, linestyle_direct='--', linestyle_indirect='-',
                    linewidth=3, alpha_fill=0.3, alpha_line=0.9):
    df_plot = df_runs[df_runs.NET_SIZE <= 80].copy()
    for hypernet, exp_df in df_plot.groupby('HYPERNET_EXPERIMENT'):
        ls_base = linestyle_indirect if hypernet else linestyle_direct
        for netsize, group in exp_df.groupby('NET_SIZE'):
            if group.empty:
                continue
            yp, xp = pad_sequences(group['n_per_param'].tolist(),
                                   group['epochs'].tolist())
            # Only show epochs where ALL runs have data
            all_valid = np.all(~np.isnan(yp), axis=0)
            if not np.any(all_valid):
                continue
            last_valid = np.max(np.where(all_valid))
            yp = yp[:, :last_valid + 1]
            xp = xp[:, :last_valid + 1]
            xv = np.nanmean(xp, axis=0)
            mc = np.nanmean(yp, axis=0)
            sem = np.nanstd(yp, axis=0) / np.sqrt(yp.shape[0])
            c = cmap(norm(netsize))
            ax.plot(xv, mc, color=c, linestyle=ls_base,
                    linewidth=linewidth, alpha=alpha_line)
            ax.fill_between(xv, mc - sem, mc + sem, color=c, alpha=alpha_fill)


# ══════════════════════════════════════════════════════════════════════
# VERSION A: 2x2 grid
# ══════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
norm = Normalize(vmin=20, vmax=80)

# Top row: parity
for colour, M in zip(colors, M_RANGE):
    sub = parity_params[parity_params["M"] == M]
    axes[0, 0].plot(sub["N_max"], sub["pnet_params"], color=colour, ls="--", lw=4)
    axes[0, 0].plot(sub["N_max"], sub["gnet_params"], color=colour, ls="-", lw=4)
axes[0, 0].set_yscale('log')
axes[0, 0].set_xlabel(r"$N_{\max}$")
axes[0, 0].set_ylabel(r"Parameter count ($|\mathbf{\Theta}|$)")
axes[0, 0].set_title("N-Parity", fontstyle='italic')

plot_efficiency(axes[0, 1], parity_df, norm)
axes[0, 1].set_xlim(0, 60)
axes[0, 1].set_ylim(0, 0.01)
axes[0, 1].set_xlabel("Training Epochs")
axes[0, 1].set_ylabel(r"Efficiency ($\frac{N_{\max}}{|\mathbf{\Theta}|}$)")
axes[0, 1].set_title("N-Parity", fontstyle='italic')

# Bottom row: DMS
for colour, M in zip(colors, M_RANGE):
    sub = dms_params[dms_params["M"] == M]
    axes[1, 0].plot(sub["N_max"], sub["pnet_params"], color=colour, ls="--", lw=4)
    axes[1, 0].plot(sub["N_max"], sub["gnet_params"], color=colour, ls="-", lw=4)
axes[1, 0].set_yscale('log')
axes[1, 0].set_xlabel(r"$N_{\max}$")
axes[1, 0].set_ylabel(r"Parameter count ($|\mathbf{\Theta}|$)")
axes[1, 0].set_title("N-DMS", fontstyle='italic')

plot_efficiency(axes[1, 1], dms_df, norm)
axes[1, 1].set_xlim(0, 60)
axes[1, 1].set_ylim(0, 0.01)
axes[1, 1].set_xlabel("Training Epochs")
axes[1, 1].set_ylabel(r"Efficiency ($\frac{N_{\max}}{|\mathbf{\Theta}|}$)")
axes[1, 1].set_title("N-DMS", fontstyle='italic')

# Legends
colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors]
leg1 = axes[1, 1].legend(colour_handles, [str(m) for m in M_RANGE],
                         title="M", title_fontsize=14, loc="upper left")
axes[1, 1].add_artist(leg1)
style_handles = [Line2D([0], [0], color="k", lw=3, ls="--"),
                 Line2D([0], [0], color="k", lw=3, ls="-")]
axes[1, 1].legend(style_handles, ["Direct", "Indirect"], loc="upper center")

for i, label in enumerate('ABCD'):
    axes.flat[i].text(-0.08, 1.05, label, fontsize=18, weight='bold',
                      transform=axes.flat[i].transAxes)

plt.tight_layout()
out_a = project_root / "notebooks" / "Combined_Figure_3_grid.pdf"
plt.savefig(out_a)
print(f"Saved: {out_a}")


# ══════════════════════════════════════════════════════════════════════
# VERSION B: Overlaid (thick=parity, thin=DMS)
# ══════════════════════════════════════════════════════════════════════

fig2, axes2 = plt.subplots(2, 1, figsize=(8, 9.5))

# Panel A: param counts — parity only (DMS is nearly identical)
for colour, M in zip(colors, M_RANGE):
    sub = parity_params[parity_params["M"] == M]
    axes2[0].plot(sub["N_max"], sub["pnet_params"], color=colour, ls="-", lw=4, alpha=0.9)
    axes2[0].plot(sub["N_max"], sub["gnet_params"], color=colour, ls="--", lw=4, alpha=0.9)

axes2[0].set_yscale('log')
axes2[0].set_xlabel(r"$N_{\max}$ (Task Difficulty)")
axes2[0].set_ylabel(r"Parameter count ($|\mathbf{\Theta}|$)")

# Panel B: efficiency
# Solid = direct (both tasks), Dashed = indirect parity, Dotted = indirect DMS
plot_efficiency(axes2[1], parity_df, norm,
                linestyle_direct='-', linestyle_indirect='--',
                linewidth=3, alpha_fill=0.2, alpha_line=0.9)
plot_efficiency(axes2[1], dms_df, norm,
                linestyle_direct='-', linestyle_indirect=':',
                linewidth=2, alpha_fill=0.1, alpha_line=0.5)
axes2[1].set_xlim(0, 60)
axes2[1].set_ylim(0, 0.01)
axes2[1].set_xlabel("Training Epochs")
axes2[1].set_ylabel(r"Efficiency ($\frac{N_{\max}}{|\mathbf{\Theta}|}$)")

# Legends
colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors]
style_handles = [
    Line2D([0], [0], color="k", lw=3, ls="-"),
    Line2D([0], [0], color="k", lw=3, ls="--"),
    Line2D([0], [0], color="gray", lw=2, ls=":"),
]
leg_style = axes2[1].legend(style_handles,
                ["Direct", "Indirect (parity)", "Indirect (DMS)"],
                loc="upper left", fontsize=14)
axes2[1].add_artist(leg_style)
leg1 = axes2[1].legend(colour_handles, [str(m) for m in M_RANGE],
                       title="M", title_fontsize=14, loc="upper left",
                       bbox_to_anchor=(0.0, 0.72))

for i, label in enumerate('AB'):
    axes2[i].text(-0.06, 1.05, label, fontsize=18, weight='bold',
                  transform=axes2[i].transAxes)

plt.tight_layout()
out_b = project_root / "notebooks" / "Combined_Figure_3_overlay_v7.pdf"
plt.savefig(out_b)
print(f"Saved: {out_b}")
plt.show()
