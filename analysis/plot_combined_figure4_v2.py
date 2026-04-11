"""
Combined Figure 4 v2: 3 vertically stacked panels.
  A (thin): Parity accuracy vs epsilon
  B (thin): DMS accuracy vs epsilon
  C (tall): Combined Pareto scatter with regression lines (both tasks)

Usage:
    python analysis/plot_combined_figure4_v2.py
"""
import pickle
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import linregress
from pathlib import Path
from collections import defaultdict
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import re
import sys

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "notebooks"))
from param_counts import g_net_param_count, p_net_param_count
from met_brewer import met_brew
from matplotlib.colors import LinearSegmentedColormap

colors_hiroshige = met_brew('Hiroshige', n=4, brew_type="continuous")
cmap1 = LinearSegmentedColormap.from_list('Hiroshige4', colors_hiroshige, N=4)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 17,
    "axes.titlesize": 18, "axes.labelsize": 17,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 14, "text.usetex": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.transparent": True,
})

M_RANGE = [20, 40, 60, 80]
m_colors = {M: c for M, c in zip(M_RANGE, colors_hiroshige)}
TARGET = "w_ff_in"
PARETO_EPSILON = 4.64158883
CHECKPOINT_N = 40

# ── Load parity data ─────────────────────────────────────────────────

parity_pickles = project_root / "notebooks" / "parity_pickles" / "pickles"

with open(parity_pickles / "perturbation_data_aggregated_control.pkl", "rb") as f:
    parity_ctrl = pickle.load(f)
with open(parity_pickles / "perturbation_data_aggregated_hnet.pkl", "rb") as f:
    parity_hnet = pickle.load(f)

parity_ctrl = parity_ctrl[(parity_ctrl['targets'] == TARGET) & (parity_ctrl['NET_SIZE'] <= 80)].copy()
parity_hnet = parity_hnet[(parity_hnet['targets'] == TARGET) & (parity_hnet['NET_SIZE'] <= 80)].copy()

for df in [parity_ctrl, parity_hnet]:
    df['mean_accuracy'] = df['mean_accuracy'].apply(lambda x: np.mean(x) / 100.0 if hasattr(x, '__len__') else x)
    df['sem_accuracy'] = df['sem_accuracy'].apply(lambda x: np.mean(x) / 100.0 if hasattr(x, '__len__') else x)

# Parity Pareto data
with open(parity_pickles / "df_meta_all_pert_df.pkl", "rb") as f:
    parity_meta = pickle.load(f)
parity_meta = parity_meta[parity_meta['NET_SIZE'] <= 80]

with open(parity_pickles / "aggregated_pert_df.pkl", "rb") as f:
    parity_agg_all = pickle.load(f)

# ── Load DMS data ────────────────────────────────────────────────────

BASE = project_root / "trained_models"
DMS_SOURCES = [
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_36_02",
     "perturbation_exp_26-02-26-05_22_53", "hnet"),
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_37_46",
     "perturbation_exp_26-02-26-01_24_0", "control"),
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-26-2026-18_45_47",
     "perturbation_exp_26-03-07", "hnet"),
    (BASE / "SLURM_ARRAY_JOB_ID=None_Mar-01-2026-11_42_46",
     "perturbation_exp_26-03-07", "control"),
    (BASE / "colleague_control_dms_M40-60-80",
     "perturbation_exp_26-03-08", "control"),
    # M=80 hypernet perturbation (at varying N=25-30)
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-26-2026-18_45_47",
     "perturbation_exp_26-04-09", "hnet"),
]

GNET_CONFIG_DMS = dict(E=10, D=3, H=16, num_embed_m=80,
                       share_node_embeddings=False,
                       hh_frozen=True, input_frozen=True, include_output=False)


def load_dms_results():
    all_results = []
    for slurm_dir, pert_prefix, group in DMS_SOURCES:
        if not slurm_dir.exists():
            continue
        for d in sorted(slurm_dir.iterdir()):
            if not d.is_dir() or d.name == "logs":
                continue
            m = re.match(r"^(\d+)", d.name)
            if not m:
                continue
            subdir_id = int(m.group(1))
            cfg_path = d / "configs.json"
            if not cfg_path.exists():
                continue
            cfg = json.load(open(cfg_path))
            net_size = int(cfg.get("NET_SIZE", 0))
            pert_dirs = [p for p in d.iterdir()
                         if p.is_dir() and p.name.startswith(pert_prefix)]
            for pd_ in pert_dirs:
                for pkl_path in pd_.glob("*_pert_results.pkl"):
                    if pkl_path.name.startswith("test_") or pkl_path.name.startswith("._"):
                        continue
                    with open(pkl_path, "rb") as f:
                        data = pickle.load(f)
                    for entry in data:
                        entry["net_size"] = net_size
                        entry["group"] = group
                        entry["subdir_id"] = subdir_id
                    all_results.extend(data)
    return all_results


def aggregate_dms_curves(results):
    groups = defaultdict(list)
    for entry in results:
        key = (entry["group"], entry["net_size"],
               entry["targets"], float(entry["epsilon"]))
        groups[key].append(float(entry["accuracy"].mean()) / 100.0)
    agg = {}
    for key, accs in groups.items():
        accs = np.array(accs)
        agg[key] = {"mean": accs.mean(), "sem": accs.std() / np.sqrt(len(accs))}
    return agg


def aggregate_dms_pareto(results, target, epsilon, tol=0.1):
    runs = defaultdict(list)
    for entry in results:
        if entry["targets"] != target:
            continue
        if abs(float(entry["epsilon"]) - epsilon) > tol:
            continue
        key = (entry["group"], entry["net_size"], entry["subdir_id"])
        runs[key].append(float(entry["accuracy"].mean()) / 100.0)
    points = []
    for (group, net_size, subdir_id), accs in runs.items():
        points.append({"group": group, "net_size": net_size,
                       "subdir_id": subdir_id, "mean_acc": np.mean(accs)})
    return points


print("Loading DMS perturbation results...")
dms_results = load_dms_results()
print(f"  Total DMS entries: {len(dms_results)}")
dms_agg = aggregate_dms_curves(dms_results)
dms_pareto = aggregate_dms_pareto(dms_results, TARGET, PARETO_EPSILON)


# ── Helper functions ─────────────────────────────────────────────────

def n_per_param(group, net_size, task='parity'):
    num_embed = 50 if task == 'parity' else 80
    if group in ('hnet', 'hypernet'):
        pc = g_net_param_count(E=10, D=3, H=16, M=int(net_size), num_embed_m=num_embed,
                               share_node_embeddings=False, hh_frozen=True,
                               input_frozen=True, include_output=False)
    else:
        pc = p_net_param_count(N_max=CHECKPOINT_N, M=int(net_size),
                               hh_frozen=True, input_frozen=True, include_output=False)
    return CHECKPOINT_N / pc


# ── Build Pareto data ────────────────────────────────────────────────

# Parity Pareto points from aggregated pickle
PARAM_INDEX = 40  # Match original Figure 4

# Parity Pareto: use same merge logic as original notebook
parity_pareto_points = []
parity_pert_at_eps = parity_agg_all[
    (parity_agg_all['targets'] == TARGET) &
    (parity_agg_all['epsilon'].apply(lambda e: abs(e - PARETO_EPSILON) < 0.1 if np.isscalar(e) else False))
].copy()

if not parity_pert_at_eps.empty:
    # Merge on the same 3 keys the original notebook uses
    merge_keys = ['subdir_name', 'exp_label', 'exp_group']
    # Drop columns from meta that also exist in agg (except keys) to avoid suffixes
    meta_only_cols = [c for c in parity_meta.columns if c not in parity_pert_at_eps.columns or c in merge_keys]
    parity_pareto_merged = parity_pert_at_eps.merge(
        parity_meta[parity_meta['NET_SIZE'] <= 80][meta_only_cols],
        on=merge_keys, how='inner')

    for _, row in parity_pareto_merged.iterrows():
        grp = row['exp_group']  # 'hypernet' or 'control'
        grp_key = 'hnet' if grp == 'hypernet' else 'control'
        try:
            acc = np.mean(row['mean_accuracy']) / 100.0
            npp = row['n_per_param'][PARAM_INDEX]
        except (IndexError, TypeError, KeyError):
            continue
        parity_pareto_points.append({
            'group': grp_key, 'net_size': row['NET_SIZE'],
            'acc': acc, 'npp': npp, 'task': 'parity'})

print(f"Parity Pareto points: {len(parity_pareto_points)} "
      f"(hnet: {sum(1 for p in parity_pareto_points if p['group']=='hnet')}, "
      f"control: {sum(1 for p in parity_pareto_points if p['group']=='control')})")


# ── Plot ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(12, 9))
gs = GridSpec(2, 2, height_ratios=[0.7, 1], hspace=0.35, wspace=0.3)

ax_parity = fig.add_subplot(gs[0, 0])
ax_dms = fig.add_subplot(gs[0, 1], sharey=ax_parity)
ax_pareto_parity = fig.add_subplot(gs[1, 0])
ax_pareto_dms = fig.add_subplot(gs[1, 1], sharey=ax_pareto_parity)

# ─── Panel A: Parity accuracy vs epsilon ────

for M in M_RANGE:
    color = m_colors[M]
    sub = parity_hnet[parity_hnet['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax_parity.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                           color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    sub = parity_ctrl[parity_ctrl['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax_parity.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                           color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax_parity.set_xscale('log')
ax_parity.set_ylim(0.4, 1.05)
ax_parity.set_ylabel("Accuracy")
ax_parity.set_title("N-Parity", fontstyle='italic')
ax_parity.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax_parity.set_xticks([2, 3, 4, 5, 6, 8, 10])
ax_parity.set_xlim(1.8, 12)
plt.setp(ax_parity.get_xticklabels(), visible=False)

# Legend
colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
leg1 = ax_parity.legend(colour_handles, [str(m) for m in M_RANGE],
                        title="M", title_fontsize=14, loc="lower left", ncol=2)
ax_parity.add_artist(leg1)
style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="k", lw=2.5, ls="--"),
]
ax_parity.legend(style_handles, ["Direct", "Indirect"], loc="upper right")

# ─── Panel B: DMS accuracy vs epsilon ────

for M in M_RANGE:
    color = m_colors[M]
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("hnet", M, TARGET)))
    if epsilons:
        means = [dms_agg[("hnet", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("hnet", M, TARGET, e)]["sem"] for e in epsilons]
        ax_dms.errorbar(epsilons, means, yerr=sems,
                        color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)

    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("control", M, TARGET)))
    if epsilons:
        means = [dms_agg[("control", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("control", M, TARGET, e)]["sem"] for e in epsilons]
        ax_dms.errorbar(epsilons, means, yerr=sems,
                        color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax_dms.set_xscale('log')
ax_dms.set_ylim(0.4, 1.05)
ax_dms.set_ylabel("Accuracy")
ax_dms.set_xlabel(r"Perturbation magnitude ($\varepsilon$)")
ax_dms.set_title("N-DMS", fontstyle='italic')
ax_dms.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax_dms.set_xticks([2, 3, 4, 5, 6, 8, 10])
ax_dms.set_xlim(1.8, 12)

# ─── Helper: plot Pareto on one axis ────

def plot_pareto(ax, points, task, title):
    """Plot scatter + regression lines for one task's Pareto data."""
    mk = 'o' if task == 'parity' else '^'
    for pt in points:
        M = pt['net_size']
        if M not in m_colors:
            continue
        color = m_colors[M]
        if pt['group'] == 'control':  # direct = filled
            ax.scatter(pt['acc'], pt['npp'], marker=mk, s=50,
                       facecolors=color, edgecolors=color, linewidths=0.8, alpha=0.7)
        else:  # indirect = unfilled
            ax.scatter(pt['acc'], pt['npp'], marker=mk, s=50,
                       facecolors='none', edgecolors=color, linewidths=1.0)

    # Regression lines: solid=direct, dashed=indirect
    for grp in ['hnet', 'control']:
        x_vals = np.array([p['acc'] for p in points if p['group'] == grp and p['net_size'] in m_colors])
        y_vals = np.array([p['npp'] for p in points if p['group'] == grp and p['net_size'] in m_colors])
        if len(x_vals) < 2:
            continue
        slope, intercept, r_value, _, _ = linregress(x_vals, np.log(y_vals))
        x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_fit = np.exp(intercept + slope * x_fit)
        ls = '-' if grp == 'control' else '--'
        ax.plot(x_fit, y_fit, ls=ls, color='black', lw=2, alpha=0.8)
        residuals = np.log(y_vals) - (intercept + slope * x_vals)
        std_r = residuals.std()
        ax.fill_between(x_fit, np.exp(intercept + slope * x_fit - std_r),
                        np.exp(intercept + slope * x_fit + std_r),
                        color='black', alpha=0.08)

    ax.set_yscale('log')
    ax.set_xlabel("Accuracy")
    ax.set_title(title, fontstyle='italic')


# ─── Panel C: Parity Pareto ────

plot_pareto(ax_pareto_parity, parity_pareto_points, 'parity', 'N-Parity')
ax_pareto_parity.set_ylabel("Efficiency")

# ─── Panel D: DMS Pareto ────

dms_pareto_points = [{'group': p['group'], 'net_size': p['net_size'],
                       'acc': p['mean_acc'],
                       'npp': n_per_param(p['group'], p['net_size'], 'dms')}
                      for p in dms_pareto if p['net_size'] in m_colors]
plot_pareto(ax_pareto_dms, dms_pareto_points, 'dms', 'N-DMS')

# Pareto legend on DMS panel
pareto_handles = [
    Line2D([0], [0], color="k", lw=2, ls="-"),
    Line2D([0], [0], color="k", lw=2, ls="--"),
]
ax_pareto_dms.legend(pareto_handles, ["Indirect", "Direct"],
                     loc="lower left")

# Panel labels
ax_parity.text(-0.08, 1.08, 'A', fontsize=18, weight='bold', transform=ax_parity.transAxes)
ax_dms.text(-0.08, 1.08, 'B', fontsize=18, weight='bold', transform=ax_dms.transAxes)
ax_pareto_parity.text(-0.08, 1.05, 'C', fontsize=18, weight='bold', transform=ax_pareto_parity.transAxes)
ax_pareto_dms.text(-0.08, 1.05, 'D', fontsize=18, weight='bold', transform=ax_pareto_dms.transAxes)

plt.setp(ax_dms.get_yticklabels(), visible=False)
plt.setp(ax_pareto_dms.get_yticklabels(), visible=False)

out = project_root / "notebooks" / "Combined_Figure_4_4panel_v3.pdf"
plt.savefig(out)
print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
# VERSION 2: 3-row layout
#   Row 1 (thin): Parity accuracy vs epsilon
#   Row 2 (thin): DMS accuracy vs epsilon
#   Row 3: Two Pareto panels side-by-side
# ══════════════════════════════════════════════════════════════════════

fig2 = plt.figure(figsize=(12, 10))
gs2 = GridSpec(3, 2, height_ratios=[0.6, 0.6, 1.0], hspace=0.28, wspace=0.22)

ax2_parity = fig2.add_subplot(gs2[0, :])   # full width
ax2_dms = fig2.add_subplot(gs2[1, :], sharex=ax2_parity)  # full width
ax2_pareto_p = fig2.add_subplot(gs2[2, 0])
ax2_pareto_d = fig2.add_subplot(gs2[2, 1], sharey=ax2_pareto_p)

# ─── Row 1: Parity accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    sub = parity_hnet[parity_hnet['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax2_parity.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                            color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    sub = parity_ctrl[parity_ctrl['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax2_parity.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                            color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax2_parity.set_xscale('log')
ax2_parity.set_ylim(0.4, 1.05)
ax2_parity.set_ylabel("Accuracy")
ax2_parity.set_title("N-Parity", fontstyle='italic')
ax2_parity.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax2_parity.set_xticks([2, 3, 4, 5, 6, 8, 10])
ax2_parity.set_xlim(1.8, 12)
plt.setp(ax2_parity.get_xticklabels(), visible=False)

# Legend
colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
leg1 = ax2_parity.legend(colour_handles, [str(m) for m in M_RANGE],
                         title="M", title_fontsize=14, loc="lower left", ncol=4)
ax2_parity.add_artist(leg1)
style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="k", lw=2.5, ls="--"),
]
ax2_parity.legend(style_handles, ["Direct", "Indirect"], loc="upper right")

# ─── Row 2: DMS accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("hnet", M, TARGET)))
    if epsilons:
        means = [dms_agg[("hnet", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("hnet", M, TARGET, e)]["sem"] for e in epsilons]
        ax2_dms.errorbar(epsilons, means, yerr=sems,
                         color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("control", M, TARGET)))
    if epsilons:
        means = [dms_agg[("control", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("control", M, TARGET, e)]["sem"] for e in epsilons]
        ax2_dms.errorbar(epsilons, means, yerr=sems,
                         color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax2_dms.set_xscale('log')
ax2_dms.set_ylim(0.4, 1.05)
ax2_dms.set_ylabel("Accuracy")
ax2_dms.set_xlabel(r"Perturbation magnitude ($\varepsilon$)")
ax2_dms.set_title("N-DMS", fontstyle='italic')
ax2_dms.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax2_dms.set_xticks([2, 3, 4, 5, 6, 8, 10])
ax2_dms.set_xlim(1.8, 12)

# ─── Row 3: Pareto panels side-by-side ────
plot_pareto(ax2_pareto_p, parity_pareto_points, 'parity', 'N-Parity')
ax2_pareto_p.set_ylabel("Efficiency")

dms_pareto_points2 = [{'group': p['group'], 'net_size': p['net_size'],
                        'acc': p['mean_acc'],
                        'npp': n_per_param(p['group'], p['net_size'], 'dms')}
                       for p in dms_pareto if p['net_size'] in m_colors]
plot_pareto(ax2_pareto_d, dms_pareto_points2, 'dms', 'N-DMS')

pareto_handles = [
    Line2D([0], [0], color="k", lw=2, ls="-"),
    Line2D([0], [0], color="k", lw=2, ls="--"),
]
ax2_pareto_d.legend(pareto_handles, ["Indirect", "Direct"],
                    loc="lower left")

plt.setp(ax2_pareto_d.get_yticklabels(), visible=False)

# Panel labels
ax2_parity.text(-0.04, 1.08, 'A', fontsize=18, weight='bold', transform=ax2_parity.transAxes)
ax2_dms.text(-0.04, 1.08, 'B', fontsize=18, weight='bold', transform=ax2_dms.transAxes)
ax2_pareto_p.text(-0.08, 1.05, 'C', fontsize=18, weight='bold', transform=ax2_pareto_p.transAxes)
ax2_pareto_d.text(-0.08, 1.05, 'D', fontsize=18, weight='bold', transform=ax2_pareto_d.transAxes)

out2 = project_root / "notebooks" / "Combined_Figure_4_3row.pdf"
plt.savefig(out2)
print(f"Saved: {out2}")


# ══════════════════════════════════════════════════════════════════════
# VERSION 2b: 3-row, combined Pareto in single panel
#   Row 1 (thin): Parity accuracy vs epsilon
#   Row 2 (thin): DMS accuracy vs epsilon
#   Row 3: Single combined Pareto panel
# ══════════════════════════════════════════════════════════════════════

fig2b = plt.figure(figsize=(8, 11))
gs2b = GridSpec(3, 1, height_ratios=[0.4, 0.4, 1.2], hspace=0.30)

ax2b_par = fig2b.add_subplot(gs2b[0])
ax2b_dms = fig2b.add_subplot(gs2b[1], sharex=ax2b_par)
ax2b_pareto = fig2b.add_subplot(gs2b[2])

# ─── Row 1: Parity accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    sub = parity_hnet[parity_hnet['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax2b_par.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                          color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    sub = parity_ctrl[parity_ctrl['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax2b_par.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                          color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax2b_par.set_xscale('log')
ax2b_par.set_ylim(0.4, 1.05)
ax2b_par.set_xlim(1.8, 16)
ax2b_par.set_ylabel("Accuracy")
ax2b_par.set_title("N-Parity", fontstyle='italic')
ax2b_par.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax2b_par.set_xticks([2, 3, 4, 5, 6, 8, 10, 14])
ax2b_par.axvline(PARETO_EPSILON, color='gray', ls=':', lw=1.2, alpha=0.6, zorder=0)
plt.setp(ax2b_par.get_xticklabels(), visible=False)

style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="k", lw=2.5, ls="--"),
]
ax2b_par.legend(style_handles, ["Direct", "Indirect"], loc="upper right",
                handlelength=1.2, handletextpad=0.4)

# ─── Row 2: DMS accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("hnet", M, TARGET)))
    if epsilons:
        means = [dms_agg[("hnet", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("hnet", M, TARGET, e)]["sem"] for e in epsilons]
        ax2b_dms.errorbar(epsilons, means, yerr=sems,
                          color=color, ls=':', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("control", M, TARGET)))
    if epsilons:
        means = [dms_agg[("control", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("control", M, TARGET, e)]["sem"] for e in epsilons]
        ax2b_dms.errorbar(epsilons, means, yerr=sems,
                          color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax2b_dms.set_xscale('log')
ax2b_dms.set_ylim(0.4, 1.05)
ax2b_dms.set_xlim(1.8, 16)
ax2b_dms.set_ylabel("Accuracy")
ax2b_dms.set_xlabel(r"Perturbation magnitude ($\varepsilon$)")
ax2b_dms.set_title("N-DMS", fontstyle='italic')
ax2b_dms.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax2b_dms.set_xticks([2, 3, 4, 5, 6, 8, 10, 14])
ax2b_dms.axvline(PARETO_EPSILON, color='gray', ls=':', lw=1.2, alpha=0.6, zorder=0)

colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
ax2b_dms.legend(colour_handles, [str(m) for m in M_RANGE],
                title="M", title_fontsize=14, loc="lower left", ncol=2,
                handlelength=1.0, handletextpad=0.4, columnspacing=0.8)

# ─── Row 3: Combined Pareto ────

# Parity points — circles, filled=direct, unfilled=indirect
for pt in parity_pareto_points:
    M = pt['net_size']
    if M not in m_colors:
        continue
    color = m_colors[M]
    if pt['group'] == 'control':  # direct = filled
        ax2b_pareto.scatter(pt['acc'], pt['npp'], marker='o', s=40,
                            facecolors=color, edgecolors=color, linewidths=0.8, alpha=0.7)
    else:  # indirect = unfilled
        ax2b_pareto.scatter(pt['acc'], pt['npp'], marker='o', s=40,
                            facecolors='none', edgecolors=color, linewidths=1.0)

# DMS points — triangles, filled=direct, unfilled=indirect
dms_pareto_points_combined = [
    {'group': p['group'], 'net_size': p['net_size'],
     'acc': p['mean_acc'], 'npp': n_per_param(p['group'], p['net_size'], 'dms')}
    for p in dms_pareto if p['net_size'] in m_colors]

for pt in dms_pareto_points_combined:
    M = pt['net_size']
    color = m_colors[M]
    if pt['group'] == 'control':  # direct = filled
        ax2b_pareto.scatter(pt['acc'], pt['npp'], marker='^', s=35,
                            facecolors=color, edgecolors=color, linewidths=0.8, alpha=0.7)
    else:  # indirect = unfilled
        ax2b_pareto.scatter(pt['acc'], pt['npp'], marker='^', s=35,
                            facecolors='none', edgecolors=color, linewidths=1.0)

# Regression lines — dark=parity, light=DMS; solid=direct, dashed=indirect
TASK_SHADE = {'parity': 'black', 'dms': '#BBBBBB'}
for task_label, points in [('parity', parity_pareto_points),
                           ('dms', dms_pareto_points_combined)]:
    line_color = TASK_SHADE[task_label]
    for grp in ['hnet', 'control']:
        x_vals = np.array([p['acc'] for p in points if p['group'] == grp and p['net_size'] in m_colors])
        y_vals = np.array([p['npp'] for p in points if p['group'] == grp and p['net_size'] in m_colors])
        if len(x_vals) < 2:
            continue
        slope, intercept, *_ = linregress(x_vals, np.log(y_vals))
        x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_fit = np.exp(intercept + slope * x_fit)
        ls = '-' if grp == 'control' else '--'
        ax2b_pareto.plot(x_fit, y_fit, ls=ls, color=line_color, lw=2, alpha=0.8)
        residuals = np.log(y_vals) - (intercept + slope * x_vals)
        std_r = residuals.std()
        ax2b_pareto.fill_between(x_fit,
                                 np.exp(intercept + slope * x_fit - std_r),
                                 np.exp(intercept + slope * x_fit + std_r),
                                 color=line_color, alpha=0.06)

ax2b_pareto.set_yscale('log')
ax2b_pareto.set_xlabel("Accuracy")
ax2b_pareto.set_ylabel(r"Efficiency ($\frac{N_{\max}}{|\mathbf{\Theta}|}$)")
ax2b_pareto.text(0.95, 0.95, r'$\varepsilon = %.1f$' % PARETO_EPSILON,
                 transform=ax2b_pareto.transAxes, fontsize=10, color='gray',
                 ha='right', va='top')

# Legend — line styles + marker shapes (dark=parity, light=DMS)
pareto_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="k", lw=2.5, ls="--"),
    Line2D([0], [0], marker='o', color='k', ls='none', ms=7, markerfacecolor='k'),
    Line2D([0], [0], marker='^', color='#BBBBBB', ls='none', ms=7, markerfacecolor='#BBBBBB'),
]
ax2b_pareto.legend(pareto_handles,
                   ["Direct", "Indirect", "Parity", "DMS"],
                   loc="lower left", ncol=2, fontsize=13,
                   handlelength=1.5, handletextpad=0.4)

ax2b_par.text(-0.06, 1.08, 'A', fontsize=18, weight='bold', transform=ax2b_par.transAxes)
ax2b_dms.text(-0.06, 1.08, 'B', fontsize=18, weight='bold', transform=ax2b_dms.transAxes)
ax2b_pareto.text(-0.06, 1.03, 'C', fontsize=18, weight='bold', transform=ax2b_pareto.transAxes)

out2b = project_root / "notebooks" / "Combined_Figure_4_3panel_v4.pdf"
plt.savefig(out2b)
print(f"Saved: {out2b}")
plt.show()


# ══════════════════════════════════════════════════════════════════════
# VERSION 3: 2×2 grid, left=parity right=DMS, top=accuracy bottom=pareto
# Tighter packing, keep more epsilon values
# ══════════════════════════════════════════════════════════════════════

fig3 = plt.figure(figsize=(12, 9))
gs3 = GridSpec(2, 2, height_ratios=[0.55, 1], hspace=0.30, wspace=0.12)

ax3_acc_p = fig3.add_subplot(gs3[0, 0])
ax3_acc_d = fig3.add_subplot(gs3[0, 1], sharey=ax3_acc_p)
ax3_par_p = fig3.add_subplot(gs3[1, 0])
ax3_par_d = fig3.add_subplot(gs3[1, 1], sharey=ax3_par_p)

# ─── Top-left: Parity accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    sub = parity_hnet[parity_hnet['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax3_acc_p.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                           color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    sub = parity_ctrl[parity_ctrl['NET_SIZE'] == M].sort_values('epsilon')
    if not sub.empty:
        ax3_acc_p.errorbar(sub['epsilon'], sub['mean_accuracy'], yerr=sub['sem_accuracy'],
                           color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax3_acc_p.set_xscale('log')
ax3_acc_p.set_ylim(0.4, 1.05)
ax3_acc_p.set_xlim(1.8, 16)
ax3_acc_p.set_ylabel("Accuracy")
ax3_acc_p.set_xlabel(r"Perturbation magnitude ($\varepsilon$)")
ax3_acc_p.set_title("N-Parity", fontstyle='italic')
ax3_acc_p.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax3_acc_p.set_xticks([2, 3, 4, 5, 6, 8, 10, 14])
ax3_acc_p.axvline(PARETO_EPSILON, color='gray', ls=':', lw=1.2, alpha=0.6, zorder=0)
ax3_acc_p.text(PARETO_EPSILON * 1.05, 0.42, r'$\varepsilon_{\mathrm{Pareto}}$',
               fontsize=10, color='gray', alpha=0.8)

colour_handles = [Line2D([0], [0], color=c, lw=3) for c in colors_hiroshige]
leg1 = ax3_acc_p.legend(colour_handles, [str(m) for m in M_RANGE],
                        title="M", title_fontsize=14, loc="lower left", ncol=2)
ax3_acc_p.add_artist(leg1)
style_handles = [
    Line2D([0], [0], color="k", lw=2.5, ls="-"),
    Line2D([0], [0], color="k", lw=2.5, ls="--"),
]
ax3_acc_p.legend(style_handles, ["Direct", "Indirect"], loc="upper right")

# ─── Top-right: DMS accuracy ────
for M in M_RANGE:
    color = m_colors[M]
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("hnet", M, TARGET)))
    if epsilons:
        means = [dms_agg[("hnet", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("hnet", M, TARGET, e)]["sem"] for e in epsilons]
        ax3_acc_d.errorbar(epsilons, means, yerr=sems,
                           color=color, ls='--', lw=2.5, marker='o', ms=3, capsize=2, alpha=0.9)
    epsilons = sorted(set(k[3] for k in dms_agg if k[:3] == ("control", M, TARGET)))
    if epsilons:
        means = [dms_agg[("control", M, TARGET, e)]["mean"] for e in epsilons]
        sems = [dms_agg[("control", M, TARGET, e)]["sem"] for e in epsilons]
        ax3_acc_d.errorbar(epsilons, means, yerr=sems,
                           color=color, ls='-', lw=2.5, marker='s', ms=3, capsize=2, alpha=0.9)

ax3_acc_d.set_xscale('log')
ax3_acc_d.set_ylim(0.4, 1.05)
ax3_acc_d.set_xlim(1.8, 16)
ax3_acc_d.set_xlabel(r"Perturbation magnitude ($\varepsilon$)")
ax3_acc_d.set_title("N-DMS", fontstyle='italic')
ax3_acc_d.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax3_acc_d.set_xticks([2, 3, 4, 5, 6, 8, 10, 14])
ax3_acc_d.axvline(PARETO_EPSILON, color='gray', ls=':', lw=1.2, alpha=0.6, zorder=0)
ax3_acc_d.text(PARETO_EPSILON * 1.05, 0.42, r'$\varepsilon_{\mathrm{Pareto}}$',
               fontsize=10, color='gray', alpha=0.8)
plt.setp(ax3_acc_d.get_yticklabels(), visible=False)

# ─── Bottom-left: Parity Pareto ────
plot_pareto(ax3_par_p, parity_pareto_points, 'parity', '')
ax3_par_p.set_ylabel("Efficiency")
ax3_par_p.text(0.95, 0.95, r'$\varepsilon = %.1f$' % PARETO_EPSILON,
               transform=ax3_par_p.transAxes, fontsize=10, color='gray',
               ha='right', va='top')

# ─── Bottom-right: DMS Pareto ────
dms_pareto_points3 = [{'group': p['group'], 'net_size': p['net_size'],
                        'acc': p['mean_acc'],
                        'npp': n_per_param(p['group'], p['net_size'], 'dms')}
                       for p in dms_pareto if p['net_size'] in m_colors]
plot_pareto(ax3_par_d, dms_pareto_points3, 'dms', '')
ax3_par_d.text(0.95, 0.95, r'$\varepsilon = %.1f$' % PARETO_EPSILON,
               transform=ax3_par_d.transAxes, fontsize=10, color='gray',
               ha='right', va='top')
plt.setp(ax3_par_d.get_yticklabels(), visible=False)

pareto_handles = [
    Line2D([0], [0], color="k", lw=2, ls="-"),
    Line2D([0], [0], color="k", lw=2, ls="--"),
]
ax3_par_d.legend(pareto_handles, ["Indirect", "Direct"],
                 loc="lower left")

ax3_acc_p.text(-0.08, 1.08, 'A', fontsize=18, weight='bold', transform=ax3_acc_p.transAxes)
ax3_acc_d.text(-0.08, 1.08, 'B', fontsize=18, weight='bold', transform=ax3_acc_d.transAxes)
ax3_par_p.text(-0.08, 1.05, 'C', fontsize=18, weight='bold', transform=ax3_par_p.transAxes)
ax3_par_d.text(-0.08, 1.05, 'D', fontsize=18, weight='bold', transform=ax3_par_d.transAxes)

out3 = project_root / "notebooks" / "Combined_Figure_4_2x2_v6.pdf"
plt.savefig(out3)
print(f"Saved: {out3}")
plt.show()
