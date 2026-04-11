"""
Plot DMS Figure 4: Perturbation robustness + Pareto efficiency scatter.

Panel A: Accuracy vs epsilon curves (target=w_ff_in, all M sizes)
Panel B: Accuracy at epsilon~4.64 vs parameter efficiency (n_per_param)

Usage:
    python analysis/plot_dms_figure4.py

Output:
    notebooks/DMS_Figure_4.png
"""

import pickle
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from collections import defaultdict
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))
from param_counts import g_net_param_count, p_net_param_count


BASE = Path("trained_models")

# --- Data sources: (slurm_dir, pert_ts_prefix, group_label) ---
SOURCES = [
    # M=20 hypernet (ferranti original)
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_36_02",
     "perturbation_exp_26-02-26-05_22_53", "hnet"),
    # M=20 control (galvani original)
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_37_46",
     "perturbation_exp_26-02-26-01_24_0", "control"),
    # M=40,60 hypernet (ferranti new)
    (BASE / "SLURM_ARRAY_JOB_ID=None_Feb-26-2026-18_45_47",
     "perturbation_exp_26-03-07", "hnet"),
    # M=40,60 control (galvani new)
    (BASE / "SLURM_ARRAY_JOB_ID=None_Mar-01-2026-11_42_46",
     "perturbation_exp_26-03-07", "control"),
    # M=40,60,80 colleague control (ferranti)
    (BASE / "colleague_control_dms_M40-60-80",
     "perturbation_exp_26-03-08", "control"),
]

TARGET = "w_ff_in"
PARETO_EPSILON = 4.64158883
CHECKPOINT_N = 40
OUTPUT_PATH = Path("notebooks/DMS_Figure_4.png")

# Common g-net hyperparams across all DMS runs
GNET_CONFIG = dict(E=10, D=3, H=16, num_embed_m=80,
                   share_node_embeddings=False,
                   hh_frozen=True, input_frozen=True, include_output=False)


def load_all_results():
    """Load perturbation results from all sources, tagged with M size and group."""
    all_results = []

    for slurm_dir, pert_prefix, group in SOURCES:
        if not slurm_dir.exists():
            print(f"  SKIP: {slurm_dir} not found")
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
            if not pert_dirs:
                continue

            for pd_ in pert_dirs:
                pkls = list(pd_.glob("*_pert_results.pkl"))
                for pkl_path in pkls:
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


def aggregate_curves(results):
    """Group by (group, net_size, targets, epsilon) -> mean/SEM for Panel A."""
    groups = defaultdict(list)
    for entry in results:
        key = (entry["group"], entry["net_size"],
               entry["targets"], float(entry["epsilon"]))
        groups[key].append(float(entry["accuracy"].mean()) / 100.0)

    agg = {}
    for key, accs in groups.items():
        accs = np.array(accs)
        agg[key] = {
            "mean": accs.mean(),
            "sem": accs.std() / np.sqrt(len(accs)),
            "count": len(accs),
        }
    return agg


def aggregate_pareto(results, target, epsilon, tol=0.1):
    """Group by (group, net_size, subdir_id) at a specific epsilon/target -> per-run accuracy."""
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
        points.append({
            "group": group,
            "net_size": net_size,
            "subdir_id": subdir_id,
            "mean_acc": np.mean(accs),
        })
    return points


def compute_n_per_param(group, net_size):
    """Compute parameter efficiency at CHECKPOINT_N."""
    if group == "hnet":
        pcount = g_net_param_count(M=int(net_size), **GNET_CONFIG)
    else:
        pcount = p_net_param_count(N_max=CHECKPOINT_N, M=int(net_size),
                                   hh_frozen=True, input_frozen=True,
                                   include_output=False)
    return CHECKPOINT_N / pcount


def main():
    print("Loading perturbation results...")
    results = load_all_results()
    print(f"  Total entries: {len(results)}")

    agg = aggregate_curves(results)
    pareto = aggregate_pareto(results, TARGET, PARETO_EPSILON)

    m_sizes = sorted(set(k[1] for k in agg.keys()))
    print(f"  M sizes: {m_sizes}")
    print(f"  Pareto points: {len(pareto)}")

    # Print param counts
    for m in m_sizes:
        for grp in ["hnet", "control"]:
            npp = compute_n_per_param(grp, m)
            print(f"  {grp:8s} M={m:2d}: n_per_param = {npp:.6f}")

    # --- Styling ---
    group_labels = {"hnet": "Indirect (g-net)", "control": "Direct"}
    linestyles = {"hnet": "-", "control": "--"}
    markers_line = {"hnet": "o", "control": "s"}
    markers_scatter = {"hnet": "o", "control": "x"}
    m_colors = {20: "#2b6c8a", 40: "#8a5a2b", 60: "#2b8a3e", 80: "#7a2b8a"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 10))

    # ─── Panel A: Accuracy vs epsilon (w_ff_in only) ───
    for m in m_sizes:
        color = m_colors.get(m, "gray")
        for grp in ["hnet", "control"]:
            epsilons = sorted(set(k[3] for k in agg if k[:3] == (grp, m, TARGET)))
            if not epsilons:
                continue
            means = [agg[(grp, m, TARGET, e)]["mean"] for e in epsilons]
            sems = [agg[(grp, m, TARGET, e)]["sem"] for e in epsilons]
            label = f"M={m} {group_labels[grp]}"
            ax1.errorbar(epsilons, means, yerr=sems, label=label,
                         color=color, linestyle=linestyles[grp],
                         marker=markers_line[grp], markersize=3,
                         capsize=2, linewidth=1.5)

    ax1.axvline(x=PARETO_EPSILON, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Perturbation Size ($\epsilon$)", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title(f"Target: {TARGET}", fontsize=13)
    ax1.axhline(y=0.5, color="gray", linestyle=":", alpha=0.3)
    ax1.set_ylim(0.4, 1.0)
    ax1.legend(fontsize=8, loc="upper right")
    ax1.text(-0.08, 1.04, 'A', fontsize=16, fontweight='bold', transform=ax1.transAxes)

    # ─── Panel B: Pareto scatter (accuracy vs efficiency) ───
    from scipy.stats import linregress

    for pt in pareto:
        pt["n_per_param"] = compute_n_per_param(pt["group"], pt["net_size"])

    # Scatter points
    for pt in pareto:
        color = m_colors.get(pt["net_size"], "gray")
        marker = markers_scatter[pt["group"]]
        if marker == "o":
            ax2.scatter(pt["mean_acc"], pt["n_per_param"],
                        facecolors=(*matplotlib.colors.to_rgb(color), 0.3),
                        edgecolors=color, marker=marker, s=60, linewidths=1.2)
        else:
            ax2.scatter(pt["mean_acc"], pt["n_per_param"],
                        color=color, marker=marker, s=60, linewidths=1.5)

    # Regression lines per group
    for grp in ["hnet", "control"]:
        pts = [p for p in pareto if p["group"] == grp]
        if len(pts) < 3:
            continue
        x_vals = np.array([p["mean_acc"] for p in pts])
        y_vals = np.array([p["n_per_param"] for p in pts])

        slope, intercept, r_val, p_val, _ = linregress(x_vals, np.log(y_vals))
        x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_fit = np.exp(intercept + slope * x_fit)
        ax2.plot(x_fit, y_fit, linestyle=linestyles[grp], color="black",
                 linewidth=1.5, label=f"{group_labels[grp]} fit (r={r_val:.2f})")

        # Confidence band
        residuals = np.log(y_vals) - (intercept + slope * x_vals)
        std_resid = residuals.std()
        y_lower = np.exp(intercept + slope * x_fit - std_resid)
        y_upper = np.exp(intercept + slope * x_fit + std_resid)
        ax2.fill_between(x_fit, y_lower, y_upper, color="black", alpha=0.08)

    ax2.set_yscale("log")
    ax2.set_xlabel("Mean Accuracy", fontsize=12)
    ax2.set_ylabel(r"Efficiency ($N_{\mathrm{solved}}$ / #Params)", fontsize=12)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.text(-0.08, 1.04, 'B', fontsize=16, fontweight='bold', transform=ax2.transAxes)

    # ─── Shared legend for M colors + condition markers ───
    color_handles = [Line2D([0], [0], color=m_colors[m], lw=2,
                            label=f"M={m}") for m in m_sizes]
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o",
               markersize=4, lw=1.5, label="Indirect (g-net)"),
        Line2D([0], [0], color="black", linestyle="--", marker="x",
               markersize=5, lw=1.5, label="Direct"),
    ]

    fig.legend(handles=color_handles + style_handles,
               loc="lower center", ncol=len(m_sizes) + 2,
               fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"DMS Perturbation: Robustness & Efficiency (N={CHECKPOINT_N})",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()