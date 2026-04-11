"""
Plot DMS perturbation robustness curves (accuracy vs epsilon).

Loads perturbation result pickles, aggregates across seeds/replicas,
and plots mean +/- SEM for both w_ff_in and w_hh targets.
Supports multiple M sizes in a single figure.

Usage:
    python analysis/plot_dms_perturbation_curves.py

Output:
    notebooks/DMS_perturbation_M20_40_60.png
"""

import pickle
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import glob
import re


BASE = Path("trained_models")

# --- Data sources ---
# Each entry: (slurm_dir, pert_ts_prefix, group_label)
# group_label is "hnet" or "control"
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

OUTPUT_PATH = Path("notebooks/DMS_perturbation_M20_40_60.png")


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

            # Read config for M size
            cfg_path = d / "configs.json"
            if not cfg_path.exists():
                continue
            cfg = json.load(open(cfg_path))
            net_size = int(cfg.get("NET_SIZE", 0))

            # Find perturbation dirs matching prefix
            pert_dirs = [p for p in d.iterdir()
                         if p.is_dir() and p.name.startswith(pert_prefix)]
            if not pert_dirs:
                continue

            for pd in pert_dirs:
                pkls = list(pd.glob("*_pert_results.pkl"))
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


def aggregate(results):
    """Group by (group, net_size, targets, epsilon) and compute mean/SEM."""
    groups = defaultdict(list)
    for entry in results:
        key = (entry["group"], entry["net_size"],
               entry["targets"], float(entry["epsilon"]))
        # accuracy is on 0-100 scale, convert to 0-1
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


def main():
    print("Loading all perturbation results...")
    results = load_all_results()
    print(f"  Total entries: {len(results)}")

    agg = aggregate(results)

    # Discover available M sizes
    m_sizes = sorted(set(k[1] for k in agg.keys()))
    targets = ["w_ff_in", "w_hh"]
    group_labels = {"hnet": "Indirect (g-net)", "control": "Direct"}
    linestyles = {"hnet": "-", "control": "--"}
    markers = {"hnet": "o", "control": "s"}
    m_colors = {20: "#2b6c8a", 40: "#8a5a2b", 60: "#2b8a3e", 80: "#7a2b8a"}

    print(f"  M sizes: {m_sizes}")
    for key, val in sorted(agg.items()):
        grp, m, tgt, eps = key
        print(f"  {group_labels[grp]:20s} | M={m:2d} | {tgt:8s} | eps={eps:6.2f} "
              f"| n={val['count']:4d} | mean_acc={val['mean']:.3f}")

    # Plot: 1 row, 2 cols (w_ff_in, w_hh). Different M as colors, hnet/control as line style.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, target in zip(axes, targets):
        for m in m_sizes:
            color = m_colors.get(m, "gray")
            for grp in ["hnet", "control"]:
                epsilons = sorted(set(k[3] for k in agg if k[:3] == (grp, m, target)))
                if not epsilons:
                    continue
                means = [agg[(grp, m, target, e)]["mean"] for e in epsilons]
                sems = [agg[(grp, m, target, e)]["sem"] for e in epsilons]

                label = f"M={m} {group_labels[grp]}"
                ax.errorbar(epsilons, means, yerr=sems, label=label,
                            color=color, linestyle=linestyles[grp],
                            marker=markers[grp], markersize=3, capsize=2, linewidth=1.5)

        ax.set_xscale("log")
        ax.set_xlabel(r"Perturbation Size ($\epsilon$)", fontsize=12)
        ax.set_title(f"Target: {target}", fontsize=14)
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_ylim(0.4, 1.0)
        ax.legend(fontsize=8, loc="upper right")

    axes[0].set_ylabel("Accuracy", fontsize=12)
    fig.suptitle("DMS Perturbation Robustness (CHECKPOINT_N=40)", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
