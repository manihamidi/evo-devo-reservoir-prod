"""Analyze training results from checkpoint directories (configs.json + *_stats.npy).

Companion to analyze_cluster_logs.py, which parses .out log files.
This script reads the structured output files directly, giving access to
per-step loss traces and accurate max_N progression.

Produces:
- Tabular summary (per-run and grouped by NET_SIZE / W_FF_NOISE)
- Learning curves (N solved vs epoch)
- Loss curves
- Max N histogram

Usage:
    python analysis/analyze_checkpoints.py <dir_1> <dir_2> [--labels Hypernet Direct]
    python analysis/analyze_checkpoints.py <dir_1> --group-by-noise
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_run(run_dir):
    """Load a single run from its checkpoint directory.

    Returns dict with:
        dir: str
        seed: int
        net_size: int
        w_ff_noise: float
        is_hypernet: bool
        max_n: int
        n_epochs: int
        loss: list[float]       (per-epoch mean loss)
        accuracy: list[float]   (per-epoch accuracy)
        max_N: list[int]        (max N solved after each epoch)
        time: list[float]       (cumulative wall time)
    """
    run_dir = Path(run_dir)
    cfg_path = run_dir / 'configs.json'
    if not cfg_path.exists():
        return None

    with open(cfg_path) as f:
        cfg = json.load(f)

    result = {
        'dir': str(run_dir),
        'seed': cfg.get('SEED'),
        'net_size': int(cfg.get('NET_SIZE', 0)),
        'w_ff_noise': cfg.get('W_FF_NOISE', 0.0),
        'hyper_ff_noise': cfg.get('HYPER_FF_NOISE', 0.0),
        'is_hypernet': cfg.get('HYPERNET_EXPERIMENT', False),
        'max_n': 0,
        'n_epochs': 0,
        'loss': [],
        'accuracy': [],
        'max_N': [],
        'time': [],
    }

    # Find stats file
    stats_files = sorted(run_dir.glob('*_stats.npy'))
    if not stats_files:
        return result

    stats = np.load(stats_files[0], allow_pickle=True).item()
    result['loss'] = list(stats.get('loss', []))
    result['accuracy'] = list(stats.get('accuracy', []))
    result['max_N'] = list(stats.get('max_N', []))
    result['time'] = list(stats.get('time', []))
    result['n_epochs'] = len(result['loss'])
    result['max_n'] = max(result['max_N']) if result['max_N'] else 0

    return result


def load_experiment(exp_dir):
    """Load all runs from an experiment directory (SLURM_ARRAY_JOB_ID=...)."""
    exp_dir = Path(exp_dir)
    runs = []
    for sub in sorted(exp_dir.iterdir()):
        if sub.is_dir() and not sub.name.startswith('.'):
            run = load_run(sub)
            if run and run['n_epochs'] > 0:
                runs.append(run)
    return runs


def print_table(runs, label):
    """Print summary table of all runs."""
    print(f"\n{'=' * 100}")
    print(f"  {label}: {len(runs)} runs")
    print(f"{'=' * 100}")
    header = (f"  {'Run':>4} | {'Seed':>4} | {'M':>4} | {'Noise':>6} | "
              f"{'Epochs':>6} | {'MaxN':>5} | {'Final Loss':>10} | "
              f"{'Final Acc':>9} | {'Hypernet':>8}")
    print(header)
    print(f"  {'-' * 92}")

    for i, run in enumerate(runs):
        final_loss = run['loss'][-1] if run['loss'] else 0
        last_acc = run['accuracy'][-1] if run['accuracy'] else 0
        final_acc = np.mean(last_acc) if isinstance(last_acc, (list, np.ndarray)) else last_acc
        noise = run['hyper_ff_noise'] if run['is_hypernet'] else run['w_ff_noise']
        print(f"  {i:>4} | {run['seed']:>4} | {run['net_size']:>4} | "
              f"{noise:>6.2f} | {run['n_epochs']:>6} | {run['max_n']:>5} | "
              f"{final_loss:>10.4f} | {final_acc:>8.1f}% | "
              f"{'yes' if run['is_hypernet'] else 'no':>8}")

    # Summary stats
    max_ns = [r['max_n'] for r in runs]
    print(f"  {'-' * 92}")
    print(f"  Overall Max N: min={min(max_ns)}, max={max(max_ns)}, "
          f"mean={np.mean(max_ns):.1f}, median={np.median(max_ns):.1f}, "
          f"std={np.std(max_ns):.1f}")

    # Breakdown by net_size
    by_size = defaultdict(list)
    for run in runs:
        by_size[run['net_size']].append(run['max_n'])
    for size in sorted(by_size):
        ns = by_size[size]
        print(f"    M={size:>3}: n={len(ns):>2} runs, "
              f"max_N: min={min(ns)}, max={max(ns)}, "
              f"mean={np.mean(ns):.1f}, std={np.std(ns):.1f}")

    # Breakdown by noise level (for control runs)
    noise_vals = set(r['w_ff_noise'] for r in runs if not r['is_hypernet'])
    if len(noise_vals) > 1:
        print(f"\n  Breakdown by W_FF_NOISE:")
        for noise in sorted(noise_vals):
            subset = [r for r in runs if r['w_ff_noise'] == noise]
            ns = [r['max_n'] for r in subset]
            print(f"    noise={noise:.2f}: n={len(ns):>2} runs, "
                  f"max_N: min={min(ns)}, max={max(ns)}, "
                  f"mean={np.mean(ns):.1f}, std={np.std(ns):.1f}")
            for size in sorted(set(r['net_size'] for r in subset)):
                size_ns = [r['max_n'] for r in subset if r['net_size'] == size]
                print(f"      M={size:>3}: {size_ns}")

    return runs


def _group_runs(runs, group_key='net_size'):
    """Group runs by a config key."""
    groups = defaultdict(list)
    for run in runs:
        groups[run[group_key]].append(run)
    return dict(sorted(groups.items()))


_MODE_CMAP = {}
_SIZE_SHADES = {20: 0.9, 40: 0.7, 60: 0.5, 80: 0.35}
_SIZE_LINESTYLES = {20: '-', 40: '--', 60: '-.', 80: ':'}
_NOISE_MARKERS = {0.08: 'o', 0.32: 's'}


def _init_cmaps():
    global _MODE_CMAP
    if HAS_MATPLOTLIB and not _MODE_CMAP:
        _MODE_CMAP = {'Hypernet': plt.cm.Blues, 'Direct': plt.cm.Oranges}


def _get_style(label, net_size):
    _init_cmaps()
    cmap = _MODE_CMAP.get(label, plt.cm.Greys)
    shade = _SIZE_SHADES.get(int(net_size), 0.6)
    ls = _SIZE_LINESTYLES.get(int(net_size), '-')
    return cmap(shade), ls


def plot_results(runs_list, labels, output_path):
    """Generate 4-panel figure from npy data."""
    if not HAS_MATPLOTLIB:
        print("WARNING: matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Build subgroups: (label, net_size, [runs])
    subgroups = []
    for runs, label in zip(runs_list, labels):
        by_size = _group_runs(runs)
        for net_size, subset in by_size.items():
            subgroups.append((label, net_size, subset))

    # --- Plot 1: Learning curves (max_N vs epoch) ---
    ax = axes[0, 0]
    for label, net_size, subset in subgroups:
        color, ls = _get_style(label, net_size)
        for run in subset:
            if run['max_N']:
                ax.plot(range(1, len(run['max_N']) + 1), run['max_N'],
                        alpha=0.15, color=color, linewidth=0.6)
        # Median curve
        max_len = max(len(r['max_N']) for r in subset)
        if max_len > 0:
            medians = []
            for ep in range(max_len):
                vals = [r['max_N'][ep] for r in subset if ep < len(r['max_N'])]
                medians.append(np.median(vals))
            ax.plot(range(1, max_len + 1), medians, color=color,
                    linewidth=2.5, linestyle=ls,
                    label=f'{label} M={int(net_size)}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Max N Solved')
    ax.set_title('Learning Curves: Max N vs Epoch')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Max N histogram ---
    ax = axes[0, 1]
    for label, net_size, subset in subgroups:
        color, _ = _get_style(label, net_size)
        max_ns = [r['max_n'] for r in subset]
        lo, hi = min(max_ns), max(max_ns)
        ax.hist(max_ns, bins=range(lo - 1, hi + 3), alpha=0.5,
                color=color, label=f'{label} M={int(net_size)}',
                edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Max N Solved')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Max N Solved')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')

    # --- Plot 3: Loss curves ---
    ax = axes[1, 0]
    for label, net_size, subset in subgroups:
        color, ls = _get_style(label, net_size)
        for run in subset:
            if run['loss']:
                ax.plot(range(1, len(run['loss']) + 1), run['loss'],
                        alpha=0.15, color=color, linewidth=0.6)
        # Median loss
        max_len = max(len(r['loss']) for r in subset)
        if max_len > 0:
            medians = []
            for ep in range(max_len):
                vals = [r['loss'][ep] for r in subset if ep < len(r['loss'])]
                medians.append(np.median(vals))
            ax.plot(range(1, max_len + 1), medians, color=color,
                    linewidth=2, linestyle=ls,
                    label=f'{label} M={int(net_size)}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Curves')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Plot 4: Wall time per epoch ---
    ax = axes[1, 1]
    for label, net_size, subset in subgroups:
        color, ls = _get_style(label, net_size)
        for run in subset:
            if len(run['time']) > 1:
                dt = np.diff(run['time'])
                n_pts = min(len(dt), len(run['max_N']))
                ax.scatter(run['max_N'][:n_pts], dt[:n_pts],
                           alpha=0.1, color=color, s=6)
        # Median line
        n_to_times = defaultdict(list)
        for run in subset:
            if len(run['time']) > 1:
                dt = np.diff(run['time'])
                n_pts = min(len(dt), len(run['max_N']))
                for j in range(n_pts):
                    n_to_times[run['max_N'][j]].append(dt[j])
        if n_to_times:
            ns_sorted = sorted(n_to_times)
            meds = [np.median(n_to_times[n]) for n in ns_sorted]
            ax.plot(ns_sorted, meds, color=color, linewidth=2, linestyle=ls,
                    marker='o', markersize=3, label=f'{label} M={int(net_size)}')
    ax.set_xlabel('Current N')
    ax.set_ylabel('Epoch Time (s)')
    ax.set_title('Epoch Duration vs N')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlots saved to: {output_path}")


def plot_noise_comparison(runs, output_path):
    """Compare performance across noise levels within a single experiment."""
    if not HAS_MATPLOTLIB:
        print("WARNING: matplotlib not available, skipping plots")
        return

    noise_levels = sorted(set(r['w_ff_noise'] for r in runs))
    if len(noise_levels) < 2:
        print("Only one noise level found, nothing to compare.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(noise_levels)))

    # Panel 1: Max N by net_size, grouped by noise
    ax = axes[0]
    net_sizes = sorted(set(r['net_size'] for r in runs))
    width = 0.8 / len(noise_levels)
    for i, noise in enumerate(noise_levels):
        means, stds, xs = [], [], []
        for j, m in enumerate(net_sizes):
            subset = [r['max_n'] for r in runs
                      if r['w_ff_noise'] == noise and r['net_size'] == m]
            if subset:
                means.append(np.mean(subset))
                stds.append(np.std(subset))
                xs.append(j + i * width)
        ax.bar(xs, means, width, yerr=stds, color=colors[i],
               label=f'noise={noise}', alpha=0.8, capsize=3)
    ax.set_xticks([j + width * (len(noise_levels) - 1) / 2 for j in range(len(net_sizes))])
    ax.set_xticklabels([f'M={m}' for m in net_sizes])
    ax.set_ylabel('Max N Solved')
    ax.set_title('Max N by Module Size and Noise Level')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Panel 2: Learning curves by noise, for largest net_size
    ax = axes[1]
    target_m = net_sizes[0]  # smallest M typically goes furthest
    for i, noise in enumerate(noise_levels):
        subset = [r for r in runs if r['w_ff_noise'] == noise and r['net_size'] == target_m]
        if not subset:
            continue
        max_len = max(len(r['max_N']) for r in subset)
        for r in subset:
            if r['max_N']:
                ax.plot(range(1, len(r['max_N']) + 1), r['max_N'],
                        alpha=0.2, color=colors[i], linewidth=0.6)
        medians = []
        for ep in range(max_len):
            vals = [r['max_N'][ep] for r in subset if ep < len(r['max_N'])]
            medians.append(np.median(vals))
        ax.plot(range(1, max_len + 1), medians, color=colors[i],
                linewidth=2.5, label=f'noise={noise}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Max N Solved')
    ax.set_title(f'Learning Curves (M={target_m}) by Noise Level')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nNoise comparison saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze training results from checkpoint directories')
    parser.add_argument('exp_dirs', nargs='+',
                        help='Experiment directories (SLURM_ARRAY_JOB_ID=...)')
    parser.add_argument('--labels', nargs='+', default=None,
                        help='Labels for each directory (default: auto-detect)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for plots')
    parser.add_argument('--group-by-noise', action='store_true',
                        help='Also produce noise-level comparison plot')
    args = parser.parse_args()

    all_runs_list = []
    auto_labels = []

    for exp_dir in args.exp_dirs:
        runs = load_experiment(exp_dir)
        if not runs:
            print(f"WARNING: No valid runs found in {exp_dir}")
            continue
        all_runs_list.append(runs)
        # Auto-detect label
        if runs[0]['is_hypernet']:
            auto_labels.append('Hypernet')
        else:
            auto_labels.append('Direct')

    labels = args.labels or auto_labels

    if len(labels) != len(all_runs_list):
        print("ERROR: number of labels must match number of experiment directories")
        return

    for runs, label in zip(all_runs_list, labels):
        print_table(runs, label)

    output_path = args.output or str(
        Path(args.exp_dirs[0]).parent / 'checkpoint_analysis.png')
    plot_results(all_runs_list, labels, output_path)

    # Noise comparison
    if args.group_by_noise:
        for runs, label in zip(all_runs_list, labels):
            noise_output = output_path.replace('.png', f'_noise_{label}.png')
            plot_noise_comparison(runs, noise_output)


if __name__ == '__main__':
    main()