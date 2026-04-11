"""
Auto-generate perturbation sweep files by scanning a SLURM directory
for runs that have a specific checkpoint N.

Usage:
    python analysis/generate_perturbation_sweep.py <slurm_dir> [--checkpoint_n 40] [--output sweep_file]

Examples:
    # Scan ferranti hypernet runs, write sweep file
    python analysis/generate_perturbation_sweep.py \
        trained_models/SLURM_ARRAY_JOB_ID=None_Feb-26-2026-18_45_47 \
        --checkpoint_n 40

    # Custom output path
    python analysis/generate_perturbation_sweep.py \
        trained_models/SLURM_ARRAY_JOB_ID=None_Feb-26-2026-18_45_47 \
        --checkpoint_n 40 \
        --output training/param_files/perturbation-hypernet-dms-M40-60-80

Output:
    One line per (subdir, target) with format matching parallel_dispatcher.py expectations.
"""

import argparse
import glob
import os
import re
import json


def find_eligible_subdirs(slurm_dir, checkpoint_n):
    """Find all subdirs that have a checkpoint at the given N."""
    eligible = []
    for entry in sorted(os.listdir(slurm_dir)):
        full = os.path.join(slurm_dir, entry)
        if not os.path.isdir(full) or entry == "logs":
            continue

        m = re.match(r"^(\d+)", entry)
        if not m:
            continue
        subdir_id = int(m.group(1))

        # Check for checkpoint N (both bare files and .zip)
        patterns = [
            os.path.join(full, f"rnn_*_network_N{checkpoint_n}"),
            os.path.join(full, f"rnn_*_network_N{checkpoint_n}.zip"),
        ]
        has_checkpoint = any(glob.glob(p) for p in patterns)

        if has_checkpoint:
            # Read config for summary
            cfg = {}
            cfg_path = os.path.join(full, "configs.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path) as f:
                    cfg = json.load(f)
            eligible.append({
                "subdir_id": subdir_id,
                "subdir_name": entry,
                "net_size": int(cfg.get("NET_SIZE", 0)),
                "seed": int(cfg.get("SEED", 0)),
                "hypernet": cfg.get("HYPERNET_EXPERIMENT", False),
            })

    return eligible


def generate_sweep_lines(slurm_dir, subdirs, checkpoint_n,
                         targets=("w_ff_in", "w_hh"),
                         serial_replicas=30,
                         eps_start=0.3, eps_end=1.4, eps_n=10):
    """Generate sweep file lines for all (subdir, target) combinations."""
    lines = []
    for sub in subdirs:
        for target in targets:
            line = (
                f"--SLURM_DIR={slurm_dir} "
                f"--SUBDIR_ID={sub['subdir_id']} "
                f"--CHECKPOINT_N={checkpoint_n} "
                f"--TARGET_LAYERS={target} "
                f"--SERIAL_REPLICAS={serial_replicas} "
                f"--PARALLEL_REPLICA_ID=0 "
                f"--EPS_START={eps_start} "
                f"--EPS_END={eps_end} "
                f"--EPS_N={eps_n}"
            )
            lines.append(line)
    return lines


def main():
    parser = argparse.ArgumentParser(description="Generate perturbation sweep file")
    parser.add_argument("slurm_dir", help="Path to SLURM directory")
    parser.add_argument("--checkpoint_n", type=int, default=40)
    parser.add_argument("--serial_replicas", type=int, default=30)
    parser.add_argument("--targets", nargs="+", default=["w_ff_in", "w_hh"])
    parser.add_argument("--eps_start", type=float, default=0.3)
    parser.add_argument("--eps_end", type=float, default=1.4)
    parser.add_argument("--eps_n", type=int, default=10)
    parser.add_argument("--output", "-o", help="Output sweep file path (default: auto)")
    args = parser.parse_args()

    if not os.path.isdir(args.slurm_dir):
        print(f"ERROR: Directory not found: {args.slurm_dir}")
        return 1

    eligible = find_eligible_subdirs(args.slurm_dir, args.checkpoint_n)

    # Summary
    print(f"Scanned: {args.slurm_dir}")
    print(f"Checkpoint N={args.checkpoint_n}")
    print(f"Eligible runs: {len(eligible)}")
    by_size = {}
    for s in eligible:
        by_size.setdefault(s["net_size"], []).append(s)
    for size in sorted(by_size):
        seeds = [s["seed"] for s in by_size[size]]
        hnet = by_size[size][0]["hypernet"]
        print(f"  M={size}: {len(seeds)} runs (seeds {seeds}), hypernet={hnet}")

    if not eligible:
        print("No eligible runs found!")
        return 1

    lines = generate_sweep_lines(
        args.slurm_dir, eligible, args.checkpoint_n,
        targets=args.targets,
        serial_replicas=args.serial_replicas,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_n=args.eps_n,
    )

    # Determine output path
    if args.output:
        out_path = args.output
    else:
        basename = os.path.basename(args.slurm_dir.rstrip("/"))
        out_path = f"training/param_files/perturbation-auto-{basename}"
    if not out_path.endswith("_sweep"):
        out_path += "_sweep"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nWrote {len(lines)} lines to: {out_path}")
    print(f"  ({len(eligible)} subdirs × {len(args.targets)} targets)")
    return 0


if __name__ == "__main__":
    exit(main())