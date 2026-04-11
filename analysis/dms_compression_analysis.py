"""
DMS Weight Compression Analysis.

Extracts W^F weight matrices from DMS checkpoints, computes SVD metrics
(temporal rank-90, layerwise rank-90), and saves to pickle for Figures 5 & 6.

Reuses the same pipeline as notebooks/compression_analysis.ipynb but with
DMS checkpoint paths and snapshot_n=30.

Usage:
    python analysis/dms_compression_analysis.py

Output:
    notebooks/pickles/compression_df_dms.pkl
"""

import sys
import re
import json
import gzip
import io
import pickle
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from scipy.stats import entropy as shannon_entropy
from joblib import dump

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load


# ── DMS checkpoint directories ──────────────────────────────────────
BASE = Path("trained_models")
SNAPSHOT_N = 30  # safe for all M sizes (M=80 reaches N=30-31)

SOURCES = {
    "hypernet": BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_36_02",
    "control": BASE / "SLURM_ARRAY_JOB_ID=None_Feb-14-2026-21_37_46",
}

OUTPUT_PATH = Path("notebooks/pickles/compression_df_dms.pkl")


# ── Functions (from compression_analysis.ipynb) ─────────────────────

def find_snapshot_files_flat(root_dir: Path, keyword: str = 'network') -> List[Path]:
    return list(root_dir.glob(f'*/*_{keyword}_*'))


def estimate_entropy(array: np.ndarray, bins: int = 256) -> float:
    hist, _ = np.histogram(array, bins=bins, density=True)
    hist = hist[hist > 0]
    return shannon_entropy(hist)


def compress_joblib(arr: np.ndarray) -> int:
    buffer = io.BytesIO()
    dump(arr, buffer)
    return len(buffer.getvalue())


def compression_gzip_stats(weight_matrices: np.ndarray) -> Dict[str, float]:
    array = weight_matrices.reshape(-1, weight_matrices.shape[-1])
    qarray = np.round(array, decimals=300)
    raw_bytes = qarray.astype(np.float32).tobytes()
    compressed = gzip.compress(raw_bytes)
    return {
        'weight_compression_ratio_gzip': len(compressed) / len(raw_bytes),
        'weight_bytes_raw': len(raw_bytes),
        'weight_bytes_gzip': len(compressed),
    }


def svd_temporal_compressibility(weight_matrices: np.ndarray, threshold: float = 0.9) -> Dict:
    A = weight_matrices.reshape(-1, weight_matrices.shape[-1])  # (M*M, Depth)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    energy = np.cumsum(S**2) / np.sum(S**2)
    rank90 = int(np.searchsorted(energy, threshold) + 1)

    layerwise_ranks = []
    for i in range(weight_matrices.shape[-1]):
        W = weight_matrices[..., i]
        _, S_layer, _ = np.linalg.svd(W, full_matrices=False)
        e = np.cumsum(S_layer**2) / np.sum(S_layer**2)
        r = int(np.searchsorted(e, threshold) + 1)
        layerwise_ranks.append(r)

    return {
        'svd_temporal_rank90': rank90,
        'svd_temporal_energy': energy,
        'svd_temporal_spectrum': S,
        'svd_layerwise_ranks90': layerwise_ranks,
    }


def extract_named_weight_array(state_dict, name, snapshot_n):
    arrays = []
    start_d = 1 if name == 'w_ff_in' else 0
    for d in range(start_d, snapshot_n):
        key = f"module_dict.{d}:{name}.weight"
        if key not in state_dict:
            raise KeyError(f"Expected key '{key}' not found in state_dict.")
        arrays.append(state_dict[key].cpu().numpy())
    return np.stack(arrays, axis=-1)


def get_network_weight_compression_metrics(state_dict, snapshot_n, name='w_ff_in'):
    try:
        weight_array = extract_named_weight_array(state_dict, snapshot_n=snapshot_n, name=name)
        return {
            'weight_array': weight_array,
            'weight_array_shape': weight_array.shape,
            'weight_entropy': estimate_entropy(weight_array),
            'joblib_len': compress_joblib(weight_array),
            **compression_gzip_stats(weight_array),
            **svd_temporal_compressibility(weight_array),
        }
    except Exception as e:
        print(f"  Failed to extract {name}: {e}")
        return {'weight_array': None, 'svd_temporal_rank90': None, 'svd_layerwise_ranks90': None}


def get_hypernet_compression_metrics(state_file, snapshot_n):
    try:
        hypernet = load.load_and_hydrate_hypernet(
            state_file, device='cpu', configs_file_name='configs.json'
        )
        all_weights = []
        for c in range(1, snapshot_n):
            weights = hypernet.forward_all(context=c).t().detach().cpu().numpy()
            all_weights.append(weights)
        weight_array = np.stack(all_weights, axis=-1)
        return {
            'weight_array': weight_array,
            'weight_array_shape': weight_array.shape,
            'weight_entropy': estimate_entropy(weight_array),
            'joblib_len': compress_joblib(weight_array),
            **compression_gzip_stats(weight_array),
            **svd_temporal_compressibility(weight_array),
        }
    except Exception as e:
        print(f"  Failed to load hypernet from {Path(state_file).name}: {e}")
        return {'weight_array': None, 'svd_temporal_rank90': None, 'svd_layerwise_ranks90': None}


def load_snapshots_by_n(paths, snapshot_n):
    results = []
    pattern = re.compile(r'_(network|hypernet)_N(\d+)')
    for p in paths:
        match = pattern.search(p.name)
        if not match:
            continue
        kind, n_str = match.groups()
        if int(n_str) != snapshot_n:
            continue

        config_path = p.parent / 'configs.json'
        if not config_path.exists():
            continue

        with open(config_path) as f:
            config = json.load(f)

        state_dict = torch.load(p, map_location='cpu')['state_dict']

        if kind == 'network':
            compression_data = get_network_weight_compression_metrics(state_dict, snapshot_n)
        elif kind == 'hypernet':
            compression_data = get_hypernet_compression_metrics(state_file=p, snapshot_n=snapshot_n)
        else:
            continue

        record = {
            'n_val': int(n_str),
            'network_type': kind,
            'state_file': p,
            **compression_data,
            **config,
        }
        results.append(record)

    return results


def main():
    print(f"DMS Compression Analysis (snapshot_n={SNAPSHOT_N})")

    # Control networks
    ctrl_dir = SOURCES["control"]
    print(f"\nLoading control networks from {ctrl_dir.name}...")
    ctrl_paths = find_snapshot_files_flat(ctrl_dir, keyword='network')
    ctrl_records = load_snapshots_by_n(ctrl_paths, SNAPSHOT_N)
    print(f"  Loaded {len(ctrl_records)} control runs")

    # Hypernet
    hnet_dir = SOURCES["hypernet"]
    print(f"\nLoading hypernets from {hnet_dir.name}...")
    hnet_paths = find_snapshot_files_flat(hnet_dir, keyword='hypernet')
    hnet_records = load_snapshots_by_n(hnet_paths, SNAPSHOT_N)
    print(f"  Loaded {len(hnet_records)} hypernet runs")

    # Assemble DataFrame
    df_ctrl = pd.DataFrame(ctrl_records)
    df_ctrl['exp_name'] = 'control'
    df_hnet = pd.DataFrame(hnet_records)
    df_hnet['exp_name'] = 'hypernet'
    df_all = pd.concat([df_ctrl, df_hnet], ignore_index=True)

    # Summary
    print(f"\nTotal runs: {len(df_all)}")
    for exp in df_all['exp_name'].unique():
        subset = df_all[df_all['exp_name'] == exp]
        sizes = sorted(subset['NET_SIZE'].unique())
        for s in sizes:
            n = len(subset[subset['NET_SIZE'] == s])
            ranks = subset[subset['NET_SIZE'] == s]['svd_temporal_rank90'].dropna()
            if len(ranks) > 0:
                print(f"  {exp:10s} M={int(s):3d}: {n} runs, rank-90 = {ranks.mean():.1f} +/- {ranks.std():.1f}")
            else:
                print(f"  {exp:10s} M={int(s):3d}: {n} runs (no valid SVD)")

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(df_all, f)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()