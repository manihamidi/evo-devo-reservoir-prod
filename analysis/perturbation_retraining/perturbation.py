import json
import subprocess
from datetime import datetime
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from typing import Sequence

import torch.nn as nn

from src.utils import load_and_hydrate_hierarchical_model, load_and_hydrate_hypernet, slurm
from training.train_growth import (get_paths_to_network_files,
                                   ModelWithHyperNet, Model, Curriculum,
                                   Tester, Task, pick_task_func)


def get_git_provenance():
    """Return a dict with git commit hash, branch, and dirty status."""
    info = {}
    try:
        info['git_commit'] = subprocess.check_output(
            ['git', 'log', '--oneline', '-1'], stderr=subprocess.DEVNULL).decode().strip()
        info['git_branch'] = subprocess.check_output(
            ['git', 'branch', '--show-current'], stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(
            ['git', 'status', '--porcelain'], stderr=subprocess.DEVNULL).decode().strip()
        info['git_dirty'] = bool(dirty)
        info['git_diff_stat'] = subprocess.check_output(
            ['git', 'diff', '--stat', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    except Exception as e:
        info['git_error'] = str(e)
    return info


class DataLogger:
    def __init__(self, perturb_dir, configs, file_tag):
        self.perturb_dir = perturb_dir
        self.configs = configs
        self.dir_path = Path(perturb_dir)
        target_layers = configs['TARGET_LAYERS'].replace('_', '')  # w_ff_in → wffin
        file_tag = '_'.join([file_tag, target_layers , str(configs['PARALLEL_REPLICA_ID'])])
        self.output_path = self.dir_path / f"{file_tag}_pert_results.pkl"
        self.results = []

    def append(self, result, epsilon, serial_replica_id, targets):
        accuracies = result.detach().numpy()
        d = {'accuracy': accuracies,
                'epsilon': epsilon,
                'serial_replica_id': serial_replica_id,
             'targets': targets}
        # d.update(self.configs)
        self.results.append(d)

    def save(self):
        print(f"Saving perturbation results to {self.output_path}")
        with open(self.output_path, "wb") as f:
            pickle.dump(self.results, f)

    def dump_configs(self):
        configs_path = self.dir_path / "perturb_configs.json"
        payload = dict(self.configs)
        payload['_provenance'] = {
            'run_timestamp': datetime.now().isoformat(),
            'perturb_dir': str(self.perturb_dir),
            **get_git_provenance(),
        }
        with open(configs_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)


def perturb_model(
    model: torch.nn.Module,
    layer_patterns: Sequence[str],
    eps: float,
    max_depth: int,
    *,
    generator: torch.Generator | None = None,
) -> None:
    """In‑place, norm‑scaled weight perturbation with arbitrary depth offset.

    Parameters
    ----------
    model : torch.nn.Module
        Hydrated RNN instance whose parameters will be altered.
    layer_patterns : Sequence[str]
        Patterns like "{depth}:w_hh.weight" or "{depth}:input_layers.weight".
        The token "{depth}" will be replaced by *depth indices* in the
        half‑open range [``start_depth``, ``max_depth``).
    eps : float
        Perturbation magnitude ε.  If 0 the function does nothing.
    max_depth : int
        Upper bound (exclusive) on depth indices to visit.
    start_depth : int, optional (default=0)
        First depth index to consider.  Use 1 if your model layers are numbered
        "1:..." instead of "0:...".
    generator : torch.Generator, optional
        RNG for deterministic perturbations.
    """

    if eps == 0:
        return  # nothing to do

    named_params = dict(model.named_parameters())

    with torch.no_grad():
        for pattern in layer_patterns:
            start_depth = 1 if 'w_ff_in' in pattern else 0
            for depth in range(start_depth, max_depth):
                key = pattern.format(depth=depth)
                param = named_params.get(key)
                if param is None:
                    continue  # layer missing at this depth

                delta = torch.randn_like(param) # ,generator=generator)
                delta_norm = torch.linalg.norm(delta, ord="fro")
                weight_norm = torch.linalg.norm(param, ord="fro")

                # W ← W + ε · (‖W‖/‖Δ‖) · Δ
                # param.add_(eps * weight_norm / delta_norm * delta)
                # W ← W + ε · (Δ/‖Δ‖)
                param.add_(eps * (delta / delta_norm))

def setup(path_to_rnn, path_to_hypernet):

    network, CONFIGS = load_and_hydrate_hierarchical_model(path_to_rnn,
                                                           device='cpu',
                                                           configs_file_name='configs.json',
                                                            # must be false to so  w_ff are
                                                           # initialized as parameters with .weight
                                                           # attributes we can write to.
                                                           hyper_w_ff_value=False)
    checkpoint_depth = network.current_depth.item()


    if path_to_hypernet is not None:
        hypernet = load_and_hydrate_hypernet(path_to_hypernet, device='cpu',
                                             configs_file_name='configs.json')

        model = ModelWithHyperNet(network=network, hypernet=hypernet,
                                  criterion=nn.CrossEntropyLoss())

        # Set the w_ff_in learned by the hypernet.
        Curriculum._initialize_by_hypernet(model,
                                           d_start=1,
                                           d_end=checkpoint_depth)

    else:
        model = Model(network=network, criterion=nn.CrossEntropyLoss())


    TASK_FUNCTION = pick_task_func(CONFIGS)
    task = Task(task_function=TASK_FUNCTION, configs=CONFIGS)

    tester = Tester(task=task, test_steps=CONFIGS['TEST_STEPS'],
                        testing_period=None)

    return model, tester

def make_perturb_dir_and_log_name(path_to_rnn, checkpoint_n,
                                  parallel_replica_id):
    subdir = path_to_rnn.parent
    env_vars = slurm.get_env_vars()
    timestamp = datetime.now().strftime("%y-%m-%d-%H_%M_%S")
    stamp = env_vars["SLURM_ARRAY_JOB_ID"] if env_vars["SLURM_ARRAY_JOB_ID"] else timestamp
    pert_dir = os.path.join(subdir, f'perturbation_exp_{stamp}_N{checkpoint_n}')
    os.makedirs(pert_dir, exist_ok=True)
    file_tag = f"{env_vars['PARAMS_ID']}_{parallel_replica_id}"
    return pert_dir, file_tag

def parse_target_layers(target_layer_str):
    target_layers = target_layer_str.split('+')

    patterns = []
    for target in target_layers:
        patterns.append("module_dict.{depth}:" + target + ".weight")
    return patterns

def main(configs):
    slurm_dir = configs['SLURM_DIR']
    subdir_id = configs['SUBDIR_ID']
    checkpoint_n = configs['CHECKPOINT_N']
    n_replicas = configs['SERIAL_REPLICAS']
    target_names = configs['TARGET_LAYERS']
    eps_start = configs['EPS_START']
    eps_end = configs['EPS_END']
    eps_n = configs['EPS_N']
    parallel_replica_id = configs['PARALLEL_REPLICA_ID']

    path_to_rnn, path_to_hypernet, _ = get_paths_to_network_files(
                                                            slurm_dir, subdir_id,
                                                    checkpoint_n=checkpoint_n, strict=False)

    perturb_dir, file_tag = make_perturb_dir_and_log_name(path_to_rnn,
                                                                                            checkpoint_n,
                                                                                        parallel_replica_id)

    logger = DataLogger(perturb_dir=perturb_dir, configs=configs,
                                        file_tag=file_tag)
    logger.dump_configs()

    eps_range = np.logspace(eps_start, eps_end, num=eps_n)
    print("Epsilon range: ", eps_range)
    target_layers = parse_target_layers(target_names)   # ["{depth}:w_hh.weight", "{depth}:input_layers.weight"]
    Ns = list(range(2, checkpoint_n + 1))
    for replica in range(n_replicas):
        for eps in eps_range:
                model, tester = setup(path_to_rnn, path_to_hypernet)
                # Standard 0‑indexed depth
                perturb_model(
                    model=model.network,
                    layer_patterns=target_layers,
                    eps=eps,
                    max_depth=checkpoint_n + 1,
                )
                accuracy = tester.test(model, Ns)  # test starting model  before further training
                logger.append(result=accuracy, epsilon=eps,
                                        serial_replica_id=replica, targets=target_names)
                print(f"eps: {eps},  {accuracy} (for N=[{Ns[0]}-{Ns[-1]}])")

        logger.save()  # this will overwrite the same file but it's ok since the logger maintains results from the earlier replicas and just rewrites them

if __name__ == '__main__':
    from training import configs, config_parser
    perturb_configs = config_parser.parse_args(configs.perturbation_defaults)
    main(configs=perturb_configs)

    # import argparse
    #
    # parser = argparse.ArgumentParser()
    # parser.add_argument('slurm_dir', type=str)
    # parser.add_argument('subdir_id', type=str)
    # parser.add_argument('checkpoint_n', type=int)
    # parser.add_argument('n_replicas', type=int, default=1)
    #
    # main(**vars(parser.parse_args()))

# Example CLI usage:
# python perturbation.py /path/to/slurm/dir subdirectory_id 5
