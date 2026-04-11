from analysis.hypernets import load
from src.models.RNN_hyper import FeedForwardHyperNetwork
import os
import re
import json
import torch
import numpy as np

from pathlib import Path
from typing import Dict


import re
from pathlib import Path
from typing import Dict



def find_snapshot_files_general(
    path_root: Path,
    keyword: str = 'hypernet',
    max_depth: int = 0
) -> Dict[int, Path]:
    """
    Recursively find files matching '*_{keyword}_N*' and '*_{keyword}_init*' up to a given directory depth.
    
    Args:
        path_root (Path): The root directory to search.
        keyword (str): Keyword to match in filenames. Must be 'hypernet' or 'network'.
        max_depth (int): Maximum directory depth to search (0 = only top-level).
    
    Returns:
        Dict[int, Path]: Mapping from N value to corresponding Path object.
    """
    if keyword not in ('hypernet', 'network'):
        raise ValueError("Keyword must be either 'hypernet' or 'network'.")

    pattern = re.compile(rf'_{keyword}_N(\d+)')
    result = {}

    def is_within_depth(path: Path) -> bool:
        return (len(path.relative_to(path_root).parts) <= max_depth)

    files = [p for p in path_root.rglob(f'*_{keyword}_N*') if is_within_depth(p)]

    for file in files:
        match = pattern.search(file.name)
        if match:
            n_value = int(match.group(1))
            result[n_value] = file

    # Find the init file (assume only one _init per subdir tree)
    init_files = [p for p in path_root.rglob(f'*_{keyword}_init*') if is_within_depth(p)]
    
    if len(init_files) != 1:
        raise Exception(f"Expected a single '*_{keyword}_init' file in {path_root} (up to depth={max_depth}). Got {len(init_files)}: {init_files}")
    else:
        result[0] = init_files[0]

    return result




def find_snapshot_files(path_generalization: Path, keyword: str = 'hypernet') -> Dict[int, Path]:
    """
    Find files matching '*_{keyword}_N*' pattern and return a dictionary
    mapping the extracted N number to the file path.
    
    Args:
        path_generalization (Path): Directory to search.
        keyword (str): Keyword to match in the filename ('hypernet' or 'network'). Default is 'hypernet'.
        
    Returns:
        Dict[int, Path]: Mapping from N number to corresponding Path object.
    """
    if keyword not in ('hypernet', 'network'):
        raise ValueError("Keyword must be either 'hypernet' or 'network'.")
    
    pattern = re.compile(rf'_{keyword}_N(\d+)')
    files = path_generalization.glob(f'*_{keyword}_N*')
    
    result = {}
    for file in files:
        match = pattern.search(file.name)
        if match:
            n_value = int(match.group(1))
            result[n_value] = file
            
    # Also include `_init` file if it exists
    init_files = list(path_generalization.glob(f'*_{keyword}_init*'))
    if len(init_files) != 1: 
        raise Exception(f"Expected a single '*_{keyword}_init' file in {path_generalization}. Got {len(init_files)}: {init_files}")
    else:
        result[0] = init_files[0]
    
    return result

    
def find_max_hypernet_file(folder_path):
    pattern = re.compile(r'^rnn_0_hypernet_N(\d+)$')
    max_n = -1
    max_file = None

    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            n = int(match.group(1))
            if n > max_n:
                max_n = n
                max_file = filename

    return max_file, max_n

def find_max_net_file(folder_path):
    pattern = re.compile(r'^rnn_0_network_N(\d+)$')
    max_n = -1
    max_file = None

    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            n = int(match.group(1))
            if n > max_n:
                max_n = n
                max_file = filename

    return max_file

def get_hypernet_weights(path):
    h0_path = path +"\\rnn_0_hypernet_N3"
    
    file_name, N_max = find_max_hypernet_file(path)
    h1_path = path + "\\" + file_name
    r_path = path +"\\rnn_0_network_N3"

    config_path = path + '\\configs.json'

    with open(config_path, 'r') as f:
        configs = json.load(f)

    hypernet0 = load.init_hypernet(configs).to('cpu')
    state_dict0 = torch.load(h0_path, map_location=torch.device('cpu'))['state_dict']
    hypernet0.load_state_dict(state_dict0, strict=False)


    hypernet1 = load.init_hypernet(configs).to('cpu')
    state_dict1 = torch.load(h1_path, map_location=torch.device('cpu'))['state_dict']
    hypernet1.load_state_dict(state_dict1, strict=False)


    W_r = torch.load(r_path)['state_dict']['module_dict.0:w_hh.weight'].numpy()

    WF_0 = []
    for i in range(60):
        WF_0.append(hypernet0.forward_all(context=i).detach().numpy().flatten())
    WF_0 = np.array(WF_0)


    WF_1 = []
    for i in range(60):
        WF_1.append(hypernet1.forward_all(context=i).detach().numpy().flatten())
    WF_1 = np.array(WF_1)
    
    
    return W_r, WF_0, WF_1, N_max

def get_trained_net_weights(path):
    
    r0_path = path +"\\rnn_0_network_N3"
    r1_path = path + "\\" + find_max_net_file(path)
    config_path = path + '\\configs.json'

    W_r = torch.load(r0_path)['state_dict']['module_dict.0:w_hh.weight'].numpy()

    W_FF_0 = torch.load(r0_path)['state_dict']['module_dict.1:w_ff_in.weight'].numpy().flatten()
    
    W_FF_1 = []

    for i in range(1, 64):
        W_FF_1.append(torch.load(r1_path)['state_dict'][f'module_dict.{i}:w_ff_in.weight'].numpy().flatten())

    W_FF_1 = np.array(W_FF_1)
    
    return W_r, W_FF_0, W_FF_1
