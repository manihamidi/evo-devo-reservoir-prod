import os
import json
from pathlib import Path

import torch
from src.models import RNN_hier, RNN_hyper


def load_and_hydrate_hypernet(full_path, device='cpu', configs_file_name='configs.json'):
    """ Loads the parameters of a hypernet and initializes the FeedForwardHyperNetwork object with it.

    Parameters
    ----------
    full_path
    device
    configs_File_name

    Returns
    -------
    instances of FeedForwardHyperNetwork
    """
    parent_dir = Path(full_path).parent
    configs_path = Path(parent_dir / configs_file_name)
    with open(configs_path, 'r') as f:
        CONFIGS = json.load(f)

    module_size = int(CONFIGS['NET_SIZE'])

    hypernet = RNN_hyper.FeedForwardHyperNetwork(n_source=module_size,
                                       n_target=module_size,
                                       num_contexts=CONFIGS['N_MAX'],
                                       context_embedding_dim=CONFIGS['CONTEXT_EMBEDDING_DIM'],
                                       idx_embedding_dim=CONFIGS['IDX_EMBEDDING_DIM'],
                                       hidden_dim=CONFIGS['HYPER_HIDDEN_DIM'],
                                       mlp_depth=CONFIGS['HYPER_DEPTH'],
                                       batchnorm=CONFIGS['HYPER_BATCH_NORM'],
                                       use_fourier=CONFIGS['HYPER_USE_FOURIER'],
                                       fourier_dim=CONFIGS['HYPER_FOURIER_DIM'],
                                       fourier_scale=CONFIGS['HYPER_FOURIER_SCALE'],
                                       )
    hypernet.load_state_dict(torch.load(full_path, map_location=torch.device(device))['state_dict'], strict=False)
    hypernet.to(device)

    return hypernet

def load_and_hydrate_hierarchical_model(full_path, device='cpu', configs_file_name='configs.json',
                                        hyper_w_ff_value=None):
    """
    Loads and initializes the RNN_Hierarchical model and its associated configurations from a specified
    file path. The function reads the model's configuration file, initializes the model using the
    specified configurations, loads the model's pre-trained weights, and maps the model to the
    provided computational device.

    Parameters
    ----------
    full_path : str
        The full file path to the saved state dictionary of the hierarchical model.
    device : str, optional
        The computational device on which the model is mapped (default is 'cpu', for CPU usage).
    configs_file_name : str, optional
        The file name of the JSON-formatted configuration file that stores the model's parameters
        (default is 'configs.json').
    hyper_w_ff_value: bool, when None, value provided in configs.json is used, if True|False,
        then provided value is used as the value of the hyper_w_ff argument of the model constructor

    Returns
    -------
    tuple
        A tuple containing the initialized model: `rnn`, which is the hierarchical RNN model,
        and `configs`, which is a dictionary containing the model's configuration parameters.

    """
    parent_dir = os.path.dirname(full_path)
    file_path = os.path.join(parent_dir, configs_file_name)
    with open(file_path, 'r') as f:
        configs = json.load(f)

    module_size = int(configs['NET_SIZE'])
    NET_SIZE = [[module_size]] * configs['MAX_DEPTH']

    hyper_w_ff = hyper_w_ff_value if hyper_w_ff_value is not None else configs['HYPERNET_EXPERIMENT']
    rnn = RNN_hier.RNN_Hierarchical(max_depth=configs['MAX_DEPTH'],
                                 input_size=configs['INPUT_SIZE'],
                                 net_size=NET_SIZE,  # todo: fix
                                 device=device,  # use target device, not original config's device
                                 num_classes=configs['NUM_CLASSES'],
                                 bias=configs['BIAS'],
                                 num_readout_heads_per_mod=configs['NUM_READOUT_HEADS_PER_MOD'],
                                 fixed_tau_val=1.,
                                 train_tau=configs['TRAIN_TAU'],
                                 freeze_by_no_grad=configs['FREEZE_BY_NO_GRAD'],
                                 hyper_w_ff=hyper_w_ff,
                                 )
    rnn.load_state_dict(torch.load(full_path, map_location=torch.device(device))['state_dict'], strict=False)
    rnn = rnn.to(device)
    rnn.device = device  # Update string attribute to match actual device
    print(f"[load.py] Model loaded to {device}, input_layers on {rnn.module_dict['0:input_layers'].weight.device}")
    return rnn, configs



