import os
import json

import torch

from src.models.RNN_hyper import FeedForwardHyperNetwork


def load_and_hydrate_hypernetwork(full_path, device='cpu', configs_file_name='configs.json'):
    parent_dir = os.path.dirname(full_path)
    file_path = os.path.join(parent_dir, configs_file_name)
    with open(file_path, 'r') as f:
        configs = json.load(f)
    hypernet = init_hypernet(configs).to(device)
    state_dict = torch.load(full_path, map_location=torch.device(device))['state_dict']
    hypernet.load_state_dict(state_dict, strict=False)

    return hypernet, configs

def init_hypernet(CONFIGS):
    # init new model
    # print(CONFIGS['NET_SIZE'])
    # if type(CONFIGS['NET_SIZE']) != list:  # todo: fix this
    #     NET_SIZE = [[int(CONFIGS['NET_SIZE'])]] * CONFIGS['MAX_DEPTH']
    # else:
    #     NET_SIZE = CONFIGS['NET_SIZE']

    NET_SIZE = int(CONFIGS['NET_SIZE'])
    hypernet = FeedForwardHyperNetwork(n_source=NET_SIZE,
                                       n_target=NET_SIZE,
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
    return hypernet


def init_hierarchical_model(CONFIGS):
    # init new model
    # print(CONFIGS['NET_SIZE'])
    if type(CONFIGS['NET_SIZE']) != list:  # todo: fix this
        NET_SIZE = [[int(CONFIGS['NET_SIZE'])]] * CONFIGS['MAX_DEPTH']
    else:
        NET_SIZE = CONFIGS['NET_SIZE']

    if CONFIGS.get('FREEZE_BY_NO_GRAD') is None:
        CONFIGS['FREEZE_BY_NO_GRAD'] = True

    # print(NET_SIZE)
    # print(CONFIGS)
    rnn = RNN_hier.RNN_Hierarchical(max_depth=CONFIGS['MAX_DEPTH'],
                                 input_size=CONFIGS['INPUT_SIZE'],
                                 net_size=NET_SIZE,  # todo: fix
                                 device=CONFIGS['DEVICE'],
                                 num_classes=CONFIGS['NUM_CLASSES'],
                                 bias=CONFIGS['BIAS'],
                                 num_readout_heads_per_mod=CONFIGS['NUM_READOUT_HEADS_PER_MOD'],
                                 fixed_tau_val=1.,
                                 train_tau=CONFIGS['TRAIN_TAU'],
                                 freeze_by_no_grad=CONFIGS['FREEZE_BY_NO_GRAD'],
                                 )
    return rnn


if __name__ == '__main__':

    state_path = "../../trained_models/test/rnn_0_hypernet_N58"
    hypernet = load_and_hydrate_hypernetwork(full_path=state_path)
    # rnn = torch.load(state_path, map_location=torch.device('cpu'))