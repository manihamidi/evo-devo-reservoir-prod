"""
This file is modified from: https://github.com/CSCfi/slurm-hyper-search/blob/master/generate_params.py

Usage:

python sweep_generator.py --group=prod
"""
import argparse
import itertools
import os

import pandas as pd

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


class EqualTo:
    def __init__(self, field):
        self.field = field


space = {
    'control-frozen-input-noisy-dms': {
        "HYPERNET_EXPERIMENT": [False],
        "N_MAX": [0], # todo: note this is NOT used in FOURIER mode
        "IDX_EMBEDDING_DIM": [0],  # added to configs
        "CONTEXT_EMBEDDING_DIM": EqualTo(field='IDX_EMBEDDING_DIM'),  # added to configs
        "HYPER_DEPTH": [0], # added to configs
        "HYPER_HIDDEN_DIM": [0],
        "HYPER_BATCH_NORM": [False],
        "HYPER_USE_FOURIER": [False],
        "HYPER_FOURIER_DIM": [0],
        "HYPER_FOURIER_SCALE": [0],
        "HYPER_FF_NOISE": [0],  # noise that hypernet adds to each `{depth}:w_ff_in` that it generates.
        "CURRICULUM_INIT_WITH_HNET": [False],  # this is for initialization of FF weights to newly graduated module upon curriculum advance
        "OPTIM_KIND": ['adamw'],  # 'adam', 'adamw', 'sgd'
        "GENERALIZATION_EXPERIMENT": [False],

        'SEED': list(range(4)),
        'NUM_EPOCHS': [600],
        'BATCH_SIZE': [256],
        'TRAINING_STEPS': [600],
        'REPLICAS': [1],
        'TEST_STEPS': [50],
        'DEVICE': ['cpu'],
        'CURRICULUM': ['grow'],
        'W_FF_NOISE': [0.08, 0.32], # this is the epsilon parameter that acts like  HYPER_FF_NOISE in non-hypernet settings, when the `NoisyLinear` module is used for `w_ff_in`
        "GRADIENT_SAVE_INTERVAL": [600],
        # Optimizer & Scheduling
        'LEARNING_RATE': [0.001],
        "WEIGHT_DECAY": [1e-3],  # only valid for AdamW optimizer, sets L2 norm.
        'MOMENTUM': [0],
        'FREEZING_STEPS': [1],
        'GAMMA_INPUT_LAYERS': [0.0],  # GAMMA of 1 means no change in the parameter, 0 means freeze.
        'GAMMA_W_HH': [0.0],
        'GAMMA_W_FF_IN': [1.0],
        'GAMMA_FC': [1.0],
        'GAMMA_TAUS': [1.0],
        "FREEZE_BY_NO_GRAD": [False],  # if True, whole module freezes *after* grad.
        "RESERVOIR_SCHEDULING": [True],  # Whether to schedule the next module too, or just the ones that graduated.
        "SCHEDULE_AT_INIT": [False],
        "SCHEDULE_INPUT_LAYERS": [True],  # todo: perhaps these SCHEDULE_ params are redundant to GAMMA_ params.
        "SCHEDULE_W_HH": [True],
        "SCHEDULE_W_FF_IN": [False],  #EqualTo(field='SCHEDULE_W_HH'),  # [True, False],
        "SCHEDULE_FC": [False],
        "SCHEDULE_TAUS": [False],

        # Duplication Scheme
        'WEIGHT_NOISE': [0.0],
        'BIAS_NOISE': EqualTo(field='WEIGHT_NOISE'),
        'TAUS_NOISE': EqualTo(field='WEIGHT_NOISE'),
        "DUPLICATE_W_HH": [True],
        "DUPLICATE_INPUT_LAYERS": EqualTo('DUPLICATE_W_HH'),  # EqualTo(field='DUPLICATE_W_HH'),
        "DUPLICATE_W_FF_IN": [False],  # EqualTo(field='DUPLICATE_W_HH'),
        "DUPLICATE_FC": [False],
        "DUPLICATE_TAUS": [True],
        # "DUPLICATE_TAUS": [True, False], # Setting these to same as DUPLICATE_W_HH for now
        # Agent
        "MAX_DEPTH": [80],
        "INPUT_SIZE": [1],
        "NET_SIZE": [20, 40, 60, 80],
        "NUM_CLASSES": [2],
        "BIAS": [True],
        "NUM_READOUT_HEADS_PER_MOD": [1],
        "TRAIN_TAU": [False],
        "TASK": ['dms'],
    },

    'io-scramble-N30-debugged': {
        "HYPERNET_GENERALIZATION_EXPERIMENT": [True],
        "CHECKPOINT_N": [30],
        "SLURM_DIR": ['trained_models/SLURM_ARRAY_JOB_ID=1493070_Apr-28-2025-00_16_03'],
        "SUBDIR_ID": [86, 44, 30, 18, 17],
        "REPLICA_ID": list(range(0, 10)),
        "INITIALIZE_WITH_HNET": [True], # this is for initialization up to starting position BEFORE generalization training starts.
        "CURRICULUM_INIT_WITH_HNET": [True], # this is for initialization of FF weights to newly graduated module upon curriculum advance DURING training
        "STARTING_N_BEFORE_LAST_MODULE": [28],
        # 0 to start from the last module trained, 1 for the second last etc.
        "SHIFT_TASK_BY": [0],
        "SCRAMBLE_IO": [True],

        # WARNING: THESE OVERLAP WITH REGULAR CONFIGS - WILL OVERWRITE THE SNAPSHOT's ORIGINAL CONFIGS.
        "NUM_EPOCHS": [600],  # How many epochs to run training for.
        "TRAINING_STEPS": [600],  # How many steps per epoch
        "TESTING_PERIOD": [20],  # in steps, NOT epochs
        "TEST_STEPS": [50],
        "GRADIENT_SAVE_INTERVAL": [600],

        # WARNING: Unless == 1.0, make sure corresponding SCHEDULE_* is also set to `True`.
        'GAMMA_INPUT_LAYERS': [1.0],  # GAMMA of 1 means no change in the parameter, 0 means freeze.
        'GAMMA_W_HH': [0.0],
        'GAMMA_W_FF_IN': [0.0],
        'GAMMA_FC': [1.0],
        'GAMMA_TAUS': [0.0],

        # todo: perhaps these SCHEDULE_ params are redundant to GAMMA_ params.
        "SCHEDULE_INPUT_LAYERS": [False],
        "SCHEDULE_W_HH": [True],
        "SCHEDULE_W_FF_IN": [True],  # EqualTo(field='SCHEDULE_W_HH'),  # [True, False],
        "SCHEDULE_FC": [False],
        "SCHEDULE_TAUS": [False],

        "DUPLICATE_W_HH": [True],
        "DUPLICATE_INPUT_LAYERS": [False],  # EqualTo(field='DUPLICATE_W_HH'),
        "DUPLICATE_W_FF_IN": [False],  # EqualTo(field='DUPLICATE_W_HH'),
        "DUPLICATE_FC": [False],
        "DUPLICATE_TAUS": [True],
        },

    'generalization': {
        "GENERALIZATION_EXPERIMENT": [True],
        "DEVICE": ["cpu"],
        "CHECKPOINT_PATH":  ["10_grow_parity__10", "14_grow_parity__14", "18_grow_parity__18", "2_grow_parity__2", "6_grow_parity__6" ], # M=15, from 7722971
                            # ["2_grow_parity__0", "34_grow_parity__11", "66_grow_parity__22"],  # module size 15
                            # ["1_grow_parity__0","33_grow_parity__11","65_grow_parity__21",],  # moduel size 10
                            # "3_grow_parity__1","35_grow_parity__11","67_grow_parity__22",  # path to the checkpoint to load
                            # "0_grow_parity__0","32_grow_parity__10","64_grow_parity__21"],  # path to the checkpoint to load
        "CHECKPOINT_N": [10],

        "STARTING_N_BEFORE_LAST_MODULE": [0],
        # 0 to start from the last module trained, 1 for the second last etc.
        "SHIFT_TASK_BY": [1, 2, 3, 4, 5, 6],
        "GENERALIZATION_FREEZE_BY_NO_GRAD": [True],
        "LEARNING_RATE_INPUT_LAYERS": [0],
        "LEARNING_RATE_W_HH": [0],
        "LEARNING_RATE_W_FF_IN": [0.2],
        "LEARNING_RATE_FC": [0.2],
        "LEARNING_RATE_TAUS": [0],
        # todo: only use these for backward compatibility, should retire GAMMA_{layer} from generalization configs.
        'GAMMA_INPUT_LAYERS': [1],
        'GAMMA_W_HH': [0],
        'GAMMA_W_FF_IN': [1],
        'GAMMA_FC': [1],
        'GAMMA_TAUS': [0],
        "GENERALIZATION_NUM_EPOCHS": [10],  # How many epochs to run training for.
        "GENERALIZATION_TRAINING_STEPS": [600],  # How many steps per epoch
        "TESTING_PERIOD": [200],  # in steps, NOT epochs
        "TEST_STEPS": [50],
    }
}


def parameter_grid_with_conditionals(param_dict):

    param_dict_no_cond = {k: v for k, v in param_dict.items() if isinstance(v, list)}
    combos = itertools.product(*param_dict_no_cond.values())
    df = pd.DataFrame(combos, columns=param_dict_no_cond.keys())

    param_dict_cond = {k: v for k, v in param_dict.items() if isinstance(v, EqualTo)}
    for k, v in param_dict_cond.items():
        df[k] = df[v.field]

    return df


def write_to_disk(ps, output_dir, file_name):
    fn = os.path.join(output_dir, file_name)

    with open(fn, 'w') as fp:
        for p in ps:
            p_str = ' '.join([args.format.format(name=k, value=v) for k, v in p.items()])
            if args.extra:
                p_str = args.extra + ' ' + p_str
            fp.write(p_str + '\n')

    print(f"{len(ps)} parameter combinations written to {os.path.abspath(fn)}")


def main(args, output_dir):
    group = args.group
    os.makedirs(output_dir, exist_ok=True)
    df = parameter_grid_with_conditionals(space[group])
    ps = df.to_dict(orient='records')
    file_name = f'{group}_sweep'
    write_to_disk(ps, output_dir, file_name)


if __name__ == '__main__':
    print("Project Root:", root_dir)
    parser = argparse.ArgumentParser(
        description='Generate a set of hyper parameters')
    parser.add_argument('--group', type=str,
                        help='choose among "test", "prod", "sac"', required=True)
    parser.add_argument('--format', type=str, default='--{name}={value}',
                        help='format for parameter arguments, default is '
                        '--{name}={value}')
    parser.add_argument('--extra', type=str, help='Extra arguments to add')

    args = parser.parse_args()
    params_dir = os.path.join(root_dir, 'training', 'param_files')
    print("File will be saved to:", params_dir)
    main(args, params_dir)