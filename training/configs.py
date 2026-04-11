import argparse


def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


run_defaults = {
    "HYPERNET_EXPERIMENT": (False, str2bool),
    "N_MAX": (0, int),  # added to configs
    "IDX_EMBEDDING_DIM": (0, int),  # added to configs
    "CONTEXT_EMBEDDING_DIM": (0, int),  # added to configs
    "HYPER_DEPTH": (0, int),  # added to configs
    "HYPER_HIDDEN_DIM": (32, int),
    "HYPER_BATCH_NORM": (False, str2bool),
    "HYPER_USE_FOURIER": (True, str2bool),
    "HYPER_FOURIER_DIM": (20, int),
    "HYPER_FOURIER_SCALE": (1.0, float),
    "HYPER_FF_NOISE": (0.0, float),    # noise that hypernet adds to each `{depth}:w_ff_in` that it generates.
    "CURRICULUM_INIT_WITH_HNET": (False, str2bool),  # this is for initialization of FF weights to newly graduated module upon curriculum advance
    "OPTIM_KIND": ('adamw', str),  # 'adam', 'adamw', 'sgd'
    "WEIGHT_DECAY": (0.001, float),  # only valid for Adam optimizer, sets L2 norm.
    "GENERALIZATION_EXPERIMENT": (False, str2bool),
    "HYPERNET_GENERALIZATION_EXPERIMENT": (False, str2bool),
    # Training
    "SEED": (1100, int),
    "NUM_EPOCHS": (200, int),
    "BATCH_SIZE": (256, int),
    "TRAINING_STEPS": (600, int),
    "REPLICAS": (1, int),
    "TEST_STEPS": (50, int),
    "DEVICE": ('cpu', str),
    "CURRICULUM": ('grow', str),
    "W_FF_NOISE": (0.0, float),  # this is the epsilon parameter that acts like  HYPER_FF_NOISE in non-hypernet settings, when the `NoisyLinear` module is used for `w_ff_in`
    # Optimizer & Scheduling
    "LEARNING_RATE": (0.001, float),
    "MOMENTUM": (0.1, float),
    "FREEZING_STEPS": (1, int),  # how many scheduling steps are taken upon successful completion of curriculum step.
    # "GAMMA": (0.0, float),  # learning rate decay factor upon every scheduling step.
    "GAMMA_INPUT_LAYERS": (0.0, float),
    "GAMMA_W_HH": (0.0, float),
    "GAMMA_W_FF_IN": (1.0, float),
    "GAMMA_FC": (1.0, float),
    "GAMMA_TAUS": (1.0, float),
    "FREEZE_BY_NO_GRAD": (False, str2bool),   # if True, all SCHEDULE_ parameters are ignored and whole module freezes.
    "RESERVOIR_SCHEDULING": (True, str2bool),  # decides whether to schedule the next module too, or just the ones that graduated.
    "SCHEDULE_AT_INIT": (True, str2bool),  # should we step the scheduler before  training starts? Does it to max_depth with a single step.
    "SCHEDULE_INPUT_LAYERS": (True, str2bool),
    "SCHEDULE_W_HH": (True, str2bool),
    "SCHEDULE_W_FF_IN": (False, str2bool),
    "SCHEDULE_FC": (False, str2bool),
    "SCHEDULE_TAUS": (False, str2bool),
    # Duplication Scheme
    "WEIGHT_NOISE": (0.00, float),
    "BIAS_NOISE": (0.0, float),
    "TAUS_NOISE": (0.0, float),
    "DUPLICATE_INPUT_LAYERS": (False, str2bool),
    "DUPLICATE_W_HH": (False, str2bool),
    "DUPLICATE_W_FF_IN": (True, str2bool),
    "DUPLICATE_FC": (False, str2bool),
    "DUPLICATE_TAUS": (True, str2bool),
    # Agent
    "MAX_DEPTH": (65, int),
    "INPUT_SIZE": (1, int),   # learning rate for updates to p(a).
    "NET_SIZE": (20, float),
    "NUM_CLASSES": (2, int),
    "BIAS": (True, str2bool),
    "NUM_READOUT_HEADS_PER_MOD": (1, int),
    "TRAIN_TAU": (False, str2bool),
    # TASK
    "TASK": ('parity', str),
    "GRADIENT_SAVE_INTERVAL": (300, int),

}

generalization_defaults = {
    ### GENERALIZATION EXPERIMENTS: ###############
    "GENERALIZATION_EXPERIMENT": (False, str2bool),
    "CHECKPOINT_N": (5, int),
    "DEVICE": ('cpu', str),
    "CHECKPOINT_PATH": (
    r"trained_models/SLURM_ARRAY_JOB_ID=7756155_Mar-27-2024-21_43_33", str),  # path to the checkpoint to load
    "STARTING_N_BEFORE_LAST_MODULE": (0, int),  # 0 to start from the last module trained, 1 for the second last etc.
    "SHIFT_TASK_BY": (1, int),
    "GENERALIZATION_FREEZE_BY_NO_GRAD": (False, str2bool),
    "LEARNING_RATE_INPUT_LAYERS": (0.2, float),
    "LEARNING_RATE_W_HH": (0, float),
    "LEARNING_RATE_W_FF_IN": (0.2, float),
    "LEARNING_RATE_FC": (0.2, float),
    "LEARNING_RATE_TAUS": (0, float),
    # todo: only for forward compatibility, I need to remove these in future and just use LEARNING_RATE_{layer}

    "GAMMA_INPUT_LAYERS": (1.0, float),
    "GAMMA_W_HH": (1.0, float),
    "GAMMA_W_FF_IN": (1.0, float),
    "GAMMA_FC": (1.0, float),
    "GAMMA_TAUS": (1.0, float),

    "SCHEDULE_INPUT_LAYERS": (True, str2bool),
    "SCHEDULE_W_HH": (True, str2bool),
    "SCHEDULE_W_FF_IN": (True, str2bool),
    "SCHEDULE_FC": (True, str2bool),
    "SCHEDULE_TAUS": (True, str2bool),

    # "FREEZE_INPUT_LAYERS": (False, float),  # todo: to replace layer-specific lr's; currently not implemented for use
    # "FREEZE_W_HH": (False, str2bool),
    # "FREEZE_W_FF_IN": (False, str2bool),
    # "FREEZE_FC": (False, str2bool),
    # "FREEZE_TAUS": (False, str2bool),
    "GENERALIZATION_NUM_EPOCHS": (20, int),  # How many epochs to run training for.
    "GENERALIZATION_TRAINING_STEPS": (600, int),  # How many steps per epoch
    "TESTING_PERIOD": (200, int),  # in steps, NOT epochs
    "TEST_STEPS": (50, int),
    "USE_VECTORIZED": (False, str2bool),
    }

hypernet_generalization_defaults = {
    "HYPERNET_GENERALIZATION_EXPERIMENT": (False, str2bool),
    "CHECKPOINT_N": (2, int),
    "SLURM_DIR": ("trained_models/SLURM_ARRAY_JOB_ID=1490882_Apr-27-2025-03_02_36", str),
    "SUBDIR_ID": (83, int),
    "REPLICA_ID": (0, int),
    "INITIALIZE_WITH_HNET": (False, str2bool),  # this is for initialization up to starting position BEFORE generalization training starts.
    "CURRICULUM_INIT_WITH_HNET": (False, str2bool),  # this is for initialization of FF weights to newly graduated module upon curriculum advance
    "STARTING_N_BEFORE_LAST_MODULE": (0, int),  # 0 to start from the last module trained, 1 for the second last etc.
    "SHIFT_TASK_BY": (0, int),
    "SCRAMBLE_IO": (False, str2bool),

    # WARNING: THESE OVERLAP WITH REGULAR CONFIGS - WILL OVERWRITE THE SNAPSHOT's ORIGINAL CONFIGS.
    "NUM_EPOCHS": (20, int),  # How many epochs to run training for.
    "TRAINING_STEPS": (600, int),  # How many steps per epoch
    "TESTING_PERIOD": (20, int),  # in steps, NOT epochs
    "TEST_STEPS": (50, int),
    "GRADIENT_SAVE_INTERVAL": (700, int),

    "GAMMA_INPUT_LAYERS": (1.0, float),
    "GAMMA_W_HH": (0.0, float),
    "GAMMA_W_FF_IN": (1.0, float),
    "GAMMA_FC": (1.0, float),
    "GAMMA_TAUS": (1.0, float),

    "SCHEDULE_INPUT_LAYERS": (True, str2bool),
    "SCHEDULE_W_HH": (True, str2bool),
    "SCHEDULE_W_FF_IN": (True, str2bool),
    "SCHEDULE_FC": (True, str2bool),
    "SCHEDULE_TAUS": (True, str2bool),

    "DUPLICATE_INPUT_LAYERS": (False, str2bool),
    "DUPLICATE_W_HH": (True, str2bool),
    "DUPLICATE_W_FF_IN": (False, str2bool),  # False for randomized init
    "DUPLICATE_FC": (False, str2bool),
    "DUPLICATE_TAUS": (True, str2bool),
    "USE_VECTORIZED": (False, str2bool),
    "DEVICE": ('cpu', str),
}

perturbation_defaults = {

    "SLURM_DIR": ("trained_models/SLURM_ARRAY_JOB_ID=1493070_Apr-28-2025-00_16_03", str),
    "SUBDIR_ID": (86, int),
    "CHECKPOINT_N": (50, int),

    "TARGET_LAYERS": ("w_ff_in", str),

    # how many replicas of the same configs to do back to back
    "SERIAL_REPLICAS": (1, int),
    "PARALLEL_REPLICA_ID": (0, int),

    "EPS_START": (-1.5, float),  # this is log scale so 10^-1 = 0.1
    "EPS_END": (0, float),       # this is log scale so 10^0.3 ≈2
    "EPS_N": (4, int),       # how many points to fill in logspace
}