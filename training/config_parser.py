import argparse


def _over_write_defaults(args, hyperparameter_defaults):
    user_input = vars(args)
    user_input = {k: v for k, v in user_input.items() if v is not None}
    config = {k: v[0] for k, v in hyperparameter_defaults.items()}
    for k, v in user_input.items():
        if k in config.keys():
            config[k] = v
        else:
            raise Exception(f"parameter {k} is not valid, see config_default.hyperparameter_defaults")
    return config


def parse_args(hyperparameter_defaults):
    parser = argparse.ArgumentParser(description='Set hyperparameters for RL env and agent.')
    for k, v in hyperparameter_defaults.items():
        parser.add_argument('--' + k, type=v[1], required=False)

    args = parser.parse_args()
    config = _over_write_defaults(args, hyperparameter_defaults)
    return config
