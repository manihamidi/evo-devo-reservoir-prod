import json
from datetime import datetime

import time
import os, sys
from pathlib import Path

import numpy as np
import torch

from torch.utils.tensorboard import SummaryWriter

from collections import defaultdict



def save_model(
        model,
        rnn_subdir,
        network_number,
        stage,
        init=False,
        affixes=None,
):

    """Save the RNNs for the given type and network_name.

    Saves into {base_path}/{curriculum_type}_{task}_network_{network_number}/rnn_N{N_min:d}_N{N_max:d}

    Args:
        model: torch RNN_Stack model
        rnn_subdir: the directory to save the model to.
        network_number: the number of the network
        stage: the stage of the curriculum, corresponding to the depth of the network.
        init: If True, saves with a different file name to show this is before training.
    """
    if affixes is None:
        affixes = []

    if init:
        rnn_name = f'rnn_{network_number:d}_' + '_'.join(affixes) + '_init'
    else:
        rnn_name = f'rnn_{network_number:d}_' + '_'.join(affixes) + f'_N{stage:d}'

    filename = os.path.join(
        rnn_subdir,
        rnn_name
    )
    torch.save({'state_dict': model.state_dict()}, filename)

    return filename


def save_configs(subdir, configs, file_name='configs.json'):
    """Saves the configurations used to a a json file in the rnn_subdir.

    """
    filename = os.path.join(subdir, file_name)
    with open(filename, 'w') as f:
        json.dump(configs, f, indent=4)


def generate_subdir(configs,
                    base_path, env_vars, affixes,
                    timestamp_subdir_fmt="%Y-%b-%d-%H_%M_%S"):
    """Creates a directory for saving results to.

    If the directory already exists, it will print a warning and may overwrite files.

    Parameters
    ----------
    timestamp_subdir_fmt: "%Y-%b-%d-%H_%M_%S" by default, can be None to omit in directory name.
    """
    curriculum_type = configs['CURRICULUM']
    task = configs['TASK']
    tau_affix = f"train_tau={configs['TRAIN_TAU']}" if not configs['TRAIN_TAU'] else ""
    params_id = str(env_vars['PARAMS_ID'])
    task_id = str(env_vars['SLURM_ARRAY_TASK_ID'])
    pieces = [params_id, curriculum_type, task, tau_affix, task_id, ] + affixes

    if timestamp_subdir_fmt:
        pieces.append(datetime.now().strftime(timestamp_subdir_fmt))

    dir_name = '_'.join(pieces)

    path = os.path.abspath(os.path.join(base_path, dir_name))
    if not os.path.exists(path):
        os.makedirs(path)
    else:
        print(f"Warning: {path} already exists. Files may be overwritten.")

    return path

def get_tqdm_output_file():
    """
    Returns a file-like object to be used with tqdm:
    - If running in an interactive terminal, returns sys.stderr
    - Otherwise, creates and returns a progress log file specific to the SLURM subprocess.
    """
    if sys.stderr.isatty():
        print("Using Interactive Terminal")
        return sys.stderr, None  # No file to close

    subproc_id = os.environ.get("SUBPROC_ID", "000")
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "local")
    param_id = os.environ.get("PARAM_ID", "0")
    logs_root = os.environ.get("LOGS_PATH", None)
    if logs_root is None:
        logs_root = os.path.abspath(".")
        print(f"WARNING: No LOGS_PATH in environ, using {logs_root} instead.")
    log_dir = os.path.join(logs_root, "logs")
    os.makedirs(log_dir, exist_ok=True)

    progress_path = os.path.join(
        log_dir, f"{param_id}_{job_id}_{task_id}.subproc_{int(subproc_id):03d}.tqdm.log"
    )
    print(f"log_dir: {log_dir}")
    print(f"Using tqdm file: {os.path.abspath(progress_path)}")
    f = open(progress_path, "w")
    return f, f  # tqdm output, and file to close


def accuracy_to_emoji(accuracy: float) -> str:
    """
    Returns an emoji string based on the accuracy percentage.
    Emoji is returned as a Unicode escape sequence.
    """
    acc = float(accuracy)
    if acc > 1:
        acc /= 100

    if acc < 0.7:
        return "\U0001F6AB"  #  🚫
    elif acc < 0.8:
        return "\U0001F534"  #  🔴 Red circle
    elif acc < 0.9:
        return "\U0001F340"  #  🍀
    elif acc < 0.98:
        return "\U0001F49A"  # 💚 Green heart
    else:
        return "\U00002705"  # ✅ Check mark


class TrainingLogger:
    def __init__(self, output_path, stats_file_name, network_number, configs, affixes):
        self.step_count = 0
        self.pass_history = []
        self.losses = []
        self.accuracies = []
        self.steps = []
        self.times = []
        self.epochs = []
        self.configs = configs
        self.start_time = time.time()
        self.network_number = network_number
        self.stats_file_name = stats_file_name
        self.output_path = self.set_path(output_path)
        self.affixes_global = affixes
        self.data = []
        self._pass_emoji = "\U00002705"
        self._fail_emoji = "\U0001F6AB"
        self.tb_writer = SummaryWriter(log_dir=self.output_path)
        self.tb_writer.add_hparams(configs, {'dummy_metric':0})
        # {'timestamp':datetime.now().strftime("%y%b%d-%H%M%S")})

    def set_path(self, output_path):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        return Path(output_path)

    def _if_time_to_log(self, step, epoch):
        if step == self.configs['TRAINING_STEPS'] - 1:
            return True
        else:
            return False

    def append_data(self, step, epoch, losses_step, accuracy, advanced):
        now = time.time() - self.start_time
        mean_loss = np.mean(losses_step)
        self.losses.append(mean_loss)
        self.accuracies.append(accuracy.tolist())
        self.times.append(now)
        self.epochs.append(epoch)
        self.steps.append(step)
        self.data.append({'step': step, 'epoch': epoch, 'time': now,
                          'loss': losses_step, 'accuracy': accuracy.tolist(),
                          'advanced': advanced})

    def log_loss(self, epoch, step, loss):
        global_step = epoch * self.configs['TRAINING_STEPS'] + step
        self.tb_writer.add_scalar(f'loss', loss, global_step)

    def log_progress(self, step, epoch, sched_opt, accuracy, Ns, advanced):
        # todo: pass the model, curriclum objects instead of each of their attributes separately.
        # time_to_log = self._if_time_to_log(step, epoch)
        # if time_to_log:
        self.print_to_stdout(step, epoch, sched_opt, accuracy, Ns, advanced)
        self.dump_stats(Ns)
        sys.stdout.flush()

    def print_to_stdout(self, step, epoch, sched_opt, accuracy, Ns, advanced):
        self.pass_history.append({'step': step, 'epoch': epoch,
                                  'accuracy': accuracy, 'Ns': Ns, 'advanced': advanced})
        # print("Size of modules trained:", NET_SIZE[0:MODEL.current_depth])
        print(f"Epoch [{epoch + 1}/{self.configs['NUM_EPOCHS']}], Step [{step + 1}/{self.configs['TRAINING_STEPS']}], "
              f"Loss: {self.losses[-1]:.4f}, Accuracy {accuracy.mean():.4f}%", flush=True)

        global_step = epoch * self.configs['TRAINING_STEPS'] + step
        lr = defaultdict(dict)
        for k, v in sched_opt.optimizers.items():
            d, l = k.split(':') if ':' in k else (0, 'hypernet')
            lr[d][l] = v.param_groups[0]['lr']

        print('({N}, accuracy):')
        for i in range(len(Ns)):
            lr_str = ', '.join([f'{k}: {v:.4f}' for k, v in lr[str(i)].items()])
            print(f'({Ns[i]}, {accuracy[i]:.3f}) -- ', lr_str)
            self.tb_writer.add_scalar(f'accuracy/Ns={Ns[i]}', accuracy[i], global_step)

        print(f"N={Ns[-1]} ", end=' ')
        for i in range(len(Ns)):
            emoji = accuracy_to_emoji(accuracy[i])
            print(f'{emoji}', end= ' ')

        print("|", end=' ')
        for i, d in enumerate(self.pass_history):
            if d['advanced']:
                print(self._pass_emoji, end=' ')
            else:
                print(self._fail_emoji, end=' ')
        if self.pass_history[-1]['advanced']:
            print("PASS!", flush=True)
        else:
            print("FAIL!", flush=True)

    def dump_stats(self, Ns):
        stats = {'loss': self.losses,
                 'accuracy': self.accuracies,
                 'time': self.times,
                 'epochs': self.epochs,
                 'max_N': Ns}
        file_path = Path(self.output_path, self.stats_file_name)
        np.save(file_path, stats)
        file_path = Path(self.output_path, self.stats_file_name.replace('stats', 'data'))
        np.save(file_path, self.data)

    def save_model(self, model, Ns, init):
        # curriculum stuff + save
        networks = ['network',  'hypernet']
        # global_step = epoch * self.configs['TRAINING_STEPS'] + step
        for n in networks:
            if hasattr(model, n):
                net = getattr(model, n)
                print(f'Saving model for N = {max(Ns)}:  {self.output_path}', flush=True)
                save_model(net, rnn_subdir=self.output_path,
                           network_number=self.network_number,
                           stage=Ns[-1], init=init, affixes=[n])

    def _time_to_save_grads(self, epoch, step):
        """Determines if it's time to save gradients based on the GRADIENT_SAVE_INTERVAL configuration."""
        save_interval = self.configs.get('GRADIENT_SAVE_INTERVAL', 300)
        return (step + 1) % save_interval == 0

    def save_grads(self, model, epoch, step):
        if not self._time_to_save_grads(epoch, step):
            return
        saved_params = []
        networks = ['network',  'hypernet']
        global_step = epoch * self.configs['TRAINING_STEPS'] + step
        for n in networks:
            if hasattr(model, n):
                net = getattr(model, n)
                for name, param in net.named_parameters():
                    if param.grad is not None:
                        try:
                            saved_params.append(name)
                            self.tb_writer.add_histogram(f'{n}/{name}/grad', param.grad, global_step)
                            self.tb_writer.add_scalar(f'{n}/{name}/grad_norm', param.grad.norm(), global_step)
                        except Exception as e:
                            print(f"Could not save gradients for: {name}, {e}")

        self.tb_writer.add_scalar("epoch", epoch, global_step)
        print(f"Saved {len(saved_params)} parameters' grads.")

    def print_configs(self):
        # Access the values of the arguments
        for k in ['CURRICULUM', 'NET_SIZE', 'TASK', 'SEED', 'DEVICE']:
            print(f"{k}: {self.configs[k]}")

        print("Duplicating: ", [k.replace('DUPLICATE_', '').lower()
                                for k, v in self.configs.items() if k.startswith('DUPLICATE_') and v is True])

        freeze_fire = "\U0001F9CA" if self.configs['FREEZE_BY_NO_GRAD'] else "\U0001F525"
        print("FREEZE_BY_NO_GRAD:", self.configs['FREEZE_BY_NO_GRAD'], freeze_fire)
        print("WARNING: Scheduling only applies to last module when FREEZE_BY_NO_GRAD=True. "
              "i.e. modules are effectively scheduled to ZERO learning rate upon graduation.") if self.configs[
              'FREEZE_BY_NO_GRAD'] else None
        gammas = [f'{k}={v}' for k, v in self.configs.items() if k.startswith('GAMMA_')]
        print("GAMMAS: ", gammas)
        print(f"Scheduling:", [k.replace('SCHEDULE_', '').lower()
                               for k, v in self.configs.items() if
                               k.startswith('SCHEDULE_') and v is True])