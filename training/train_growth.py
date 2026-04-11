import os
import sys
import time
import warnings
from copy import copy
from datetime import datetime
from pathlib import Path

# Get the absolute path of the parent directory of 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Add both the parent directory and the 'src' directory to the module search path
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src'))

from src.models.RNN_hyper import FeedForwardHyperNetwork

from src.utils.git_logger import report_git_status

import torch
import torch.nn as nn

import numpy as np
from tqdm import tqdm

from src.models.RNN_hier import RNN_Hierarchical
import src.tasks as tasks
from src.utils import generate_subdir, save_configs, TrainingLogger
from src.utils import get_tqdm_output_file
from src.utils import slurm
from src.utils import load_and_hydrate_hypernet, load_and_hydrate_hierarchical_model
from training import config_parser


class Model:
    def __init__(self, network, criterion, use_vectorized=False):
        self.network = network
        self.criterion = criterion
        self.use_vectorized = use_vectorized

    def _forward(self, sequences, w_ff_injection=None):
        """Call either vectorized or original forward pass based on config."""
        # Use module_dict weight device (more reliable than next(parameters()) which may return current_depth)
        device = self.network.module_dict['0:input_layers'].weight.device
        sequences = sequences.to(device)
        if self.use_vectorized:
            return self.network.forward_vectorized(sequences, w_ff_injection=w_ff_injection)
        else:
            return self.network(sequences, w_ff_injection=w_ff_injection)

    def calculate_loss(self, Ns, out_class, labels):
        # Backward and optimize
        device = self.network.module_dict['0:input_layers'].weight.device
        loss = 0.
        for N_i in range(len(Ns)):
            label = labels[N_i].to(device) if labels[N_i].device != device else labels[N_i]
            loss += self.criterion(out_class[N_i], label)

        return loss

    def step(self, Ns, sequences, labels):
        # Forward pass
        out, out_class = self._forward(sequences)
        loss = self.calculate_loss(Ns, out_class, labels)
        loss.backward()
        # gradient clipping
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=2.0, norm_type=2)
        return loss

class ModelWithHyperNet(Model):
    def __init__(self, network, hypernet: FeedForwardHyperNetwork, criterion, use_vectorized=False):
        super().__init__(network, criterion, use_vectorized=use_vectorized)
        self.hypernet = hypernet
        self.latest_w_ff = {}

    def step(self, Ns, sequences, labels):
        # Forward pass
        weight_matrices = None
        if self.network.current_depth.item() > 1:
            weight_matrices = self._get_ff_weights(contexts=None)  # todo: might want to pass W_HH or some embedding of activations, E(a_h),  as context inthe future.
            self.latest_w_ff = weight_matrices  # store this for test time
        out, out_class = self._forward(sequences, w_ff_injection=weight_matrices)
        loss = self.calculate_loss(Ns, out_class, labels)
        loss.backward()
        # gradient clipping
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=2.0, norm_type=2)  # todo: should we also clip hypernet params?
        return loss

    def _get_ff_weights(self, contexts):
        weight_matrices = {}
        for d in range(1, self.network.current_depth.item()):
            # # Determine expected dimensions.
            # n_target = self.network.net_size[d][0]  # number of neurons in module d
            # n_source = self.network.net_size[d - 1][-1]  # number of neurons in module d-1

            # Compute the weight matrix using the hypernetwork.
            # (The hypernetwork is assumed to output a matrix of shape (n_source, n_target).)
            weight_matrix = self.hypernet.forward_all(context=d)  # shape: (n_source, n_target)
            weight_matrix = weight_matrix.t()  # Transpose to shape (n_target, n_source) to match nn.Linear

            # Replace the feedforward weight parameter in a differentiable manner.
            # (This replacement ensures the forward pass uses the hypernetwork output,
            #  so that gradients flow back into hypernet.)
            # self.network.module_dict[f'{d}:w_ff_in'].weight = weight_matrix.t() # nn.Parameter(weight_matrix, requires_grad=True)
            # (If you also want to update biases from hypernet, you would do something similar.)
            weight_matrices[d] = weight_matrix
        return weight_matrices

class Task:
    def __init__(self, task_function, configs):
        self.task_function = task_function
        self.configs = configs

    def step(self, Ns):
        sequences, labels = self.task_function(Ns, self.configs['BATCH_SIZE'])
        sequences = sequences.permute(1, 0, 2).to(self.configs['DEVICE'])
        labels = [l.to(self.configs['DEVICE']) for l in labels]
        return sequences, labels


class Curriculum:
    def __init__(self, configs, init_Ns, advance_by, initialize_with_hypernet):
        self.configs = configs
        self.initialize_with_hypernet = initialize_with_hypernet
        self.Ns = init_Ns
        self.advance_by = advance_by
        self.pass_count = 0
        self.fail_count = 0
        self.tasks_solved = []
        self.duplication_layers = self._resolve_duplicated_layers()

        print(f"Layers Duplicated Upon Curriculum Advance: {self.duplication_layers}")

    @property
    def max_solved(self):
        if self.tasks_solved:
            return max(self.tasks_solved)
        else:
            return 0

    @staticmethod
    def _passes_advance_criteria(accuracy):
        if accuracy.mean() > 98. and accuracy[-1] > 98.:
            return True
        else:
            return False

    def _resolve_duplicated_layers(self):
        duplication_layers = [k.replace('DUPLICATE_', '').lower()
                              for k, v in self.configs.items() if k.startswith('DUPLICATE_') and v is True]

        return duplication_layers

    def advance_curriculum(self, model: Model | ModelWithHyperNet, accuracy):
        if not self._passes_advance_criteria(accuracy):
            self.fail_count += 1
            return False  # indicating that curriculum did pass criteria to advance

        self.tasks_solved.append(self.Ns[-1])
        next_task = self.Ns[-1] + self.advance_by
        self.Ns = self.Ns + [next_task]  # normally grow by 1 module/head each time
        model.network.current_depth.data += 1  # Registered as parameter so torch includes it in snapshot.

        if self.duplication_layers:   # if the list is not empty it means the configuration calls for the duplication of some layers upon advance()
            self._initialize_by_duplication(model)

        # NOTE: this is an IF rather than an ELIF because hypernet initialization of FF weights can be done in addition to duplication of other weights.
        if self.initialize_with_hypernet:
            if "w_ff_in" in self.duplication_layers:
                print("WARNING: Curriculum.advance_curriculum() is "
                              "using hypernet to initialize `w_ff_in`, but"
                              " `DUPLICATE_W_FF_IN` is also True."
                              " Duplicated values will be overwritten by hypernet.")
            depth = model.network.current_depth.item()  # ALREADY INCREMENTED
            self._initialize_by_hypernet(model, d_start=depth - 1, d_end=depth)

        # todo: confirm that default is random
        self.pass_count += 1
        return True  # indicating that curriculum did advance

    def _initialize_by_duplication(self, model):
        duplication_layers = self.duplication_layers
        d_int = model.network.current_depth.item() - 1

        for layer_name in duplication_layers:
            if model.network.taus[f'{d_int}'].data.shape != model.network.taus[f'{d_int - 1}'].data.shape:
                # All DUPLICATION_ configs have to be False when a module size scheduling is taking place.
                raise Exception(f'Error: Modules {d_int} and {d_int - 1} have different shapes.'
                                f'Either turn of size scheduling, or disable all duplications.')

            if layer_name == 'taus':  # todo: this is ugly, but I couldn't find a way to register taus under model.network.modules
                model.network.taus[f'{d_int}'].data = model.network.taus[f'{d_int - 1}'].data * (
                        1 + self.configs['TAUS_NOISE'] * torch.randn_like(model.network.taus[f'{d_int - 1}'].data))
            else:
                # todo: this check is serving two purposes: 1) to accommodate hyper_w_ff that lack this weight tensor,
                #  and 2) for the edge case where d_int = 1 and layer_name='w_ff_in' since w_ff_in start at depth index of 1 instead of 0.
                module_obj = model.network.modules.get(f'{d_int - 1}:{layer_name}', None)
                weight = getattr(module_obj, 'weight', None)
                if weight is not None: # todo: short-term hack to allow for hyper_w_ff CustomLinear
                    # todo: gpt discourages assigning to .weight.data and recommends using weight.copy_() method.
                    model.network.modules[f'{d_int}:{layer_name}'].weight.data = model.network.modules[
                                                                             f'{d_int - 1}:{layer_name}'].weight.data * (
                                                                                 1 + self.configs[
                                                                             'WEIGHT_NOISE'] * torch.randn_like(
                                                                             model.network.modules[
                                                                                 f'{d_int - 1}:{layer_name}'].weight.data))
                bias = getattr(module_obj, 'bias', None)
                if bias is not None:   # todo: short-term hack to allow for bias-free layers
                    model.network.modules[f'{d_int}:{layer_name}'].bias.data = model.network.modules[
                                                                               f'{d_int - 1}:{layer_name}'].bias.data * (
                                                                                   1 + self.configs[
                                                                               'BIAS_NOISE'] * torch.randn_like(
                                                                               model.network.modules[
                                                                                   f'{d_int - 1}:{layer_name}'].bias.data))

    @staticmethod
    def _initialize_by_hypernet(model: ModelWithHyperNet, d_start, d_end):
        # NOTE: it is assumed that this method is  run AFTER incrementing current_depth todo: is there a way to ensure this?
        assert hasattr(model, 'hypernet')
        # current_depth starts at 1, so when the curriculum advances N = 2, the current_depth → 2.
        # But this is when we need to generate the first W_FF from N = 2 → N = 3, therefore we must subtract 1.
        for next_d in range(d_start, d_end):
            with torch.no_grad():  # todo: ideally this would be an option, so it could be used for hypernet initialization *with* gradients during a normal (non-generalization) run.
                weight_matrix = model.hypernet.forward_all(context=next_d)  # shape: (n_source, n_target)
                weight_matrix = weight_matrix.t()  # Transpose to shape (n_target, n_source) to match nn.Linear
                model.network.modules[f'{next_d}:w_ff_in'].weight.copy_(weight_matrix)


class Tester:
    def __init__(self, task: Task, test_steps, testing_period):
        self.task = task  # todo: it's weird that we pass tasks but not model. This should be refactored.
        self.test_steps = test_steps
        self.testing_period = testing_period

    def if_time_to_test(self, step, epoch):
        if ((step + 1) % self.testing_period) == 0:
            # i.e. test at the end of every epoch after the last training step.
            #  + 1 is because step is 0-indexed, and we check right after last backprop before step has incremented.
            return True
        else:
            return False

    def test(self, model: Model, Ns):  # todo: this is all redundant to the trainer function and should be refactored.
        device = model.network.module_dict['0:input_layers'].weight.device
        correct_N = torch.zeros(len(Ns), device=device)
        total = 0
        for j in range(self.test_steps):
            with torch.no_grad():
                sequences, labels = self.task.step(Ns)
                sequences = sequences.to(device)
                labels = [l.to(device) for l in labels]
                w_ff_inject = getattr(model, 'latest_w_ff', None)
                # Generate w_ff from hypernet if not yet populated
                if hasattr(model, 'hypernet') and (w_ff_inject is None or not w_ff_inject):
                    if model.network.current_depth.item() > 1:
                        w_ff_inject = model._get_ff_weights(contexts=None)
                out, out_class = model._forward(sequences, w_ff_injection=w_ff_inject)

                for N_i in range(len(Ns)):
                    predicted = torch.max(out_class[N_i], 1)[1]
                    correct_N[N_i] += (predicted == labels[N_i]).sum()
                    total += labels[N_i].size(0)

        accuracy = 100 * correct_N / float(total) * len(Ns)
        return accuracy


class ScheduledOptimizer:
    def __init__(self, model: Model, configs):
        """
        Initializes the ScheduledOptimizer with the given model and configuration.

        Parameters:
            model: An instance of your model (e.g., ModelWithHyperNet). It should have attributes
                   such as `modules`, `taus`, and optionally `hypernetwork`.
            configs (dict): Configuration dictionary containing keys like 'MAX_DEPTH', 'LEARNING_RATE',
                            'MOMENTUM', scheduled layer flags (e.g., 'SCHEDULE_FC'), and gamma values
                            (e.g., 'GAMMA_FC').
        """
        self._model = model  # model is NOT used outside of the constructor
        self.configs = configs
        self.layers = ['input_layers', 'w_hh', 'w_ff_in', 'fc', 'taus']
        self.optimizers = {}
        self.schedulers = {}
        self._create_optimizers()

        # if RESERVOIR_SCHEDULING is False, then we only schedule up to and including the last module,
        # if it's True, we schedule all modules up to the current (incremented) depth, which includes the new module,
        # meaning that EVEN the new module's learning rate will be reduced by whatever factor the 'GAMMA_{layer}' is
        # set to. If these 'GAMMA_{layer}' are set to 0, then they will be frozen, making them a true reservoir.
        self._reservoir_offset = 0 if self.configs['RESERVOIR_SCHEDULING'] else 1

    def _create_optimizers(self):
        """
        Creates optimizer and scheduler objects for each layer and depth.
        """
        # Determine which layers should have schedulers based on CONFIGS flags.
        scheduled_layers = [k.replace('SCHEDULE_', '').lower()
                            for k, v in self.configs.items() if k.startswith('SCHEDULE_') and v is True]

        for d in range(self.configs['MAX_DEPTH']):
            for m in self.layers:
                key = f'{d}:{m}'
                # For 'taus', create an optimizer for its corresponding parameter.
                if m == 'taus':
                    params = [self._model.network.taus[f'{d}']]
                    self.optimizers[key] = self._get_optimizer(kind=self.configs['OPTIM_KIND'],
                                                               params=params)

                # Skip 'w_ff_in' layer altogether, if hypernetwork is generating them.
                # the last condition is for compatibility with generalization experiments where the attribute is there but w_ff_in are trained.
                elif m == 'w_ff_in' and hasattr(self._model, 'hypernet') and self._model.network.hyper_w_ff:
                    continue

                # the last condition is for compatibility with generalization experiments where the attribute is there but w_ff_in are trained.
                # elif m == 'w_ff_in' and not hasattr(self._model, 'hypernet') and not self._model.network.hyper_w_ff:
                elif m == 'w_ff_in' and not self._model.network.hyper_w_ff:
                    params = []
                    if key in self._model.network.modules.keys():
                        params += list(self._model.network.modules[key].parameters())
                    if params:
                        self.optimizers[key] = self._get_optimizer(kind=self.configs['OPTIM_KIND'],
                                                                                         params=params)

                # For all other layers, use parameters from the model's modules.
                elif m == 'w_hh' or m == 'input_layers' or m == 'fc':
                    if key in self._model.network.modules.keys():
                        params = self._model.network.modules[key].parameters()
                        self.optimizers[key] = self._get_optimizer(kind=self.configs['OPTIM_KIND'],
                                                                                        params=params)

                else:
                    raise ValueError(f'Unknown layer {m}: '
                                     f'must be one of {self.layers}')

                # Set up schedulers for scheduled layers (or for 'taus').
                if m in scheduled_layers and (key in self._model.network.modules.keys() or m == 'taus'):
                    self.schedulers[key] = torch.optim.lr_scheduler.ExponentialLR(
                        self.optimizers[key],
                        gamma=self.configs[f'GAMMA_{m.upper()}']
                    )

        # Add hypernetwork parameters to optimizer, if it exists.
        # the last condition is for compatibility with generalization experiments where the attribute is there but w_ff_in are trained.
        #       NOTE: the last condition is not strictly necessary here since the generalization trainer calls the hypernet under torch.no_grad()
        if hasattr(self._model, 'hypernet') and self._model.network.hyper_w_ff:
            hypernet_params = list(self._model.hypernet.parameters())
            self.optimizers['hypernet'] = self._get_optimizer(kind=self.configs['OPTIM_KIND'],
                                                       params=hypernet_params)


    def _step_all(self, target, max_depth, num_steps):
        """
        Internal helper method to step through either optimizers or schedulers.

        Parameters:
            target (str): 'optimizers' or 'schedulers'.
            max_depth (int): Maximum depth (as an integer) to iterate through.
            num_steps (int): Number of times to apply .step() for each object.
        """
        update_dict = self.optimizers if target == 'optimizers' else self.schedulers
        for d in range(max_depth):
            for m in self.layers:
                key = f'{d}:{m}'
                if key in update_dict:
                    for _ in range(num_steps):
                        update_dict[key].step()

        # the last condition is for compatibility with generalization experiments where the attribute is there but w_ff_in are trained.
        if (target == 'optimizers' and hasattr(self._model, 'hypernet') and
                self._model.network.current_depth.item() > 1 and
                self._model.network.hyper_w_ff):
            self.optimizers['hypernet'].step()


    def _get_optimizer(self, kind, params, **kwargs):
        if kind.lower() == 'adamw':
            return torch.optim.AdamW(
                        params,
                        lr=self.configs['LEARNING_RATE'],
                        weight_decay=self.configs['WEIGHT_DECAY'],)
                        # betas=(0.9, 0.999))  # todo: add to configs
        if kind.lower() == 'adam':
            return torch.optim.Adam(
                        params,
                        lr=self.configs['LEARNING_RATE'],)
                        # betas=(0.9, 0.999))  # todo: add to configs
        if kind.lower() == 'sgd':
            return torch.optim.SGD(
                        params,
                        lr=self.configs['LEARNING_RATE'],
                        momentum=self.configs['MOMENTUM'],
                        nesterov=True)



    def step(self, target, max_depth, num_steps):
        """
        Steps through all optimizers or schedulers, depending on the target.

        if target in ['schedulers', 'optimizers']: expects kwargs.keys = [max_depth, num_steps]

        Parameters:
            target (str): Either 'optimizers', 'schedulers' or 'model'.
            max_depth (int): Maximum depth to iterate through. This can be adjusted depending on training phase.
            num_steps (int): How many times to apply the .step() method for each object.
        """
        if target not in ['optimizers', 'schedulers']:
            raise ValueError("target must be either 'optimizers' or 'schedulers'")

        if target == 'optimizers':
            self._step_all(target, max_depth=max_depth, num_steps=num_steps)
        elif target == 'schedulers':
            # todo: should _reservoir_offset only be applied for w_hh?
            self._step_all(target, max_depth=max_depth - self._reservoir_offset,
                           num_steps=self.configs['FREEZING_STEPS'])
            # print(f'N = {self.Ns[0]}, {self.Ns[-1]}', flush=True)


    def zero_grad_all(self):
        """
        Zeros the gradients for all optimizers.
        """
        for opt in self.optimizers.values():
            opt.zero_grad()


def get_bar(max_val, desc, position, file):
    return tqdm(
        range(max_val),
        desc=desc,
        position=position,
        file=file,
        ascii=True,
        ncols=100,
        dynamic_ncols=False,
        mininterval=1,
        leave=False
    )

def train(model: Model | ModelWithHyperNet, task: Task, curriculum: Curriculum,
          sched_opt: ScheduledOptimizer,
          logger: TrainingLogger, tester: Tester,
          max_training_steps, max_epochs,
          return_condition_callback=None):

    tqdm_file, cleanup_file = get_tqdm_output_file()
    epochs =  get_bar(max_epochs, file=tqdm_file, desc='Epochs', position=0)
    # Train the model
    for epoch in epochs:
        t_start = time.time()
        losses_step = []
        print(f"Training on Curriculum: {curriculum.Ns}")
        steps = get_bar(max_training_steps, file=tqdm_file, desc='Steps', position=1)
        for i in steps:
            sched_opt.zero_grad_all()

            sequences, labels = task.step(curriculum.Ns)
            # forward pass, loss calculation, backward pass, clip
            loss = model.step(curriculum.Ns, sequences, labels)

            # logger.save_grads(model, epoch, step=i)

            losses_step.append(loss.item())  # todo: use logger track these too.

            # Step the optimizers in every training step:
            sched_opt.step(target='optimizers', max_depth=model.network.current_depth.item(), num_steps=1)

            # Step the schedulers in every epoch:
            # stepper(stepper_object=SCHEDULERS, max_depth=model.current_depth.item(), num_steps=1)

            logger.log_loss(epoch, i, loss.item())
            # steps.set_description(f"Epochs; Loss: {loss.item():.3f}")
            if tester.if_time_to_test(i, epoch):  # None when it's not time to test yet.
                accuracy = tester.test(model, curriculum.Ns)
                advanced = curriculum._passes_advance_criteria(accuracy=accuracy)
                logger.append_data(i, epoch, losses_step, accuracy, advanced)
                logger.log_progress(i, epoch, sched_opt, accuracy, curriculum.Ns, advanced)

                if advanced:  # todo: I do this for now so i save before advancing as before.
                    logger.save_model(model, curriculum.Ns, init=False)
                    curriculum.advance_curriculum(model, accuracy)
                    sched_opt.step(target='schedulers', max_depth=model.network.current_depth.item(), num_steps=1)
                    if return_condition_callback(curriculum):
                        return logger
        epochs.set_description(f"Max N: {curriculum.max_solved}")
        print(f"Epoch Time: {time.time() - t_start}")
        if cleanup_file:
            cleanup_file.close()

    return logger



def grow_from_scratch(configs):
    # Create an ArgumentParser object
    CONFIGS = configs

    # Set the seed
    print(f"Seed: {CONFIGS['SEED']}")
    torch.manual_seed(CONFIGS["SEED"])
    torch.cuda.manual_seed(CONFIGS["SEED"])
    np.random.seed(CONFIGS["SEED"])

    ########################--SET TASK--#######################################
    TASK_FUNCTION = pick_task_func(CONFIGS)

    if CONFIGS['CURRICULUM'] != 'grow':
        raise Exception(f"Unrecognized curriculum type: {CONFIGS['CURRICULUM']}")

    task = Task(task_function=TASK_FUNCTION, configs=CONFIGS)

    ###########################--READ ENVIRONMENT VARIABLES--####################################

    env_vars = slurm.get_env_vars()
    CONFIGS.update(env_vars)
    # todo: must be replaced with a path provided via an environment variable.
    BASE_PATH = slurm.get_log_dir(results_dir=os.path.join(project_root, 'trained_models'))
    subdir = generate_subdir(configs=CONFIGS, base_path=BASE_PATH, env_vars=env_vars, affixes=[],
                             timestamp_subdir_fmt='')
    print(f"Saving results to: {subdir}", flush=True)

    ##########################--LOG GIT STATUS--#####################################

    commit_hash, files_modified = report_git_status(os.path.join(subdir, "git_report_log.txt"))
    CONFIGS['COMMIT_HASH'] = commit_hash
    CONFIGS['FILES_MODIFIED'] = files_modified

    #########################--BUILD NETWORK & MODEL--######################################

    # NET_SIZE = list(map(int, [CONFIGS['NET_SIZE']]))  # todo: fix
    NET_SIZE = [[int(CONFIGS['NET_SIZE'])]] * CONFIGS['MAX_DEPTH']
    # CONFIGS['NET_SIZE'] = NET_SIZE  # todo: fix

    save_configs(subdir, CONFIGS)

    for network_number in range(CONFIGS['REPLICAS']):
        print("Replica #", network_number + 1, flush=True)
        network = RNN_Hierarchical(max_depth=CONFIGS['MAX_DEPTH'],
                                 input_size=CONFIGS['INPUT_SIZE'],
                                 net_size=NET_SIZE,  # todo: fix
                                 device=CONFIGS['DEVICE'],
                                 num_classes=CONFIGS['NUM_CLASSES'],
                                 bias=CONFIGS['BIAS'],
                                 num_readout_heads_per_mod=CONFIGS['NUM_READOUT_HEADS_PER_MOD'],
                                 fixed_tau_val=1.,
                                 train_tau=CONFIGS['TRAIN_TAU'],
                                 freeze_by_no_grad=CONFIGS['FREEZE_BY_NO_GRAD'],
                                 w_ff_noise=CONFIGS['W_FF_NOISE'])

        network.to(CONFIGS['DEVICE'])

        CRITERION = nn.CrossEntropyLoss()
        curriculum = Curriculum(CONFIGS, init_Ns=[2], advance_by=1,
                                initialize_with_hypernet=False)

        model = Model(network=network, criterion=CRITERION,
                      use_vectorized=CONFIGS.get('USE_VECTORIZED', False))

        sched_opt = ScheduledOptimizer(model=model, configs=CONFIGS)

        if CONFIGS['SCHEDULE_AT_INIT']:
            sched_opt.step(target='schedulers', max_depth=CONFIGS['MAX_DEPTH'],  #
                           num_steps=1)

        # i.e. test at the end of every epoch after the last training step
        tester = Tester(task=task, test_steps=CONFIGS['TEST_STEPS'], testing_period=CONFIGS['TRAINING_STEPS'])
        stats_file_name = f'{network_number}_stats.npy'
        logger = TrainingLogger(output_path=subdir, stats_file_name=stats_file_name,
                                network_number=network_number,
                                configs=CONFIGS, affixes=[''])
        logger.save_model(model, Ns=[2], init=True)  # save model initialization
        logger.print_configs()

        def dummy(*args):
            return False

        train(model, task, curriculum, sched_opt, logger, tester,
              max_training_steps=CONFIGS['TRAINING_STEPS'],
              max_epochs=CONFIGS['NUM_EPOCHS'],
              return_condition_callback=dummy)

        print("Finished Generalization Experiment replica #", network_number, flush=True)
        print("Results saved in", subdir, flush=True)


def grow_from_old_checkpoint(configs):
    CONTINUE_CONFIGS = configs

    path_to_original_network_file = Path(project_root,
                                         r"trained_models/SLURM_ARRAY_JOB_ID=7722971_Mar-24-2024-20_16_13",
                                         CONTINUE_CONFIGS['CHECKPOINT_PATH'],
                                         f"rnn_1_N{CONTINUE_CONFIGS['CHECKPOINT_N']}")

    # subdirectories = [d for d in path_to_slurm_dir.glob('*/') if d.is_dir()]
    # print(subdirectories)
    # for param_subdir in subdirectories:
    #     print("Starting generalization experiments on: ", param_subdir, flush=True)
        # for starting_N in [5, 10, 20, 30]:
            # print(f"Starting generalization experiments on: {param_subdir} with starting N = {starting_N}", flush=True)
            # path_to_original_network_file = Path(path_to_slurm_dir, param_subdir, f'rnn_1_N{starting_N}')
    print(" ******   *****  *** STARTING GENERALIZATION EXPEIRMENTS ON: ", path_to_original_network_file, flush=True)
    subdir = path_to_original_network_file.parent
    file_name = path_to_original_network_file.name
    original_N = file_name.split('_')[-1]
    original_network_number = int(file_name.split('_')[-2])

    # timestamp = datetime.now().strftime("%d-%m-%Y-%H_%M_%S")

    env_vars = slurm.get_env_vars()
    output_dir = os.path.join(subdir, f'generalization_exp_{env_vars["SLURM_ARRAY_JOB_ID"]}')
    os.makedirs(output_dir, exist_ok=True)

    # for K in [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]:
    # for K in [-3, -2, -1, 1, 2, 3, 4, 5, 6]:

    # Load the model from the checkpoint
    network, ORIGINAL_CONFIGS = load_and_hydrate_hierarchical_model(full_path=path_to_original_network_file,
                                                                    device=CONTINUE_CONFIGS['DEVICE'])

    # Choose what task to train/test it on:
    TASK_FUNCTION = pick_task_func(ORIGINAL_CONFIGS)
    task = Task(task_function=TASK_FUNCTION, configs=ORIGINAL_CONFIGS)
    # todo: right now it uses GENERALIZATION configs for schedulers but for learning rates uses the default values in the regular section of the  generalization configuration that may have diverged from the original.
    CONTINUE_CONFIGS['MAX_DEPTH'] = ORIGINAL_CONFIGS['MAX_DEPTH']
    CONTINUE_CONFIGS['LEARNING_RATE'] = ORIGINAL_CONFIGS['LEARNING_RATE']
    CONTINUE_CONFIGS['MOMENTUM'] = ORIGINAL_CONFIGS['MOMENTUM']

    # CRITERION = nn.CrossEntropyLoss()
    # model = Model(network=network, criterion=CRITERION)
    # OPTIMIZERS, SCHEDULERS = create_optimizers(MODEL=network, CONFIGS=CONTINUE_CONFIGS)

    # todo: the reason for using CONTINUE_CONFIGS is backwards compatibility: I changed `create_optimizers()` to use 'GAMMA_{layer}'
    #  (instead of one 'GAMMA') which don't exist in the original configs. This should be fixed.  As long as
    #  GENERALIZATION_FREEZE_BY_NO_GRAD is used these values don't actually have any impact anyways.

    # todo: maybe run a test on the original model here before modifying it?

    # if rnn_0_N2 was loaded, it means there is one module, if rnn_0_N30 was loaded, it means there are 28 modules.
    # if rnn_0_N2 was loaded, current_depth was 1, if N2_N30 was loaded, this is 29 (model is saved before incrementing)
    checkpoint_depth = network.current_depth.item()

    # Choose what layer to start training at:
    #   - We can reduce model.current_depth by 1 to resume training of last module.
    starting_training_depth = checkpoint_depth - CONTINUE_CONFIGS['STARTING_N_BEFORE_LAST_MODULE']
    network.current_depth.data = torch.tensor([starting_training_depth])

    # Choose what N to train/test it on:
    #   - If we shift it by +/- K, we are essentially testing for specialization/generalization.
    K = CONTINUE_CONFIGS['SHIFT_TASK_BY']
    # i.e. if rnn_0_N4 was loaded, then current_depth was 3 and Ns was [2,3,4], want new Ns = [2, 3, 5] for K = 1
    LAST_N = checkpoint_depth + 1  # this is the last N that the loaded network was trained on.
    Ns = list(range(2, LAST_N)) + [LAST_N + K]  # i.e. [2, 3, 5] for K = 1 since range is last element exclusive.
    # todo: note that curriculum can advance within an epoch now and therefore duplication can kick in.
    #        should we redefine duplication configs and pass CONTINUING_CONFIGS?
    curriculum = Curriculum(ORIGINAL_CONFIGS, init_Ns=Ns, advance_by=1)

    # Only update scheduling of last module onward:
    # todo: replace old OPTIMIZERS with ScheduledOptimizer objects.
    # for d in range(starting_training_depth - 1, ORIGINAL_CONFIGS['MAX_DEPTH']):
    #     # Update scheduling of all layers of d >= checkpoint_depth
    #     for m in ['input_layers', 'w_hh', 'w_ff_in', 'fc', 'taus']:
    #         if m == 'taus':
    #             OPTIMIZERS[f'{d}:{m}'] = torch.optim.SGD([network.taus[f'{d}']],
    #                                                      lr=CONTINUE_CONFIGS[f'LEARNING_RATE_{m.upper()}'],
    #                                                      momentum=ORIGINAL_CONFIGS['MOMENTUM'], nesterov=True)
    #         # to control for the fact that w_ff_in only exists for d > 0
    #         elif m != 'taus' and f'{d}:{m}' in network.modules.keys():
    #             OPTIMIZERS[f'{d}:{m}'] = torch.optim.SGD(network.modules[f'{d}:{m}'].parameters(),
    #                                                      lr=CONTINUE_CONFIGS[f'LEARNING_RATE_{m.upper()}'],
    #                                                      momentum=ORIGINAL_CONFIGS['MOMENTUM'], nesterov=True)

    network.freeze_by_no_grad = CONTINUE_CONFIGS['GENERALIZATION_FREEZE_BY_NO_GRAD']
    freeze_fire = "\U0001F9CA" if network.freeze_by_no_grad else "\U0001F525"

    print(f"------ WARNING: FREEZING BY NO GRADIENTS DURING GENERALIZATION EXPERIMENT IS "
          f"{freeze_fire} {network.freeze_by_no_grad} {freeze_fire} ------")

    model = Model(network=network, criterion=nn.CrossEntropyLoss(),
                  optimizers=OPTIMIZERS, schedulers=SCHEDULERS)

    tester = Tester(task=task, test_steps=CONTINUE_CONFIGS['TEST_STEPS'],
                    testing_period=CONTINUE_CONFIGS['TESTING_PERIOD'])


    stats_file_name = f'{original_network_number}_{original_N}_gen_s{starting_training_depth}_K{K}_stats.npy'
    logger = TrainingLogger(output_path=output_dir, stats_file_name=stats_file_name, configs=ORIGINAL_CONFIGS,
                            network_number=original_network_number,
                            affixes=[original_N, 'gen',
                                     f's{starting_training_depth}', f'K{K}'])

    save_configs(output_dir, ORIGINAL_CONFIGS, file_name='original_configs.json')
    save_configs(output_dir, CONTINUE_CONFIGS, file_name='generalization_configs.json')

    logger.save_model(model, Ns=[2], init=True)  # save model initialization
    logger.print_configs()

    def return_after_n_advances(curriculum):
        return curriculum.pass_count >= 1

    # todo Maybe run a 0-shot test before starting to train?
    train(model, task, curriculum, logger, tester,
          max_training_steps=CONTINUE_CONFIGS['GENERALIZATION_TRAINING_STEPS'],
          max_epochs=CONTINUE_CONFIGS['GENERALIZATION_NUM_EPOCHS'],
          return_condition_callback=return_after_n_advances)

    print(f"Finished Generalization Experiment on network {original_network_number}, N={original_N}, K={K}", flush=True)

def get_paths_to_network_files(slurm_dir, subdir_id, checkpoint_n, strict=True):
    # slurm_dir = configs['SLURM_DIR']
    slurm_path = Path(project_root, slurm_dir)
    # subdir_id = configs['SUBDIR_ID']

    # Try both parity and dms naming conventions
    subdirs = list(slurm_path.glob(str(subdir_id) + '_grow_parity_train*'))
    if not subdirs:
        subdirs = list(slurm_path.glob(str(subdir_id) + '_grow_dms_train*'))
    print("Matching subdirectories: ", subdirs)
    if len(subdirs) != 1:
        raise Exception(f"Expecting a single matching subdirectory, found: "
                        f"{len(subdirs)}: {subdirs}")
    else:
        subdir = subdirs[0]

    # path_to_files = Path(project_root, CONTINUE_CONFIGS['CHECKPOINT_PATH'])
    path_to_files = slurm_path / subdir

    # checkpoint_n = configs['CHECKPOINT_N']
    # Use wildcard suffix to match both bare files and .zip files
    rnn_files = list(path_to_files.glob(f"rnn_*_network_N{checkpoint_n}*"))
    hnet_files = list(path_to_files.glob(f"rnn_*_hypernet_N{checkpoint_n}*"))
    init_files = list(path_to_files.glob(f"rnn_*_network_init*"))

    if strict:
        if len(rnn_files) != 1 or len(hnet_files) != 1:
            raise Exception(f"Expecting a single rnn and hypernet file, found: "
                            f"{len(rnn_files)} and {len(hnet_files)}")

    path_to_rnn = rnn_files[0]
    path_to_hypernet = hnet_files[0] if hnet_files else None
    path_to_init = init_files[0]
    return path_to_rnn, path_to_hypernet, path_to_init

def overwrite_shared_configs(regular_configs, generalization_configs):
    for k, v in generalization_configs.items():
        if k in regular_configs.keys():
            original_v = regular_configs[k]
            if v != original_v:
                print(f"[!] Overwriting {k}: {original_v} ==> {v}")
                warnings.warn(f"WARNING: {k}={original_v} of original run is being"
                f" overwritten by different value: {v} in the generalization configs ")
            else:
                print(f"Overwriting {k}, but value is identical: {v}")
            regular_configs[k] = v

def scramble_io(network, init_net, depth):
    print(f"Scrambling IO weights up to depth: {depth}. ")
    # scramble I/O
    for d in range(depth):
        with torch.no_grad():
            init_d_input = init_net.modules[f'{d}:input_layers']
            network.modules[f'{d}:input_layers'].weight.copy_(init_d_input.weight)
            network.modules[f'{d}:input_layers'].bias.copy_(init_d_input.bias)

            init_d_fc = init_net.modules[f'{d}:fc']
            network.modules[f'{d}:fc'].weight.copy_(init_d_fc.weight)
            network.modules[f'{d}:fc'].bias.copy_(init_d_fc.bias)

def hypernet_generalization(configs):
    CONTINUE_CONFIGS = copy(configs)  # these are the generalization configs, the name CONFIGS will be reserved for the original network's configurations which will be loaded below.
    del configs  # delete to avoid confusion


    path_to_rnn, path_to_hypernet, path_to_init = get_paths_to_network_files(
        CONTINUE_CONFIGS['SLURM_DIR'], CONTINUE_CONFIGS['SUBDIR_ID'],
        CONTINUE_CONFIGS['CHECKPOINT_N'])

    print(" ******   *****  *** STARTING HYPER-NET GENERALIZATION"
          " EXPERIMENTS ON: \n "
          f"path_to_rnn: {path_to_rnn} \n path_to_hypernet: {path_to_hypernet}",
          flush=True)

    checkpoint_n = CONTINUE_CONFIGS['CHECKPOINT_N']
    subdir = path_to_rnn.parent
    file_name = path_to_rnn.name
    original_N = file_name.split('_')[-1]
    original_network_number = int(file_name.split('_')[-3])
    env_vars = slurm.get_env_vars()
    timestamp = datetime.now().strftime("%y-%m-%d-%H_%M_%S")
    stamp = env_vars["SLURM_ARRAY_JOB_ID"] if env_vars["SLURM_ARRAY_JOB_ID"] else timestamp
    replica_id = CONTINUE_CONFIGS['REPLICA_ID']
    gen_dir = os.path.join(subdir, f'generalization_exp_{stamp}_N{checkpoint_n}')
    # os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.join(gen_dir, f'replica_{replica_id}')
    os.makedirs(output_dir, exist_ok=True)

    # load hypernet
    device = CONTINUE_CONFIGS.get('DEVICE', 'cpu')
    hypernet = load_and_hydrate_hypernet(path_to_hypernet, device=device, configs_file_name='configs.json')
    # load rnn — use None to preserve original hyper_w_ff setting from configs.json
    # (True for hypernet runs = CustomLinear that accepts injected weights,
    #  False for generalization = NoisyLinear with trainable weights)
    network, CONFIGS = load_and_hydrate_hierarchical_model(path_to_rnn, device=device, configs_file_name='configs.json',
                                                           hyper_w_ff_value=None)

    init_net, _ = load_and_hydrate_hierarchical_model(path_to_init, device=device, configs_file_name='configs.json',
                                                      hyper_w_ff_value=None)

    if CONTINUE_CONFIGS['SCRAMBLE_IO']:
        scramble_io(network, init_net, depth=CONFIGS['MAX_DEPTH'])
    else:
        print(f"SCRAMBLE_IO={CONTINUE_CONFIGS['SCRAMBLE_IO']}. None performed.")

    save_configs(output_dir, CONFIGS, file_name='original_configs.json')
    overwrite_shared_configs(regular_configs=CONFIGS,
                                             generalization_configs=CONTINUE_CONFIGS)
    # Establish maximum N that passed
    # todo: make sure the accuracy of the "current_depth" is actually a passing one
    # First module (normally solving N=2, already starts at current_depth=1
    #    So if you load a snapshot at N20, its network.current_depth = 19
    #     because snapshots are saved before increment.
    checkpoint_depth = network.current_depth.item()

    # rewind current_depth
    starting_training_depth = checkpoint_depth - CONTINUE_CONFIGS['STARTING_N_BEFORE_LAST_MODULE']
    network.current_depth.data = torch.tensor([starting_training_depth])

    # todo: make sure that just because hasattr(model, 'hypernet') == True, it does not trigger logic that does not apply in the generalization context
    model = ModelWithHyperNet(network=network, hypernet=hypernet,
                              criterion=nn.CrossEntropyLoss(),
                              use_vectorized=CONTINUE_CONFIGS.get('USE_VECTORIZED', False))

    # This may be False only when we are running a control experiment with
    #   checkpoint_n == 2, where we want regular training but with the same
    #   reservoir as the hypernet's
    if CONTINUE_CONFIGS['INITIALIZE_WITH_HNET']:
        Curriculum._initialize_by_hypernet(model,
                                           d_start=1,
                                           d_end=checkpoint_depth)  # initialize w_ff using the hypernet

    TASK_FUNCTION = pick_task_func(CONFIGS)
    task = Task(task_function=TASK_FUNCTION, configs=CONFIGS)

    if 'WEIGHT_DECAY' not in CONFIGS.keys():  # for backward compatibility
        CONFIGS['WEIGHT_DECAY'] = 0

    sched_opt = ScheduledOptimizer(model=model, configs=CONFIGS)

    sched_opt.step(target='schedulers', max_depth=checkpoint_depth,  #
                                num_steps=1)

    tester = Tester(task=task, test_steps=CONTINUE_CONFIGS['TEST_STEPS'],
                        testing_period=CONTINUE_CONFIGS['TESTING_PERIOD'])

    # Setup Curriculum with `hypernet` initialization upon advance:
    # Choose what N to train/test it on:
    #   - If we shift it by +/- K, we are essentially testing for specialization/generalization.
    K = CONTINUE_CONFIGS['SHIFT_TASK_BY']
    # i.e. if rnn_0_N4 was loaded, then current_depth was 3 and Ns was [2,3,4], want new Ns = [2, 3, 5] for K = 1
    LAST_N = starting_training_depth + 1  # this is the last N that the loaded network was trained on.
    Ns = list(range(2, LAST_N)) + [LAST_N + K]  # i.e. [2, 3, 5] for K = 1 since range is last element exclusive.

    print(f"Continuing training from: {Ns}")
    curriculum = Curriculum(configs=CONFIGS, init_Ns=Ns, advance_by=1,  # Note that configs=CONFIGS -- indicating same duplication configs as original net.
                initialize_with_hypernet=CONTINUE_CONFIGS["CURRICULUM_INIT_WITH_HNET"],)

    stats_file_name = f'{original_network_number}_{original_N}_gen_s{starting_training_depth}_K{K}_stats.npy'
    logger = TrainingLogger(output_path=output_dir, stats_file_name=stats_file_name, configs=CONFIGS,
                            network_number=original_network_number,
                            affixes=[original_N, 'gen',
                                     f's{starting_training_depth}', f'K{K}'])

    # TODO: Dump a git status report here too.

    save_configs(output_dir, CONTINUE_CONFIGS, file_name='generalization_configs.json')

    logger.save_model(model, Ns=[2], init=True)  # save model initialization
    logger.print_configs()

    # def return_after_n_advances(curriculum):
    #     return curriculum.pass_count >= 1

    def no_return(*args):
        return False

    # todo Maybe run a 0-shot test before starting to train?

    accuracy = tester.test(model, Ns)  # test starting model  before further training
    print(f"Starting accuracy before generalization experiment: {accuracy} (for N={Ns})")

    train(model, task,
          curriculum=curriculum,
          sched_opt=sched_opt,
          logger=logger,
          max_training_steps=CONTINUE_CONFIGS['TRAINING_STEPS'],
          max_epochs=CONTINUE_CONFIGS['NUM_EPOCHS'],
          tester=tester,
          return_condition_callback=no_return,
          )


    print(f"Finished Generalization Experiment on network {original_network_number}, N={original_N}, K={K}", flush=True)

def log_grad_net(grad, name):
    print(f"net-{name}: mean={grad.mean().item()}, std={grad.std().item()}")

def log_grad_hypernet(grad, name):
    print(f"hypernet-{name}: mean={grad.mean().item()}, std={grad.std().item()}")


# # register hooks for backward pass
def register_hooks(model):
    for name, param in model.network.named_parameters():
        if param.requires_grad:
            param.register_hook(lambda grad, n=name: log_grad_net(grad, n))
        else:
            print(f"{name} does not require grad. No hook registered. ")

    # the last condition is for compatibility with generalization experiments where the attribute is there but w_ff_in are trained.
    if hasattr(model, 'hypernet') and model.network.hyper_w_ff:
        for name, param in model.hypernet.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad, n=name: log_grad_hypernet(grad, n))
            else:
                print(f"{name} does not require grad. No hook registered. ")

def print_status():
    print("OMP_NUM_THREADS:", os.getenv("OMP_NUM_THREADS"))
    print("MKL_NUM_THREADS:", os.getenv("MKL_NUM_THREADS"))
    print("Number of CPUs visible:", os.cpu_count())

def pick_task_func(CONFIGS):
    # Figure out which task
    if CONFIGS["TASK"] == 'parity':
        TASK_FUNCTION = tasks.make_batch_Nbit_pair_parity
    elif CONFIGS["TASK"] == 'dms':
        TASK_FUNCTION = tasks.make_batch_multihead_dms
    else:
        raise Exception('Unrecognized task:', CONFIGS["TASK"])

    return TASK_FUNCTION

def grow_from_scratch_with_hypernet(configs):
    print_status()
    print("Growing from scratch with HyperNetwork...")
    # Create an ArgumentParser object
    CONFIGS = configs

    # Set the seed

    torch.manual_seed(CONFIGS["SEED"])
    torch.cuda.manual_seed(CONFIGS["SEED"])
    np.random.seed(CONFIGS["SEED"])

    ########################--SET TASK--#######################################
    TASK_FUNCTION = pick_task_func(CONFIGS)

    if CONFIGS['CURRICULUM'] != 'grow':
        raise Exception(f"Unrecognized curriculum type: {CONFIGS['CURRICULUM']}")

    task = Task(task_function=TASK_FUNCTION, configs=CONFIGS)

    ###########################--READ ENVIRONMENT VARIABLES--####################################

    env_vars = slurm.get_env_vars()
    CONFIGS.update(env_vars)
    # todo: must be replaced with a path provided via an environment variable.
    BASE_PATH = slurm.get_log_dir(results_dir=os.path.join(project_root, 'trained_models'),
                                  reuse_dir_when_local=False)
    subdir = generate_subdir(configs=CONFIGS, base_path=BASE_PATH, env_vars=env_vars, affixes=[],
                             timestamp_subdir_fmt='')
    print(f"Saving results to: {subdir}", flush=True)

    ##########################--LOG GIT STATUS--#####################################

    commit_hash, files_modified = report_git_status(os.path.join(subdir, "git_report_log.txt"))
    CONFIGS['COMMIT_HASH'] = commit_hash
    CONFIGS['FILES_MODIFIED'] = files_modified

    #########################--BUILD NETWORK & MODEL--######################################
    module_size = int(CONFIGS['NET_SIZE'])
    # NET_SIZE = list(map(int, [CONFIGS['NET_SIZE']]))  # todo: fix
    NET_SIZE = [[module_size]] * CONFIGS['MAX_DEPTH']
    # CONFIGS['NET_SIZE'] = NET_SIZE  # todo: fix

    save_configs(subdir, CONFIGS)

    for network_number in range(CONFIGS['REPLICAS']):
        print("Replica #", network_number + 1, flush=True)
        network = RNN_Hierarchical(max_depth=CONFIGS['MAX_DEPTH'],
                                 input_size=CONFIGS['INPUT_SIZE'],
                                 net_size=NET_SIZE,  # todo: fix
                                 device=CONFIGS['DEVICE'],
                                 num_classes=CONFIGS['NUM_CLASSES'],
                                 bias=CONFIGS['BIAS'],
                                 num_readout_heads_per_mod=CONFIGS['NUM_READOUT_HEADS_PER_MOD'],
                                 fixed_tau_val=1.,
                                 train_tau=CONFIGS['TRAIN_TAU'],
                                 freeze_by_no_grad=CONFIGS['FREEZE_BY_NO_GRAD'],
                                hyper_w_ff=True)

        network.to(CONFIGS['DEVICE'])

        hypernet = FeedForwardHyperNetwork(n_source=module_size,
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
                                           ff_noise=CONFIGS['HYPER_FF_NOISE'],
                                           )
        hypernet.to(CONFIGS['DEVICE'])

        # OPTIMIZERS, SCHEDULERS = create_optimizers(MODEL=network, CONFIGS=CONFIGS)
        CRITERION = nn.CrossEntropyLoss()
        curriculum = Curriculum(CONFIGS, init_Ns=[2], advance_by=1,
           initialize_with_hypernet=CONFIGS["CURRICULUM_INIT_WITH_HNET"])

        model = ModelWithHyperNet(network=network, hypernet=hypernet,
                                  criterion=CRITERION,
                                  use_vectorized=CONFIGS.get('USE_VECTORIZED', False))

        # register_hooks(model)

        sched_opt = ScheduledOptimizer(model=model, configs=CONFIGS)

        if CONFIGS['SCHEDULE_AT_INIT']:
            sched_opt.step(target='schedulers', max_depth=CONFIGS['MAX_DEPTH'],  #
                           num_steps=1)

        # i.e. test at the end of every epoch after the last training step
        tester = Tester(task=task, test_steps=CONFIGS['TEST_STEPS'],
                                 testing_period=CONFIGS['TRAINING_STEPS'])
        stats_file_name = f'{network_number}_stats.npy'
        logger = TrainingLogger(output_path=subdir, stats_file_name=stats_file_name,
                                network_number=network_number,
                                configs=CONFIGS, affixes=[''])
        logger.save_model(model, Ns=[2], init=True)  # save model initialization
        logger.print_configs()

        def dummy(*args):
            return False

        train(model, task, curriculum, sched_opt, logger, tester,
              max_training_steps=CONFIGS['TRAINING_STEPS'],
              max_epochs=CONFIGS['NUM_EPOCHS'],
              return_condition_callback=dummy)

        print("Finished HyperNet Experiment replica #", network_number, flush=True)
        print("Results saved in", subdir, flush=True)


if __name__ == '__main__':
    from configs import (run_defaults, generalization_defaults,
                         hypernet_generalization_defaults)

    generalization_experiment = False
    hypernet_experiment = False
    hypernet_generalization_experiment = False
    # look for '--GENERALIZATION_EXPERIMENT={value}' in sys.argv and set
    #  gen_experiment to True if found AND value is True.
    for arg in sys.argv:
        if '--GENERALIZATION_EXPERIMENT=' in arg:
            generalization_experiment = arg.split('=')[-1].upper() == 'TRUE'
        elif '--HYPERNET_EXPERIMENT=' in arg:
            hypernet_experiment = arg.split('=')[-1].upper() == 'TRUE'
        elif '--HYPERNET_GENERALIZATION_EXPERIMENT=' in arg:
            hypernet_generalization_experiment = arg.split('=')[-1].upper() == 'TRUE'

    if sum([generalization_experiment, hypernet_experiment, hypernet_generalization_experiment]) > 1:
        raise Exception("Only one of GENERALIZATION_EXPERIMENT, "
                        "HYPERNET_EXPERIMENT, and"
                        " HYPERNET_GENERALIZATION_EXPERIMENT can be true.")

    if generalization_experiment:
        configs = config_parser.parse_args(generalization_defaults)
        grow_from_old_checkpoint(configs)
    elif hypernet_experiment:
        configs = config_parser.parse_args(run_defaults)
        grow_from_scratch_with_hypernet(configs)
    elif hypernet_generalization_experiment:
        configs = config_parser.parse_args(hypernet_generalization_defaults)
        hypernet_generalization(configs)
    elif generalization_experiment is False:
        configs = config_parser.parse_args(run_defaults)
        grow_from_scratch(configs)
