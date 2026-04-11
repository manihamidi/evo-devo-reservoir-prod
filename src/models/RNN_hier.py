from collections import defaultdict
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomLinear(nn.Module):
    """
    A custom linear layer used for implementing w_ff_in injected by a hypernet.
    Attributes
    ----------
    bias : nn.Parameter or None
        The learnable bias of the linear layer. If `bias=True` during instantiation,
        this attribute will be a learnable tensor; otherwise, it will be set to None.
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.
    weight : NoneType
        Placeholder for potential weight registration to maintain interface consistency.
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        # Optionally, register a dummy weight if needed for interface consistency.
        self.register_parameter('weight', None)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, input, weight_matrix):
        # Use the hypernetwork's output directly.
        return F.linear(input, weight_matrix, self.bias)

class NoisyLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, epsilon=0.0):
        super().__init__(in_features, out_features, bias)
        self.epsilon = epsilon          # std‑dev of the perturbation

    def forward(self, x):
        if self.training and self.epsilon > 0:
            # noise has requires_grad=False by default
            delta = torch.randn_like(self.weight)  # ,generator=generator)
            delta_norm = torch.linalg.norm(delta, ord="fro")
            weight_norm = torch.linalg.norm(self.weight, ord="fro")
            noise = self.epsilon * weight_norm / delta_norm * delta
            w = self.weight + noise
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


class RNN_Hierarchical(nn.Module):
    '''
    Custom RNN class so that we can make RNNs with layers with different sizes,
    and also to save hidden_layer states through time.

     Parameters
    -----------
    input_size: int
        size of input (it has been always 1)
    net_size: list of lists of ints
        list of number of neurons per layer of each module: net_size[module][layer]
    num_classes: int
        number of classes for classification
    bias: boolean, default True
        if we include bias terms
    num_readout_heads: int
        number of outputs
    tau: float, if train_tau = False
        decay time constant of a single neuron outside the network
    train_tau: boolean, default False
        if we train the taus
    '''

    def __init__(self, max_depth, net_size, device,
                 input_size=1,
                 num_classes=2,
                 bias=True,
                 num_readout_heads_per_mod=1,
                 fixed_tau_val=1.,
                 train_tau=True,
                 freeze_by_no_grad=False,
                 hyper_w_ff=False,
                 w_ff_noise=0.0,
                 ):
        """

        Args:
            max_depth: [int] how many modules there are in the hierarchy
            net_size:  [list of lists of ints], number of neurons per module, per layer. i.e. Each list is a module.
            input_size: [int] size of input (it has been always 1)
            num_classes: [int] number of classes for classification at the end of each "head"
            bias: [bool] if we include bias terms
            num_readout_heads_per_mod: [int] number of readout heads per module
            fixed_tau_val: [float] for when train_tau = False
            train_tau: [bool] if we let backprop train the taus or not
        """
        super(RNN_Hierarchical, self).__init__()

        self.freeze_by_no_grad = freeze_by_no_grad
        self.input_size = input_size
        self.net_size = net_size
        self.num_classes = num_classes
        self.bias = bias
        self.num_readout_heads_per_mod = num_readout_heads_per_mod
        self.fixed_tau = fixed_tau_val
        self.train_tau = train_tau
        self.max_depth = max_depth  # todo: since there is 1 read-out head per module, depth = num_readout_heads so one is redundant
        self.current_depth = nn.Parameter(torch.tensor([1]), requires_grad=False)  #  The network starts with a single module and therefore depth=1. We register it as a parameter so that it is saved in the model.  #
        self.device = device
        self.afunc = nn.LeakyReLU()
        self.taus = defaultdict()
        self.modules = defaultdict()  # module_dict[network][layer] = layer_object  # todo: should probably use nn.ModuleDict() instead. BUt likely doesn't support nested dicts. Can get around it using tuple keys: (module number[int], parameter name[str])
        self.hyper_w_ff = hyper_w_ff  # if true, w_ff are not themselves trained parameters, instead they are generated by a hypernet whose parameters are trained.
        self.w_ff_noise = w_ff_noise

        for d in range(self.max_depth):
            # todo: for now just do single layer modules. Later we can add multi-layer modules.
            self.modules[f'{d}:input_layers'] = nn.Linear(input_size, net_size[d][0], bias=bias)
            # recurrent connections
            self.modules[f'{d}:w_hh'] = nn.Linear(net_size[d][0], net_size[d][0], bias=False)
                                           #for i in range(len(net_size))]

            # forward connections from another module in the hierarchy
            if d > 0:
                # only defined for d > 0 since the very first module doesn't receive any inputs other than input data.
                if self.hyper_w_ff:
                    self.modules[f'{d}:w_ff_in'] = CustomLinear(net_size[d - 1][-1], net_size[d][0],
                                                             bias=False)  # make this a list for consistency, even though only one element.
                else:
                    self.modules[f'{d}:w_ff_in'] = NoisyLinear(net_size[d - 1][-1], net_size[d][0], bias=False, epsilon=self.w_ff_noise)  # make this a list for consistency, even though only one element.

            # setting the single neuron tau
            if self.train_tau: # todo: specify the depth
                # fixed trainble tau  # todo: is this fixed or trainable? It can't be both.
                self.taus[f'{d}'] = nn.Parameter(1 + 1. * torch.rand(net_size[d][0]), requires_grad=True)
            else:
                # fixed tau
                self.taus[f'{d}'] = nn.Parameter(torch.Tensor([self.fixed_tau]), requires_grad=False)

            # todo: for 'grow' curriculum it only makes sense to have 1 read out head per module, each with their own fc parameter sets.
            self.modules[f'{d}:fc'] = nn.Linear(net_size[d][-1], num_classes, bias=bias)


        self.parameter_dict = nn.ParameterDict(self.taus)  # so that parameters are registered by torch.
        self.non_trained_params = nn.ParameterList([self.current_depth])
        self.module_dict = nn.ModuleDict(self.modules)

        # Cache for vectorized forward pass - rebuilt when depth changes
        self._vectorized_cache = {'depth': 0}

    def _build_unified_adjacency_matrix(self, w_ff_injection=None):
        """
        Build unified adjacency matrix W that captures all recurrent and feedforward connections.

        Returns block lower-triangular matrix:
            W = [W_hh[0]     0          0       ...  ]
                [W_ff[1]  W_hh[1]      0       ...  ]
                [  0      W_ff[2]   W_hh[2]    ...  ]
                [  ...      ...       ...      ...  ]

        Uses torch.cat (functional) rather than in-place __setitem__ to build W.
        This produces a flat autograd graph where each weight tensor connects to W
        through just two cat operations, instead of a chain of N in-place ops.

        Args:
            w_ff_injection: Optional hypernetwork-generated weights for feedforward connections

        Returns:
            torch.Tensor: Unified weight matrix of size (N_total, N_total)
        """
        depth = self.current_depth.item()
        module_sizes = [self.net_size[d][0] for d in range(depth)]
        # Get actual device from a parameter (self.device may be stale after .to())
        actual_device = self.modules['0:w_hh'].weight.device

        row_blocks = []
        for d in range(depth):
            n_curr = module_sizes[d]
            col_blocks = []

            for d2 in range(depth):
                n_d2 = module_sizes[d2]

                if d2 == d:
                    # Diagonal block: recurrent connections
                    col_blocks.append(self.modules[f'{d}:w_hh'].weight)

                elif d2 == d - 1 and d > 0:
                    # Lower-diagonal block: feedforward from previous module
                    if self.hyper_w_ff and w_ff_injection is not None:
                        col_blocks.append(w_ff_injection[d])
                    elif self.hyper_w_ff and w_ff_injection is None:
                        raise ValueError(
                            f"hyper_w_ff=True but w_ff_injection is None for depth {d}. "
                            "When using CustomLinear (hypernet mode), w_ff_injection must be provided."
                        )
                    else:
                        col_blocks.append(self.modules[f'{d}:w_ff_in'].weight)

                else:
                    # Zero block
                    col_blocks.append(torch.zeros(n_curr, n_d2, device=actual_device))

            row_blocks.append(torch.cat(col_blocks, dim=1))

        W = torch.cat(row_blocks, dim=0)
        return W

    def _expand_tau_vector(self):
        """
        Expand module-wise tau values to neuron-wise vector.

        Returns:
            torch.Tensor: Tau values repeated for each neuron, size (N_total,)
        """
        depth = self.current_depth.item()
        tau_parts = []

        for d in range(depth):
            n = self.net_size[d][0]
            tau_d = self.parameter_dict[f'{d}']

            if tau_d.numel() == 1:
                # Single tau value for entire module - repeat n times
                tau_parts.append(tau_d.repeat(n))
            else:
                # Per-neuron tau values - use directly
                tau_parts.append(tau_d)

        return torch.cat(tau_parts)

    def _concat_states(self, net_hs):
        """Concatenate module states into single vector."""
        return torch.cat([net_hs[d][0] for d in range(len(net_hs))], dim=1)

    def _split_states(self, h_full, module_sizes):
        """Split concatenated state vector back into per-module states."""
        net_hs = []
        offset = 0
        for n in module_sizes:
            net_hs.append([h_full[:, offset:offset+n]])
            offset += n
        return net_hs

    def _concat_inputs(self, net_x, t):
        """Concatenate input projections for all modules at timestep t."""
        depth = len(net_x)
        return torch.cat([net_x[d][t, ...] for d in range(depth)], dim=1)

    def forward_vectorized(self, data, w_ff_injection=None, net_hs=None, hs=None, savetime=False, classify_in_time=False, index_in_head=None):
        """
        Vectorized forward pass using unified adjacency matrix.
        Produces identical outputs to forward() but with better efficiency.
        """
        depth = self.current_depth.item()

        # Initialize hidden states if not provided
        actual_device = data.device
        if net_hs is None:
            net_hs = []
            for d in range(depth):
                hs = [0.1 * torch.rand(data.size(1), net_size).to(actual_device) for net_size in self.net_size[d]]
                net_hs.append(hs)

        # Pre-compute input projections for all modules
        # Debug: check devices before forward
        for d in range(min(depth, 3)):
            il_dev = self.modules[f'{d}:input_layers'].weight.device
            if str(il_dev) != str(data.device):
                print(f"[DEBUG] DEVICE MISMATCH: data on {data.device}, modules[{d}:input_layers] on {il_dev}")
                print(f"[DEBUG] module_dict[{d}:input_layers] on {self.module_dict[f'{d}:input_layers'].weight.device}")
                print(f"[DEBUG] self.device = {self.device}")
        net_x = []
        for d in range(depth):
            x = self.modules[f'{d}:input_layers'](data)
            net_x.append(x)

        if classify_in_time:
            out = []

        # Setting self-connections to zero
        for d in range(depth):
            for i in range(len(self.net_size[d])):
                self.modules[f'{d}:w_hh'].weight.data.fill_diagonal_(0.)

        # Build unified adjacency matrix
        W = self._build_unified_adjacency_matrix(w_ff_injection)

        # Expand tau values to match full state size
        tau_full = self._expand_tau_vector()
        if self.train_tau:
            tau_full = torch.clamp(tau_full, min=1.0)

        # Get module sizes for splitting/concatenating
        module_sizes = [self.net_size[d][0] for d in range(depth)]

        net_hs_t = []
        for t in range(data.size(0)):
            h_full = self._concat_states(net_hs)
            input_full = self._concat_inputs(net_x, t)

            Wh = torch.matmul(h_full, W.t())
            activated = self.afunc(Wh + input_full)
            h_full = (1 - 1/tau_full) * h_full + activated / tau_full

            net_hs = self._split_states(h_full, module_sizes)

            if savetime:
                net_hs_t.append([hs_[0].clone() for hs_ in net_hs])

            if classify_in_time:
                if index_in_head is None:
                    out.append([self.modules[f'{d}:fc'](net_hs[d][0]) for d in range(depth)])
                else:
                    out.append([
                        self.modules[f'{d}:fc'](net_hs[d][0])
                        for d in ([index_in_head] if isinstance(index_in_head, int) else index_in_head)
                    ])

        if not classify_in_time:
            if index_in_head is None:
                out = [self.modules[f'{d}:fc'](net_hs[d][0]) for d in range(depth)]
            else:
                out = [
                    self.modules[f'{d}:fc'](net_hs[d][0])
                    for d in ([index_in_head] if isinstance(index_in_head, int) else index_in_head)
                ]

        if savetime:
            return net_hs_t, out

        return net_hs, out

    def forward(self, data, w_ff_injection=None, net_hs=None, hs=None, savetime=False, classify_in_time=False, index_in_head=None):
        """
        input: data [batch_size, sequence length, input_features]
        output:
                hs: list of hidden layer states at final time
                hs_t (if savetime): list of hidden layer states for all time points,
                    shape=[time, num_layers]
                out: readout from the fc layers at the end,
                    shape=[batch_size, self.num_classes],
        index_in_head: if we want to have faster evaluation,
            we can pass the index of the head that we want to return
        """
        if net_hs is None:  # randomly initializes rnn state for use in first time step of forward pass
            net_hs = []
            for d in range(self.current_depth):
                hs = [0.1 * torch.rand(data.size(1), net_size).to(data.device) for net_size in self.net_size[d]]
                net_hs.append(hs)

        net_x = []
        for d in range(self.current_depth):
            # todo: what does this stack().mean() do? Why would ther be any averaging anyways?
            # todo: NEED TO GET RID OF THIS. This was a hack to network work with signal that is more than 1D.
            x = torch.stack([self.modules[f'{d}:input_layers'](data)]).mean(dim=0) # [ *, H_in] -> [*, H_out]
            net_x.append(x)
        if classify_in_time:
            out = []

        # putting self connenctions to zero
        for d in range(self.current_depth):
            for i in range(len(self.net_size[d])):
                self.modules[f'{d}:w_hh'].weight.data.fill_diagonal_(0.)

        net_hs_t = []
        for t in range(data.size(0)):
            # NOTE:
            # new_net_hs is the activation of neurons in all layers of all modules at time t. new_net_hs[d] is the activations of the neurons in the d-th module at time t.
            # net_hs is the activation of neurons in all layers of all modules at time t - 1.
            # hs is the activation of neurons in the last layer of the current module in the loop at time t.
            # create a new list of states to not overwrite t - 1.
            new_net_hs = []
            for d in range(self.current_depth):
                no_grad_condition = d < self.current_depth.item() - 1 and self.freeze_by_no_grad
                with torch.no_grad() if no_grad_condition else contextlib.nullcontext():
                    # todo: for now just do 1-layer modules and get the values from this single layer immediately
                    if d > 0:  # i.e. d=1 corresponds to W_FF from N=2 → N=3, etc.
                        if self.hyper_w_ff:
                            hier_signal = self.modules[f'{d}:w_ff_in'](net_hs[d-1][-1], w_ff_injection[d])
                        else:
                            # if we are in the second module or higher, we have input from the previous (j-1) module
                            hier_signal = self.modules[f'{d}:w_ff_in'](net_hs[d - 1][-1])
                    else:
                        hier_signal = 0

                    for i in range(len(self.net_size[d])):  # net_size[d] is normally just 1.  # todo: prob won't work if net_size[d] > 1, because hs is not stored for each layer.
                        if self.train_tau:
                            if d == 0:  # todo: this is redundant if i'm already setting hier_signal to 0 for d > 0.
                                hs = (1 - 1 / torch.clamp(self.parameter_dict[f'{d}'], min=1.)) * net_hs[d][0] + \
                                     self.afunc(self.modules[f'{d}:w_hh'](net_hs[d][0]) + net_x[d][t, ...]) / (torch.clamp(self.parameter_dict[f'{d}'], min=1.))
                            else:
                                hs = (1 - 1 / (torch.clamp(self.parameter_dict[f'{d}'], min=1.))) * net_hs[d][0] + \
                                     self.afunc(self.modules[f'{d}:w_hh'](net_hs[d][0]) + hier_signal + net_x[d][t, ...]) / (torch.clamp(self.parameter_dict[f'{d}'], min=1.))
                        else:
                            ## with fixed tau
                            # Note: Every layer in the module gets the hier_signal from previous module. #todo: correct?
                            if d == 0: # todo: this is redundant if i'm already setting hier_signal to 0 for d > 0.
                                hs = (1 - 1/self.parameter_dict[f'{d}']) * net_hs[d][0] + \
                                        self.afunc(self.modules[f'{d}:w_hh'](net_hs[d][0]) + net_x[d][t, ...])/(self.parameter_dict[f'{d}'])
                            else:
                                hs = (1 - 1/(self.parameter_dict[f'{d}'])) * net_hs[d][0] + \
                                        self.afunc(self.modules[f'{d}:w_hh'](net_hs[d][0]) + hier_signal + net_x[d][t, ...])/(self.parameter_dict[f'{d}'])
                    new_net_hs.append([hs])  # todo: is it wrapped in a list because it's a single layer module?
            net_hs = new_net_hs

            if savetime:  # saves the state of the network at every time step (used for auto-correlation analysis)
                net_hs_t.append([hs_[0].clone() for hs_ in net_hs])
            if classify_in_time:
                if index_in_head is None:
                    out.append([self.modules[f'{d}:fc'](net_hs[d][0]) for d in range(self.current_depth)])
                else:
                    out.append([
                        self.modules[f'{d}:fc'](net_hs[d][0])
                        for d in ([index_in_head] if isinstance(index_in_head, int) else index_in_head)
                    ])

        if not classify_in_time:
            if index_in_head is None:
                out = [self.modules[f'{d}:fc'](net_hs[d][0]) for d in range(self.current_depth)]
            else:
                out = [
                    self.modules[f'{d}:fc'](net_hs[d][0])
                    for d in ([index_in_head] if isinstance(index_in_head, int) else index_in_head)
                ]

        if savetime:
            return net_hs_t, out

        return net_hs, out


def init_model(
    INPUT_SIZE=1,
    NET_SIZE=[50],
    DEPTH = 10,
    NUM_CLASSES=2,
    BIAS=True,
    NUM_READOUT_HEADS_PER_MOD=1,
    TRAIN_TAU=True,
    DEVICE='cpu',
    FREEZE_BY_NO_GRAD=False,
):
    # init new model

    rnn = RNN_Hierarchical(max_depth=DEPTH,
                           input_size=INPUT_SIZE,
                           net_size=NET_SIZE,
                           num_classes=NUM_CLASSES,
                           bias=BIAS,
                           num_readout_heads_per_mod=NUM_READOUT_HEADS_PER_MOD,
                           fixed_tau_val=1.,
                           train_tau=TRAIN_TAU,
                           device=DEVICE,
                           freeze_by_no_grad=FREEZE_BY_NO_GRAD,
                           ).to(DEVICE)
    return rnn
