from typing import Optional


def resolve_parameter_count(r):
    if r['HYPERNET_EXPERIMENT']:         
        kwargs = dict(
                    E=r['IDX_EMBEDDING_DIM'],
                    D=r['HYPER_DEPTH'],
                    H=r['HYPER_HIDDEN_DIM'],
                    M=r['NET_SIZE'],
                    num_embed_m=r['N_MAX'],
                    share_node_embeddings=False,
                    hh_frozen=True, 
                    input_frozen=True, 
                    include_output=False)
        # when acc_len = 3 it means N=2 has been solved and now Ns=[2,3] which means only 1 ff weight is being learned
        pcounts = [g_net_param_count(**kwargs, N_max=acc_len) for acc_len in r['len_accuracies']]
        pratios = [acc_len / pcounts[i] for i, acc_len in enumerate(r['len_accuracies'])]
    else:
        kwargs = dict(M=r['NET_SIZE'],
                      hh_frozen=True, 
                      input_frozen=True, 
                      include_output=False)
        # when acc_len = 3 it means N=2 has been solved and now Ns=[2,3] which means only 1 ff weight is being learned
        pcounts = [p_net_param_count(**kwargs, N_max=acc_len) for acc_len in r['len_accuracies']]
        pratios = [acc_len / pcounts[i] for i, acc_len in enumerate(r['len_accuracies'])]
    
    return pcounts, pratios  


def g_net_param_count(E: int,
                      D: int,
                      H: int,
                      M: int,
                      num_embed_m: int,
                      *,
                      share_node_embeddings: bool = False,
                      hh_frozen: bool = True,
                      input_frozen: bool = True,
                      include_output: bool = False,
                      N_max: Optional[int] = None) -> int:
    """
    Parameter count for the hyper‑network (“g‑net”).

    share_node_embeddings=True  → one nn.Embedding shared for i & j
    share_node_embeddings=False → distinct tables for i and j

    N_max is only used when hh_frozen or input_frozen is False, or include_output is True.
    """
    # ── embeddings ────────────────────────────────────────────────
    n_node_tables = 1 if share_node_embeddings else 2
    embedding_dict_params = n_node_tables * M * E + num_embed_m * E

    # weights from concat([e_i,e_j,e_m]) → first hidden layer
    embedding_to_mlp_weights = 3 * E * H           # weights only
    embedding_params = embedding_dict_params + embedding_to_mlp_weights

    # ── hidden MLP (D layers, width H) ────────────────────────────
    mlp_weights = (D - 1) * H ** 2                 # (layer 2 … D)
    mlp_biases  = D * H                            # all hidden biases
    mlp_params  = mlp_weights + mlp_biases

    # ── last hidden → single output ───────────────────────────────
    mlp_to_out_params = H + 1                      # H weights + 1 bias

    # ── p‑net-specific terms — need N_max if used ─────────────────────────────
    needs_N_max = not hh_frozen or not input_frozen or include_output
    if needs_N_max and N_max is None:
        raise ValueError("N_max must be specified when hh_frozen or input_frozen is False, or include_output is True.")

    if hh_frozen:
        n_hh = M ** 2
    else:
        n_hh = N_max * M ** 2

    if input_frozen:
        n_input = M
    else:
        n_input = N_max * M

    if include_output:
        n_output = 2 * N_max * M  # assumes readout head has two neurons.
    else:
        n_output = 0

    return embedding_params + mlp_params + mlp_to_out_params + n_hh + n_input + n_output


def p_net_param_count(N_max: int, M: int, hh_frozen=True, input_frozen=True, include_output=True) -> int:
    """Parameter count for the direct modular network (“p‑net only”)."""
    n_ff =  (N_max - 1) * M ** 2                    # no biases here
    if hh_frozen:
        n_hh = M ** 2
    else:
        n_hh = N_max * M ** 2

    if input_frozen:
        n_input = M
    else:
        n_input = N_max * M

    if include_output:
        n_output = 2 * N_max * M  # assumes readout head has two neurons.
    else:
        n_output = 0

    n_total = n_ff + n_hh + n_input + n_output
    return n_total
