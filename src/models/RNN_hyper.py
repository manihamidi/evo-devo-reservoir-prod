import math

import torch
import torch.nn as nn


class FeedForwardHyperNetwork(nn.Module):
    def __init__(self, n_source, n_target, num_contexts,
                 context_embedding_dim, idx_embedding_dim, hidden_dim=32, mlp_depth=2, batchnorm=False,
                 use_fourier=False, fourier_dim=256, fourier_scale=1.0, ff_noise=0.0):
        """
        Args:
            n_source (int): Number of source neurons.
            n_target (int): Number of target neurons.
            num_contexts (int): Total number of discrete context values.
            context_embedding_dim (int): Dimensionality for context embedding (used if use_fourier=False).
            idx_embedding_dim (int): Dimensionality for index embeddings (used if use_fourier=False).
            hidden_dim (int): Hidden layer size for the MLP.
            mlp_depth (int): Depth of the MLP (minimum is 2).
            batchnorm (bool): Whether to apply batch normalization in the MLP.
            use_fourier (bool): If True, use a Gaussian random Fourier feature mapping for the entire 3D input.
            fourier_dim (int): Number of random Fourier frequencies. The mapping outputs 2 * fourier_dim features.
            fourier_scale (float): Scale (standard deviation) for sampling the Gaussian frequencies.
        """
        super(FeedForwardHyperNetwork, self).__init__()
        self.n_source = n_source
        self.n_target = n_target
        self.use_fourier = use_fourier
        self.ff_noise = ff_noise

        if not self.use_fourier:
            # Use learned embeddings for source and target indices.
            self.source_embedding = nn.Embedding(n_source, idx_embedding_dim)
            self.target_embedding = nn.Embedding(n_target, idx_embedding_dim)
            # Use learned embedding for context.
            self.context_embedding = nn.Embedding(num_contexts, context_embedding_dim)
            input_dim = 2 * idx_embedding_dim + context_embedding_dim
        else:
            # For Fourier mapping, we treat the inputs as a 3D coordinate.
            # Save num_contexts to normalize the context coordinate.
            self.num_contexts = num_contexts
            # Instead of learned embeddings, we use a fixed random matrix B of shape (fourier_dim, 3).
            # The entries are sampled from N(0, fourier_scale^2).
            self.fourier_dim = fourier_dim  # number of random frequencies
            self.B = nn.Parameter(torch.randn(fourier_dim, 3) * fourier_scale)  # uncomment to make B trainable.
            # self.register_buffer('B', torch.randn(fourier_dim, 3) * fourier_scale)
            # The Fourier mapping outputs 2 * fourier_dim features.
            input_dim = 2 * fourier_dim  # todo: why 2x?

        # Build the MLP with the computed input dimension.
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        if batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.LeakyReLU())
        # Additional hidden layers (if mlp_depth > 2)
        for _ in range(mlp_depth - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU())
        # Final output layer: scalar output
        layers.append(nn.Linear(hidden_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward_single(self, src_idx, tgt_idx, context):
        """
        Computes the weight for a single edge (or a batch of edges).

        Args:
            src_idx (Tensor): Tensor of source neuron indices.
            tgt_idx (Tensor): Tensor of target neuron indices.
            context (Tensor): Tensor of context indices.

        Returns:
            Tensor: Scalar weight(s) for the edge(s).
        """
        if not self.use_fourier:
            # Traditional branch: use learned embeddings.
            src_emb = self.source_embedding(src_idx)
            tgt_emb = self.target_embedding(tgt_idx)
            context_emb = self.context_embedding(context)
            x = torch.cat([src_emb, tgt_emb, context_emb], dim=-1)
        else:
            # Fourier branch: treat src_idx, tgt_idx, and context as a 3D coordinate.
            # Normalize indices to [0, 1] (assumes indices in {0, ..., n-1} for src and tgt,
            # and context in {0, ..., num_contexts-1})
            src_norm = src_idx.float() / (self.n_source - 1)
            tgt_norm = tgt_idx.float() / (self.n_target - 1)
            context_norm = context.float() / (self.num_contexts - 1)
            # Stack to form a coordinate of shape (..., 3)
            coords = torch.stack([src_norm, tgt_norm, context_norm], dim=-1)
            # Compute the projection: 2π * (coords @ B^T)
            projection = 2 * math.pi * coords @ self.B.t()  # shape: (..., fourier_dim)
            # Compute cosine and sine features and concatenate them.
            fourier_features = torch.cat([torch.cos(projection), torch.sin(projection)], dim=-1)
            x = fourier_features
        weight = self.mlp(x)
        return weight.squeeze(-1)

    def forward_all(self, context):
        """
        Computes the entire weight matrix (n_source x n_target) for a given context.

        Args:
            context (int): A single integer representing the context.

        Returns:
            Tensor: A weight matrix of shape (n_source, n_target).
        """
        device = next(self.parameters()).device

        # Create a grid of source and target indices.
        src_indices = torch.arange(self.n_source, device=device).unsqueeze(1).expand(self.n_source, self.n_target)
        tgt_indices = torch.arange(self.n_target, device=device).unsqueeze(0).expand(self.n_source, self.n_target)
        # Flatten the indices.
        src_indices = src_indices.reshape(-1)
        tgt_indices = tgt_indices.reshape(-1)
        # Create a context tensor matching the number of pairs.
        if not self.use_fourier:
            context_tensor = torch.tensor(context, dtype=torch.long, device=device).expand(src_indices.shape)
        else:
            # For Fourier branch, context is treated as a coordinate.
            context_tensor = torch.tensor(context, dtype=torch.long, device=device).expand(src_indices.shape)
        # Compute the weights for all pairs.
        weights = self.forward_single(src_indices, tgt_indices, context_tensor)
        # Reshape to (n_source, n_target).
        weight_matrix = weights.view(self.n_source, self.n_target)

        if self.ff_noise > 0.0:
            delta = torch.randn_like(weight_matrix)  # ,generator=generator)
            delta_norm = torch.linalg.norm(delta, ord="fro")
            weight_norm = torch.linalg.norm(weight_matrix, ord="fro")
            noise = self.ff_noise * weight_norm / delta_norm * delta
            weight_matrix = weight_matrix + noise

        return weight_matrix

