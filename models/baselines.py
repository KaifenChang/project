"""
Baseline models for Burgers' equation benchmarks.

Models implemented:
    1. NN   - Point-wise feedforward neural network
    2. FCN  - Fully Convolutional Network
    3. PCANN - PCA-based neural network operator

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# 1. NN: Point-wise feedforward neural network
# ---------------------------------------------------------------------------
class PointwiseNN(nn.Module):
    """
    Simple point-wise feedforward network.
    Applies the same MLP independently at each spatial point.
    Input: (u0(x), x) -> output: u1(x)
    """

    def __init__(self, hidden_dim=256, n_layers=4):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        x : (batch, s) - input function values
        returns : (batch, s)
        """
        batch, s = x.shape
        device = x.device

        grid = torch.linspace(0, 1, s + 1, device=device)[:-1]
        grid = grid.unsqueeze(0).expand(batch, -1)

        # (batch, s, 2): [u0(x_i), x_i]
        inp = torch.stack([x, grid], dim=-1)
        out = self.net(inp)
        return out.squeeze(-1)


# ---------------------------------------------------------------------------
# 2. FCN: Fully Convolutional Network
# ---------------------------------------------------------------------------
class FCN(nn.Module):
    """
    Fully Convolutional Network baseline (Zhu & Zabaras, 2018 style).
    Uses 1D convolutions with residual connections.
    Resolution-dependent: trained and tested at the same resolution.
    """

    def __init__(self, in_channels=1, width=64, n_blocks=6):
        super().__init__()
        self.lift = nn.Conv1d(in_channels, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(self._make_block(width))
        self.proj = nn.Conv1d(width, 1, kernel_size=3, padding=1)

    def _make_block(self, width):
        return nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        """
        x : (batch, s)
        returns : (batch, s)
        """
        x = x.unsqueeze(1)  # (batch, 1, s)
        x = F.relu(self.lift(x))

        for block in self.blocks:
            x = F.relu(x + block(x))

        x = self.proj(x)
        return x.squeeze(1)


# ---------------------------------------------------------------------------
# 3. PCANN: PCA-based autoencoder + neural network
# ---------------------------------------------------------------------------
class PCANN(nn.Module):
    """
    PCA Neural Network operator (Bhattacharya et al., 2020).

    1. Encode input using PCA basis (precomputed)
    2. Map PCA coefficients with an MLP
    3. Decode output using PCA basis

    The PCA bases are computed from training data and fixed during training.
    Only the MLP is learned.
    """

    def __init__(self, n_components=128, hidden_dim=256, n_layers=4):
        super().__init__()
        self.n_components = n_components

        # These are set by fit_pca()
        self.register_buffer("input_mean", torch.zeros(1))
        self.register_buffer("output_mean", torch.zeros(1))
        self.register_buffer("input_basis", torch.zeros(1))
        self.register_buffer("output_basis", torch.zeros(1))

        layers = [nn.Linear(n_components, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, n_components))
        self.mlp = nn.Sequential(*layers)

        self._pca_fitted = False

    def fit_pca(self, train_inputs, train_outputs):
        """
        Compute PCA bases from training data (run once before training).

        Parameters
        ----------
        train_inputs : Tensor (N, s)
        train_outputs : Tensor (N, s)
        """
        self.input_mean = train_inputs.mean(dim=0, keepdim=True)
        self.output_mean = train_outputs.mean(dim=0, keepdim=True)

        input_centered = train_inputs - self.input_mean
        output_centered = train_outputs - self.output_mean

        U_in, _, _ = torch.linalg.svd(input_centered.T, full_matrices=False)
        U_out, _, _ = torch.linalg.svd(output_centered.T, full_matrices=False)

        self.input_basis = U_in[:, : self.n_components]   # (s, k)
        self.output_basis = U_out[:, : self.n_components]  # (s, k)

        self._pca_fitted = True

    def encode(self, x):
        """Project onto PCA basis: (batch, s) -> (batch, n_components)"""
        return (x - self.input_mean) @ self.input_basis

    def decode(self, z):
        """Reconstruct from PCA coefficients: (batch, n_components) -> (batch, s)"""
        return z @ self.output_basis.T + self.output_mean

    def forward(self, x):
        """
        x : (batch, s)
        returns : (batch, s)
        """
        z_in = self.encode(x)
        z_out = self.mlp(z_in)
        return self.decode(z_out)
