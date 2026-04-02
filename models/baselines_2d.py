"""
Baseline models for 2D Darcy Flow benchmarks.

Models:
    1. NN   - Point-wise feedforward neural network
    2. FCN  - Fully Convolutional Network (2D)
    3. PCANN - PCA-based neural network operator (2D)

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointwiseNN2d(nn.Module):
    """
    Point-wise feedforward network for 2D.
    Input: (a(x), x1, x2) → output: u(x) independently at each grid point.
    """

    def __init__(self, hidden_dim=256, n_layers=4):
        super().__init__()
        layers = [nn.Linear(3, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        x : (batch, s1, s2) - input coefficient field a(x)
        returns : (batch, s1, s2)
        """
        batch, s1, s2 = x.shape
        device = x.device

        gx = torch.linspace(0, 1, s1, device=device)
        gy = torch.linspace(0, 1, s2, device=device)
        grid_x, grid_y = torch.meshgrid(gx, gy, indexing="ij")
        grid_x = grid_x.unsqueeze(0).expand(batch, -1, -1)
        grid_y = grid_y.unsqueeze(0).expand(batch, -1, -1)

        inp = torch.stack([x, grid_x, grid_y], dim=-1)  # (batch, s1, s2, 3)
        out = self.net(inp)
        return out.squeeze(-1)


class FCN2d(nn.Module):
    """
    Fully Convolutional Network for 2D (2D convolutions with residual blocks).
    Resolution-dependent.
    """

    def __init__(self, in_channels=1, width=64, n_blocks=6):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([self._make_block(width) for _ in range(n_blocks)])
        self.proj = nn.Conv2d(width, 1, kernel_size=3, padding=1)

    def _make_block(self, width):
        return nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        """
        x : (batch, s1, s2)
        returns : (batch, s1, s2)
        """
        x = x.unsqueeze(1)  # (batch, 1, s1, s2)
        x = F.relu(self.lift(x))
        for block in self.blocks:
            x = F.relu(x + block(x))
        x = self.proj(x)
        return x.squeeze(1)


class PCANN2d(nn.Module):
    """
    PCA Neural Network operator for 2D problems.
    Flattens 2D fields to 1D, applies PCA + MLP, reshapes back.
    """

    def __init__(self, n_components=128, hidden_dim=256, n_layers=4):
        super().__init__()
        self.n_components = n_components
        self.spatial_shape = None

        self.register_buffer("input_mean", torch.zeros(1))
        self.register_buffer("output_mean", torch.zeros(1))
        self.register_buffer("input_basis", torch.zeros(1))
        self.register_buffer("output_basis", torch.zeros(1))

        layers = [nn.Linear(n_components, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, n_components))
        self.mlp = nn.Sequential(*layers)

    def fit_pca(self, train_inputs, train_outputs):
        """
        Compute PCA bases from training data.
        Inputs/outputs are 2D fields that get flattened.
        """
        N = train_inputs.shape[0]
        self.spatial_shape = train_inputs.shape[1:]

        inp_flat = train_inputs.reshape(N, -1)
        out_flat = train_outputs.reshape(N, -1)

        self.input_mean = inp_flat.mean(dim=0, keepdim=True)
        self.output_mean = out_flat.mean(dim=0, keepdim=True)

        U_in, _, _ = torch.linalg.svd((inp_flat - self.input_mean).T, full_matrices=False)
        U_out, _, _ = torch.linalg.svd((out_flat - self.output_mean).T, full_matrices=False)

        n_comp = min(self.n_components, U_in.shape[1], U_out.shape[1])
        if n_comp < self.n_components:
            self.n_components = n_comp
            self.mlp[0] = torch.nn.Linear(n_comp, self.mlp[0].out_features)
            self.mlp[-1] = torch.nn.Linear(self.mlp[-1].in_features, n_comp)

        self.input_basis = U_in[:, :n_comp]
        self.output_basis = U_out[:, :n_comp]

    def forward(self, x):
        """
        x : (batch, s1, s2)
        returns : (batch, s1, s2)
        """
        shape = x.shape
        x_flat = x.reshape(x.shape[0], -1)

        z = (x_flat - self.input_mean) @ self.input_basis
        z = self.mlp(z)
        out = z @ self.output_basis.T + self.output_mean

        return out.reshape(shape)
