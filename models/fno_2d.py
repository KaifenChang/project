"""
Fourier Neural Operator for 2D problems (e.g., Darcy Flow).

Architecture identical to FNO-1D but with 2D Fourier layers:
    1. Lift input a(x) to higher dimension: v0(x) = P(a(x))
    2. Apply T Fourier layers:
       v_{t+1}(x) = σ(W v_t(x) + F^{-1}(R · F(v_t))(x))
    3. Project back: u(x) = Q(v_T(x))

For 2D, rfft2 produces an asymmetric frequency grid:
    - dim 0: full spectrum [0, ..., s1-1]
    - dim 1: half spectrum [0, ..., s2//2]
Low-frequency modes live in the "corners" of dim 0 combined with
the low end of dim 1, requiring two weight tensors.

Paper hyperparameters for Darcy Flow:
    modes = 12 (k_max per dimension)
    width = 32 (d_v)

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """
    2D Fourier layer: learns weights R in Fourier space for two "corners"
    of the frequency domain (positive and negative frequencies in dim 0,
    positive only in dim 1 due to rfft2).
    """

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        # Two weight tensors for the two frequency corners
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input, weights):
        """(batch, in_ch, x, y) × (in_ch, out_ch, x, y) -> (batch, out_ch, x, y)"""
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        s1, s2 = x.shape[-2], x.shape[-1]

        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batchsize, self.out_channels, s1, s2 // 2 + 1,
            dtype=torch.cfloat, device=x.device,
        )

        # Corner 1: k1 ∈ [0, modes1), k2 ∈ [0, modes2)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1
        )
        # Corner 2: k1 ∈ [-modes1, 0), k2 ∈ [0, modes2)
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2
        )

        return torch.fft.irfft2(out_ft, s=(s1, s2))


class FNO2d(nn.Module):
    """
    Fourier Neural Operator for 2D problems.

    Paper hyperparameters for Darcy Flow:
        modes = 12 (k_max per dimension)
        width = 32 (d_v)
        4 Fourier layers
        ReLU activation
    """

    def __init__(self, modes1=12, modes2=12, width=32, in_channels=1, out_channels=1, n_layers=4):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers

        # P: lift input (+ 2 grid coordinates) to width
        self.fc0 = nn.Linear(in_channels + 2, self.width)

        self.spectral_convs = nn.ModuleList([
            SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
            for _ in range(n_layers)
        ])
        self.linear_convs = nn.ModuleList([
            nn.Conv2d(self.width, self.width, 1)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([
            nn.BatchNorm2d(self.width)
            for _ in range(n_layers)
        ])

        # Q: project width -> output
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor of shape (batch, s1, s2) or (batch, s1, s2, in_channels)

        Returns
        -------
        Tensor of shape (batch, s1, s2)
        """
        if x.dim() == 3:
            x = x.unsqueeze(-1)  # (batch, s1, s2, 1)

        grid = self._get_grid(x.shape, x.device)
        x = torch.cat([x, grid], dim=-1)  # (batch, s1, s2, in_channels + 2)

        # Lift
        x = self.fc0(x)                    # (batch, s1, s2, width)
        x = x.permute(0, 3, 1, 2)          # (batch, width, s1, s2)

        # Fourier layers
        for i in range(self.n_layers):
            x1 = self.spectral_convs[i](x)
            x2 = self.linear_convs[i](x)
            x = self.norms[i](x1 + x2)
            if i < self.n_layers - 1:
                x = F.relu(x)

        # Project
        x = x.permute(0, 2, 3, 1)          # (batch, s1, s2, width)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)                    # (batch, s1, s2, 1)

        return x.squeeze(-1)

    def _get_grid(self, shape, device):
        """Generate 2D normalized grid coordinates ∈ [0, 1]."""
        batchsize, s1, s2 = shape[0], shape[1], shape[2]

        grid_x = torch.linspace(0, 1, s1, device=device)
        grid_y = torch.linspace(0, 1, s2, device=device)
        grid_x, grid_y = torch.meshgrid(grid_x, grid_y, indexing="ij")

        grid = torch.stack([grid_x, grid_y], dim=-1)  # (s1, s2, 2)
        grid = grid.unsqueeze(0).expand(batchsize, -1, -1, -1)

        return grid
