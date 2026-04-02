"""
Fourier Neural Operator for 1D problems (e.g., Burgers' equation).

Architecture (from paper Section 3-4):
    1. Lift input a(x) to higher dimension: v0(x) = P(a(x))
    2. Apply T iterative updates (Fourier layers):
       v_{t+1}(x) = σ(W v_t(x) + K(v_t)(x))
       where K is the Fourier integral operator
    3. Project back: u(x) = Q(v_T(x))

Fourier layer:
    K(v)(x) = F^{-1}(R · F(v))(x)
    where R is a learnable complex-valued weight tensor in Fourier space,
    truncated at k_max modes.

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """
    1D Fourier layer: performs spectral convolution by
    learning weights R in Fourier space.

    For each Fourier mode k (up to k_max):
        (R · F(v))_{k,l} = Σ_j R_{k,l,j} * (F(v))_{k,j}

    This is equivalent to a convolution with a kernel
    parameterized by its truncated Fourier series.
    """

    def __init__(self, in_channels, out_channels, modes):
        """
        Parameters
        ----------
        in_channels : int - d_v (width of hidden representation)
        out_channels : int - d_v
        modes : int - k_max, number of Fourier modes to keep
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def compl_mul1d(self, input, weights):
        """
        Complex multiplication: (batch, in_ch, x) × (in_ch, out_ch, x) -> (batch, out_ch, x)
        """
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor of shape (batch, in_channels, resolution)

        Returns
        -------
        Tensor of shape (batch, out_channels, resolution)
        """
        batchsize = x.shape[0]
        n = x.shape[-1]

        x_ft = torch.fft.rfft(x)

        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            n // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        out_ft[:, :, : self.modes] = self.compl_mul1d(
            x_ft[:, :, : self.modes], self.weights
        )

        return torch.fft.irfft(out_ft, n=n)


class FNO1d(nn.Module):
    """
    Fourier Neural Operator for 1D problems.

    Paper hyperparameters for Burgers:
        modes = 16 (k_max)
        width = 64 (d_v)
        4 Fourier layers
        ReLU activation
    """

    def __init__(self, modes=16, width=64, in_channels=1, out_channels=1, n_layers=4):
        super().__init__()
        self.modes = modes
        self.width = width
        self.n_layers = n_layers

        # P: lifting from input channels to d_v
        self.fc0 = nn.Linear(in_channels + 1, self.width)
        # +1 for the grid coordinate x ∈ [0, 1)

        # Fourier layers
        self.spectral_convs = nn.ModuleList(
            [SpectralConv1d(self.width, self.width, self.modes) for _ in range(n_layers)]
        )
        self.linear_convs = nn.ModuleList(
            [nn.Conv1d(self.width, self.width, 1) for _ in range(n_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.BatchNorm1d(self.width) for _ in range(n_layers)]
        )

        # Q: projection from d_v to output
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor of shape (batch, resolution)

        Returns
        -------
        Tensor of shape (batch, resolution)
        """
        # Add channel dim if needed: (batch, s) -> (batch, s, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        # Append spatial grid coordinate
        grid = self._get_grid(x.shape, x.device)
        x = torch.cat([x, grid], dim=-1)  # (batch, s, in_channels + 1)

        # Lift: P
        x = self.fc0(x)  # (batch, s, width)
        x = x.permute(0, 2, 1)  # (batch, width, s)

        # Fourier layers
        for i in range(self.n_layers):
            x1 = self.spectral_convs[i](x)
            x2 = self.linear_convs[i](x)
            x = self.norms[i](x1 + x2)
            if i < self.n_layers - 1:
                x = F.relu(x)

        # Project: Q
        x = x.permute(0, 2, 1)  # (batch, s, width)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # (batch, s, out_channels)

        return x.squeeze(-1)

    def _get_grid(self, shape, device):
        """Generate normalized spatial grid ∈ [0, 1)."""
        batchsize, size = shape[0], shape[1]
        grid = torch.linspace(0, 1, size + 1, device=device)[:-1]
        grid = grid.unsqueeze(0).unsqueeze(-1).repeat(batchsize, 1, 1)
        return grid
