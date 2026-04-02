"""
Generate data for the 1D Burgers' equation.

Equation:
    ∂_t u + ∂_x(u²/2) = ν ∂_xx u,   x ∈ (0,1), t ∈ (0,1]
    u(x, 0) = u0(x)                   (periodic BC)

Initial conditions sampled from a Gaussian Random Field:
    u0 ~ N(0, 625(-Δ + 25I)^{-2})    (periodic Laplacian)

Solver: split-step method
    1. Heat equation part solved exactly in Fourier space
    2. Nonlinear part advanced with forward Euler in Fourier space

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import math
import numpy as np
import torch
import os
from tqdm import tqdm


def sample_gaussian_random_field(N, s, alpha=2, tau=5, sigma=625**0.5, device="cpu"):
    """
    Sample N functions from the GRF N(0, sigma^2 * (-Δ + tau^2 I)^{-alpha})
    on [0, 1) with periodic boundary conditions.

    Uses full FFT approach (matching the original FNO authors' implementation)
    to ensure resolution-independent variance.

    Parameters
    ----------
    N : int - number of samples
    s : int - grid resolution
    alpha : float - regularity parameter (paper uses 2)
    tau : float - inverse length scale (paper uses sqrt(25)=5)
    sigma : float - amplitude (paper uses sqrt(625)=25)
    """
    # Wavenumbers: k = 0, 1, ..., s/2-1, -s/2, ..., -1
    k = torch.cat(
        [
            torch.arange(0, s // 2, device=device),
            torch.arange(-s // 2, 0, device=device),
        ]
    ).float()

    eigenvalues = (4.0 * math.pi**2 * k**2) + tau**2
    sqrt_eig = s * math.sqrt(2.0) * sigma * eigenvalues ** (-alpha / 2.0)
    sqrt_eig[0] = 0.0

    # Complex Gaussian noise, scale, IFFT, take real part
    xi = torch.randn(N, s, 2, device=device)
    xi[..., 0] *= sqrt_eig
    xi[..., 1] *= sqrt_eig

    u = torch.fft.ifft(torch.view_as_complex(xi)).real

    return u


def solve_burgers(u0, nu=0.1, T=1.0, nt=10000):
    """
    Solve 1D Burgers' equation with split-step method.

    Split-step:
        Step 1 (linear / heat): exact in Fourier space
            û(k, t+dt) = û(k, t) * exp(-ν (2πk)^2 dt)
        Step 2 (nonlinear): forward Euler in Fourier space
            û(k, t+dt) = û(k, t) - dt * (ik 2π) * FFT(u^2 / 2)

    Parameters
    ----------
    u0 : Tensor of shape (N, s)
    nu : float - viscosity (paper uses 0.1)
    T : float - final time
    nt : int - number of time steps
    """
    N, s = u0.shape
    dt = T / nt
    device = u0.device

    k = torch.arange(s // 2 + 1, device=device, dtype=torch.float)
    wavenumber = 2.0 * np.pi * k

    # Precompute the linear (heat) decay factor
    heat_decay = torch.exp(-nu * wavenumber ** 2 * dt)

    # Derivative operator in Fourier space
    deriv_op = 1j * wavenumber

    u = u0.clone()

    for _ in range(nt):
        u_hat = torch.fft.rfft(u)

        # Step 1: heat equation (linear part)
        u_hat = u_hat * heat_decay.unsqueeze(0)

        # Step 2: nonlinear part (forward Euler)
        u_phys = torch.fft.irfft(u_hat, n=s)
        nonlinear = 0.5 * u_phys ** 2
        nonlinear_hat = torch.fft.rfft(nonlinear)
        u_hat = u_hat - dt * deriv_op.unsqueeze(0) * nonlinear_hat

        u = torch.fft.irfft(u_hat, n=s)

    return u


def generate_burgers_data(
    n_samples=1200,
    s_full=8192,
    nu=0.1,
    T=1.0,
    nt=10000,
    seed=0,
    save_dir=None,
    batch_size=50,
):
    """
    Generate Burgers' equation dataset.

    The data is generated at resolution s_full=8192 and can be subsampled later.
    We generate on CPU to avoid GPU memory issues, then save.

    Parameters
    ----------
    n_samples : int - total samples (1000 train + 200 test)
    s_full : int - full resolution for generation
    nu : float - viscosity
    T : float - final time
    nt : int - number of time steps for solver
    seed : int - random seed
    save_dir : str - directory to save data
    batch_size : int - batch size for generation (memory management)
    """
    torch.manual_seed(seed)

    all_u0 = []
    all_u1 = []

    n_batches = (n_samples + batch_size - 1) // batch_size

    print(f"Generating {n_samples} Burgers' equation samples at resolution {s_full}...")
    print(f"  viscosity ν = {nu}, T = {T}, time steps = {nt}")

    for i in tqdm(range(n_batches), desc="Generating data"):
        bs = min(batch_size, n_samples - i * batch_size)

        u0 = sample_gaussian_random_field(bs, s_full)
        u1 = solve_burgers(u0, nu=nu, T=T, nt=nt)

        all_u0.append(u0)
        all_u1.append(u1)

    u0_full = torch.cat(all_u0, dim=0)  # (n_samples, s_full)
    u1_full = torch.cat(all_u1, dim=0)  # (n_samples, s_full)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"burgers_nu{nu}_N{n_samples}_s{s_full}.pt")
        torch.save({"u0": u0_full, "u1": u1_full, "nu": nu, "T": T}, path)
        print(f"Saved to {path}")

    return u0_full, u1_full


if __name__ == "__main__":
    save_dir = os.path.join(os.path.dirname(__file__), "generated")
    generate_burgers_data(
        n_samples=1200,
        s_full=8192,
        nu=0.1,
        T=1.0,
        nt=10000,
        seed=0,
        save_dir=save_dir,
    )
