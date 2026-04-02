"""
Generate data for the 2D Darcy Flow equation.

Equation:
    -∇·(a(x)∇u(x)) = f(x),   x ∈ (0,1)²
    u(x) = 0,                  x ∈ ∂(0,1)²   (Dirichlet BC)

Diffusion coefficient:
    a ~ ψ#N(0, (-Δ + 9I)^{-2})   (Neumann BC on Laplacian)
    ψ(t) = 12 if t > 0, else 3   (piecewise constant)

Forcing:
    f(x) = 1

Solver: second-order finite difference on 421×421 grid.

Reference: Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021
"""

import math
import numpy as np
import torch
import os
from tqdm import tqdm
from scipy import sparse
from scipy.sparse.linalg import spsolve


def sample_gaussian_random_field_2d(N, s, alpha=2, tau=3, device="cpu"):
    """
    Sample N functions from a 2D GRF on [0,1)² using periodic BC (FFT).

    Matches the original FNO authors' implementation:
        sigma = tau^{(2*alpha - dim)/2}
        sqrt_eig = s² * sqrt(2) * sigma * ((4π²|k|² + τ²)^{-α/2})

    Parameters
    ----------
    N : int - number of samples
    s : int - grid resolution (s × s)
    alpha : float - regularity (paper uses 2)
    tau : float - inverse length scale (paper: τ²=9, so τ=3)
    """
    sigma = tau ** (0.5 * (2 * alpha - 2))  # dim=2

    # Integer frequency indices matching FFT convention (handles both even/odd s)
    k1 = torch.fft.fftfreq(s, d=1.0 / s, device=device)
    k2 = torch.fft.fftfreq(s, d=1.0 / s, device=device)

    k1_grid, k2_grid = torch.meshgrid(k1, k2, indexing="ij")
    k_sq = k1_grid ** 2 + k2_grid ** 2

    sqrt_eig = (
        s**2 * math.sqrt(2.0) * sigma
        * (4.0 * math.pi**2 * k_sq + tau**2) ** (-alpha / 2.0)
    )
    sqrt_eig[0, 0] = 0.0

    xi = torch.randn(N, s, s, 2, device=device)
    xi[..., 0] *= sqrt_eig
    xi[..., 1] *= sqrt_eig

    u = torch.fft.ifft2(torch.view_as_complex(xi)).real

    return u


def apply_psi(field):
    """
    Apply the pointwise map ψ: positive → 12, negative → 3.
    This creates the binary diffusion coefficient for Darcy Flow.
    """
    return torch.where(field > 0, 12.0, 3.0)


def solve_darcy_fd(a_np, f_val=1.0):
    """
    Solve -∇·(a(x)∇u(x)) = f on (0,1)² with u=0 on boundary,
    using second-order finite differences.

    Uses the variable-coefficient 5-point stencil:
        -1/h² [a_{i+½,j}(u_{i+1,j} - u_{i,j}) - a_{i-½,j}(u_{i,j} - u_{i-1,j})
             + a_{i,j+½}(u_{i,j+1} - u_{i,j}) - a_{i,j-½}(u_{i,j} - u_{i,j-1})] = f

    Parameters
    ----------
    a_np : ndarray of shape (s, s) - diffusion coefficient
    f_val : float - constant forcing

    Returns
    -------
    u : ndarray of shape (s, s) - solution (zero on boundary)
    """
    s = a_np.shape[0]
    h = 1.0 / (s - 1)
    h2 = h * h

    n_interior = (s - 2) ** 2

    def idx(i, j):
        return (i - 1) * (s - 2) + (j - 1)

    # Harmonic mean for interface coefficients (more stable for discontinuous a)
    # a_{i+1/2,j} = 2 * a_{i,j} * a_{i+1,j} / (a_{i,j} + a_{i+1,j})
    # For simplicity, use arithmetic mean as in the original paper's FD scheme
    rows, cols, vals = [], [], []
    rhs = np.full(n_interior, f_val)

    for i in range(1, s - 1):
        for j in range(1, s - 1):
            row = idx(i, j)

            a_ip = 0.5 * (a_np[i, j] + a_np[i + 1, j])  # a_{i+1/2, j}
            a_im = 0.5 * (a_np[i, j] + a_np[i - 1, j])  # a_{i-1/2, j}
            a_jp = 0.5 * (a_np[i, j] + a_np[i, j + 1])  # a_{i, j+1/2}
            a_jm = 0.5 * (a_np[i, j] + a_np[i, j - 1])  # a_{i, j-1/2}

            center = (a_ip + a_im + a_jp + a_jm) / h2

            rows.append(row); cols.append(row); vals.append(center)

            if i + 1 <= s - 2:
                rows.append(row); cols.append(idx(i + 1, j)); vals.append(-a_ip / h2)
            if i - 1 >= 1:
                rows.append(row); cols.append(idx(i - 1, j)); vals.append(-a_im / h2)
            if j + 1 <= s - 2:
                rows.append(row); cols.append(idx(i, j + 1)); vals.append(-a_jp / h2)
            if j - 1 >= 1:
                rows.append(row); cols.append(idx(i, j - 1)); vals.append(-a_jm / h2)

    A = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(n_interior, n_interior)
    )
    u_interior = spsolve(A, rhs)

    u = np.zeros((s, s))
    u[1:-1, 1:-1] = u_interior.reshape(s - 2, s - 2)

    return u


def generate_darcy_data(
    n_samples=1200,
    s=421,
    alpha=2,
    tau=3,
    seed=0,
    save_dir=None,
):
    """
    Generate Darcy Flow dataset.

    Parameters
    ----------
    n_samples : int - total samples (1000 train + 200 test)
    s : int - grid resolution (paper uses 421)
    alpha : float - GRF regularity
    tau : float - GRF inverse length scale
    seed : int - random seed
    save_dir : str - directory to save data
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Generating {n_samples} Darcy Flow samples at resolution {s}×{s}...")
    print(f"  GRF: alpha={alpha}, tau={tau}")
    print(f"  Solver: second-order FD, Dirichlet BC")

    # Sample GRF and apply ψ to get diffusion coefficients
    grf = sample_gaussian_random_field_2d(n_samples, s)
    a_all = apply_psi(grf)  # (n_samples, s, s), values in {3, 12}

    u_all = torch.zeros(n_samples, s, s)

    for i in tqdm(range(n_samples), desc="Solving Darcy Flow"):
        a_np = a_all[i].numpy()
        u_np = solve_darcy_fd(a_np, f_val=1.0)
        u_all[i] = torch.from_numpy(u_np).float()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"darcy_N{n_samples}_s{s}.pt")
        torch.save({"a": a_all, "u": u_all}, path)
        print(f"Saved to {path}")

    return a_all, u_all


if __name__ == "__main__":
    save_dir = os.path.join(os.path.dirname(__file__), "generated")
    generate_darcy_data(
        n_samples=1200,
        s=421,
        seed=0,
        save_dir=save_dir,
    )
