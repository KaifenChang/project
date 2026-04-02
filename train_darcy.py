"""
Training script for 2D Darcy Flow experiments.

Reproduces the Darcy Flow setup from:
    Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021

Training details (from paper Section 5):
    - N = 1000 training, 200 testing
    - Adam optimizer, 500 epochs
    - Initial LR = 0.001, halved every 100 epochs (StepLR)
    - Relative L2 error metric
    - FNO: k_max = 12, d_v = 32, 4 Fourier layers

Usage:
    python train_darcy.py --model fno --resolution 85
    python train_darcy.py --model all --resolution 85
"""

import argparse
import os
import time
import json

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.fno_2d import FNO2d
from models.baselines_2d import PointwiseNN2d, FCN2d, PCANN2d
from utils.metrics import LpLoss, relative_l2_error
from utils.device import get_device


# -----------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------
class DarcyDataset(Dataset):
    """
    Dataset for 2D Darcy Flow.
    Maps diffusion coefficient a(x) -> solution u(x).
    Supports subsampling from full resolution (421×421).
    """

    def __init__(self, a, u, subsample=1):
        self.a = a[:, ::subsample, ::subsample]
        self.u = u[:, ::subsample, ::subsample]
        self.resolution = self.a.shape[1]

    def __len__(self):
        return self.a.shape[0]

    def __getitem__(self, idx):
        return self.a[idx], self.u[idx]


def get_darcy_dataloaders(
    data_path,
    n_train=1000,
    n_test=200,
    resolution=85,
    s_full=421,
    batch_size=20,
    num_workers=0,
):
    data = torch.load(data_path, weights_only=True)
    a = data["a"].float()
    u = data["u"].float()

    assert a.shape[0] >= n_train + n_test

    subsample = (s_full - 1) // (resolution - 1)

    train_ds = DarcyDataset(a[:n_train], u[:n_train], subsample=subsample)
    test_ds = DarcyDataset(a[n_train:n_train + n_test], u[n_train:n_train + n_test], subsample=subsample)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------
def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for a, u in train_loader:
        a, u = a.to(device), u.to(device)
        optimizer.zero_grad()
        pred = model(a)
        loss = loss_fn(pred, u)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, test_loader, device):
    model.eval()
    total_error = 0.0
    n_samples = 0

    for a, u in test_loader:
        a, u = a.to(device), u.to(device)
        pred = model(a)
        bs = a.shape[0]
        total_error += relative_l2_error(pred, u) * bs
        n_samples += bs

    return total_error / n_samples


def build_darcy_model(model_name, train_loader=None):
    if model_name == "fno":
        return FNO2d(modes1=12, modes2=12, width=32, in_channels=1, out_channels=1, n_layers=4)
    elif model_name == "nn":
        return PointwiseNN2d(hidden_dim=256, n_layers=4)
    elif model_name == "fcn":
        return FCN2d(in_channels=1, width=64, n_blocks=6)
    elif model_name == "pcann":
        model = PCANN2d(n_components=128, hidden_dim=256, n_layers=4)
        if train_loader is not None:
            all_a, all_u = [], []
            for a, u in train_loader:
                all_a.append(a)
                all_u.append(u)
            all_a = torch.cat(all_a, dim=0)
            all_u = torch.cat(all_u, dim=0)
            model.fit_pca(all_a, all_u)
        return model
    else:
        raise ValueError(f"Unknown model: {model_name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_darcy_model(
    model_name,
    data_path,
    resolution=85,
    s_full=421,
    n_train=1000,
    n_test=200,
    batch_size=20,
    epochs=500,
    lr=1e-3,
    step_size=100,
    gamma=0.5,
    save_dir="checkpoints_darcy",
    device=None,
):
    if device is None:
        device = get_device()

    print(f"\n{'='*60}")
    print(f"Training {model_name.upper()} (Darcy Flow) | resolution={resolution}×{resolution}")
    print(f"Device: {device}")
    print(f"{'='*60}")

    train_loader, test_loader = get_darcy_dataloaders(
        data_path, n_train=n_train, n_test=n_test,
        resolution=resolution, s_full=s_full, batch_size=batch_size,
    )

    model = build_darcy_model(model_name, train_loader)
    model = model.to(device)

    n_params = count_parameters(model)
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    loss_fn = LpLoss(p=2)

    history = {"train_loss": [], "test_error": [], "epoch_times": []}
    best_error = float("inf")

    pbar = tqdm(range(1, epochs + 1), desc=f"{model_name.upper()}")
    for epoch in pbar:
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        test_error = evaluate(model, test_loader, device)
        scheduler.step()

        epoch_time = time.time() - t0
        history["train_loss"].append(train_loss)
        history["test_error"].append(test_error)
        history["epoch_times"].append(epoch_time)

        if test_error < best_error:
            best_error = test_error
            os.makedirs(save_dir, exist_ok=True)
            torch.save(
                model.state_dict(),
                os.path.join(save_dir, f"{model_name}_darcy_s{resolution}_best.pt"),
            )

        pbar.set_postfix(
            loss=f"{train_loss:.4f}", err=f"{test_error:.4f}",
            best=f"{best_error:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )

    print(f"\n{model_name.upper()} final test error: {test_error:.4f}")
    print(f"{model_name.upper()} best test error:  {best_error:.4f}")
    print(f"Avg epoch time: {sum(history['epoch_times'])/len(history['epoch_times']):.2f}s")

    results = {
        "model": model_name,
        "resolution": resolution,
        "n_params": n_params,
        "best_test_error": best_error,
        "final_test_error": test_error,
        "history": history,
    }

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f"{model_name}_darcy_s{resolution}_results.json"), "w") as f:
        json.dump({k: v for k, v in results.items() if k != "history"}, f, indent=2)

    return results, model


def main():
    parser = argparse.ArgumentParser(description="Train models for Darcy Flow")
    parser.add_argument("--model", type=str, default="fno", choices=["fno", "nn", "fcn", "pcann", "all"])
    parser.add_argument("--resolution", type=int, default=85)
    parser.add_argument("--s_full", type=int, default=421)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--n_train", type=int, default=1000)
    parser.add_argument("--n_test", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--step_size", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--save_dir", type=str, default="checkpoints_darcy")
    args = parser.parse_args()

    if args.data_path is None:
        args.data_path = os.path.join("data", "generated", f"darcy_N1200_s{args.s_full}.pt")

    if not os.path.exists(args.data_path):
        print(f"Data not found at {args.data_path}")
        print("Generating data first...")
        from data.generate_darcy import generate_darcy_data
        generate_darcy_data(n_samples=1200, s=args.s_full, save_dir=os.path.join("data", "generated"))

    models_to_train = ["fno", "nn", "fcn", "pcann"] if args.model == "all" else [args.model]

    all_results = {}
    for model_name in models_to_train:
        results, _ = train_darcy_model(
            model_name=model_name, data_path=args.data_path,
            resolution=args.resolution, s_full=args.s_full,
            n_train=args.n_train, n_test=args.n_test,
            batch_size=args.batch_size, epochs=args.epochs,
            lr=args.lr, step_size=args.step_size, gamma=args.gamma,
            save_dir=args.save_dir,
        )
        all_results[model_name] = results

    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("Summary of Results (Darcy Flow)")
        print(f"{'='*60}")
        print(f"{'Model':<10} {'Params':>10} {'Best Error':>12} {'Final Error':>12}")
        print("-" * 46)
        for name, res in all_results.items():
            print(f"{name.upper():<10} {res['n_params']:>10,} {res['best_test_error']:>12.4f} {res['final_test_error']:>12.4f}")


if __name__ == "__main__":
    main()
