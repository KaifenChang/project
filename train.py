"""
Training script for Burgers' equation experiments.

Reproduces the setup from:
    Li et al., "Fourier Neural Operator for Parametric PDEs", ICLR 2021

Training details (from paper Section 5):
    - N = 1000 training, 200 testing
    - Adam optimizer, 500 epochs
    - Initial LR = 0.001, halved every 100 epochs (StepLR)
    - Relative L2 error metric
    - FNO: k_max = 16, d_v = 64, 4 Fourier layers

Usage:
    python train.py --model fno --resolution 1024
    python train.py --model nn --resolution 1024
    python train.py --model fcn --resolution 1024
    python train.py --model pcann --resolution 1024
    python train.py --model all --resolution 1024   # train all models
"""

import argparse
import os
import time
import json

import torch
import torch.nn as nn
from tqdm import tqdm

from models.fno_1d import FNO1d
from models.baselines import PointwiseNN, FCN, PCANN
from utils.data_utils import get_dataloaders, BurgersDataset
from utils.metrics import LpLoss, relative_l2_error
from utils.device import get_device


def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for u0, u1 in train_loader:
        u0, u1 = u0.to(device), u1.to(device)

        optimizer.zero_grad()
        pred = model(u0)
        loss = loss_fn(pred, u1)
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

    for u0, u1 in test_loader:
        u0, u1 = u0.to(device), u1.to(device)
        pred = model(u0)

        batch_size = u0.shape[0]
        total_error += relative_l2_error(pred, u1) * batch_size
        n_samples += batch_size

    return total_error / n_samples


def build_model(model_name, resolution, train_loader=None, device="cpu"):
    """Build and return the specified model."""
    if model_name == "fno":
        return FNO1d(modes=16, width=64, in_channels=1, out_channels=1, n_layers=4)
    elif model_name == "nn":
        return PointwiseNN(hidden_dim=256, n_layers=4)
    elif model_name == "fcn":
        return FCN(in_channels=1, width=64, n_blocks=6)
    elif model_name == "pcann":
        model = PCANN(n_components=128, hidden_dim=256, n_layers=4)
        if train_loader is not None:
            all_u0, all_u1 = [], []
            for u0, u1 in train_loader:
                all_u0.append(u0)
                all_u1.append(u1)
            all_u0 = torch.cat(all_u0, dim=0)
            all_u1 = torch.cat(all_u1, dim=0)
            model.fit_pca(all_u0, all_u1)
        return model
    else:
        raise ValueError(f"Unknown model: {model_name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model_name,
    data_path,
    resolution=1024,
    s_full=8192,
    n_train=1000,
    n_test=200,
    batch_size=20,
    epochs=500,
    lr=1e-3,
    step_size=100,
    gamma=0.5,
    save_dir="checkpoints",
    device=None,
):
    """
    Full training loop for a single model.

    Returns dict with training history and final test error.
    """
    if device is None:
        device = get_device()

    print(f"\n{'='*60}")
    print(f"Training {model_name.upper()} | resolution={resolution}")
    print(f"Device: {device}")
    print(f"{'='*60}")

    train_loader, test_loader = get_dataloaders(
        data_path,
        n_train=n_train,
        n_test=n_test,
        resolution=resolution,
        s_full=s_full,
        batch_size=batch_size,
    )

    model = build_model(model_name, resolution, train_loader, device)
    model = model.to(device)

    n_params = count_parameters(model)
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=step_size, gamma=gamma
    )
    loss_fn = LpLoss(p=2)

    history = {
        "train_loss": [],
        "test_error": [],
        "epoch_times": [],
    }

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
                os.path.join(save_dir, f"{model_name}_s{resolution}_best.pt"),
            )

        pbar.set_postfix(
            loss=f"{train_loss:.4f}",
            err=f"{test_error:.4f}",
            best=f"{best_error:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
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
    with open(os.path.join(save_dir, f"{model_name}_s{resolution}_results.json"), "w") as f:
        json.dump(
            {k: v for k, v in results.items() if k != "history"},
            f,
            indent=2,
        )

    return results, model


def main():
    parser = argparse.ArgumentParser(description="Train models for Burgers' equation")
    parser.add_argument(
        "--model",
        type=str,
        default="fno",
        choices=["fno", "nn", "fcn", "pcann", "all"],
        help="Model to train",
    )
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--s_full", type=int, default=8192)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--n_train", type=int, default=1000)
    parser.add_argument("--n_test", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--step_size", type=int, default=100)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    if args.data_path is None:
        args.data_path = os.path.join(
            "data", "generated", f"burgers_nu0.1_N1200_s{args.s_full}.pt"
        )

    if not os.path.exists(args.data_path):
        print(f"Data not found at {args.data_path}")
        print("Generating data first...")
        from data.generate_burgers import generate_burgers_data

        generate_burgers_data(
            n_samples=args.n_train + args.n_test,
            s_full=args.s_full,
            save_dir=os.path.join("data", "generated"),
        )

    models_to_train = (
        ["fno", "nn", "fcn", "pcann"] if args.model == "all" else [args.model]
    )

    all_results = {}
    for model_name in models_to_train:
        results, _ = train_model(
            model_name=model_name,
            data_path=args.data_path,
            resolution=args.resolution,
            s_full=args.s_full,
            n_train=args.n_train,
            n_test=args.n_test,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            step_size=args.step_size,
            gamma=args.gamma,
            save_dir=args.save_dir,
        )
        all_results[model_name] = results

    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("Summary of Results")
        print(f"{'='*60}")
        print(f"{'Model':<10} {'Params':>10} {'Best Error':>12} {'Final Error':>12}")
        print("-" * 46)
        for name, res in all_results.items():
            print(
                f"{name.upper():<10} {res['n_params']:>10,} "
                f"{res['best_test_error']:>12.4f} {res['final_test_error']:>12.4f}"
            )


if __name__ == "__main__":
    main()
