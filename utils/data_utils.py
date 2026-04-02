"""
Data loading and preprocessing utilities for Burgers' equation experiments.
"""

import torch
from torch.utils.data import Dataset, DataLoader


class BurgersDataset(Dataset):
    """
    Dataset for 1D Burgers' equation.
    Maps initial condition u0 -> solution u(·, T).
    Supports subsampling to lower resolutions.
    """

    def __init__(self, u0, u1, subsample=1):
        """
        Parameters
        ----------
        u0 : Tensor of shape (N, s_full) - initial conditions
        u1 : Tensor of shape (N, s_full) - solutions at t=T
        subsample : int - subsampling factor (e.g., 8192/1024 = 8 for s=1024)
        """
        self.u0 = u0[:, ::subsample]
        self.u1 = u1[:, ::subsample]
        self.resolution = self.u0.shape[1]

    def __len__(self):
        return self.u0.shape[0]

    def __getitem__(self, idx):
        return self.u0[idx], self.u1[idx]


def get_dataloaders(
    data_path,
    n_train=1000,
    n_test=200,
    resolution=1024,
    s_full=8192,
    batch_size=20,
    num_workers=0,
):
    """
    Load generated data and create train/test DataLoaders.

    Parameters
    ----------
    data_path : str - path to .pt file
    n_train : int - number of training samples
    n_test : int - number of test samples
    resolution : int - target resolution (subsampled from s_full)
    s_full : int - original resolution of generated data
    batch_size : int
    num_workers : int
    """
    data = torch.load(data_path, weights_only=True)
    u0 = data["u0"].float()
    u1 = data["u1"].float()

    assert u0.shape[0] >= n_train + n_test, (
        f"Not enough samples: have {u0.shape[0]}, need {n_train + n_test}"
    )

    subsample = s_full // resolution

    train_dataset = BurgersDataset(u0[:n_train], u1[:n_train], subsample=subsample)
    test_dataset = BurgersDataset(
        u0[n_train : n_train + n_test],
        u1[n_train : n_train + n_test],
        subsample=subsample,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader
