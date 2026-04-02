"""
Evaluation metrics for neural operator experiments.
"""

import torch


def relative_l2_error(pred, target):
    """
    Relative L2 error (per-sample, then averaged).

    ||pred - target||_2 / ||target||_2

    Works for both 1D (N, s) and 2D (N, s1, s2) tensors.

    Returns
    -------
    float - mean relative L2 error over the batch
    """
    diff_norm = torch.norm(pred.reshape(pred.shape[0], -1) - target.reshape(target.shape[0], -1), p=2, dim=-1)
    target_norm = torch.norm(target.reshape(target.shape[0], -1), p=2, dim=-1)
    return (diff_norm / target_norm).mean().item()


class LpLoss:
    """
    Relative Lp loss for training neural operators.
    Computes: mean over batch of ||pred - target||_p / ||target||_p
    """

    def __init__(self, p=2, reduction="mean"):
        self.p = p
        self.reduction = reduction

    def __call__(self, pred, target):
        diff_norm = torch.norm(
            pred.reshape(pred.shape[0], -1) - target.reshape(target.shape[0], -1),
            p=self.p,
            dim=-1,
        )
        target_norm = torch.norm(
            target.reshape(target.shape[0], -1), p=self.p, dim=-1
        )
        loss = diff_norm / target_norm

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
