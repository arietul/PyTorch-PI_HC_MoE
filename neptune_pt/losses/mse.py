"""
Mean-squared (and relative L2) error loss.
PyTorch equivalent of the JAX/Equinox MSE module.
"""
import torch
import torch.nn as nn


class MSE(nn.Module):
    """Relative or absolute Frobenius-norm loss.

    Args:
        normalize:   If True, divide by the norm of the target (relative L2).
        ord:         Norm order (default: 2 = Frobenius).
        square_root: If True, return the norm; otherwise return norm².
    """

    def __init__(self,
                 normalize:   bool = True,
                 ord:         int  = 2,
                 square_root: bool = False) -> None:
        super().__init__()
        self.normalize   = normalize
        self.ord         = ord
        self.square_root = square_root

    def forward(self,
                pred: torch.Tensor,
                true: torch.Tensor) -> torch.Tensor:
        diff = (pred - true).reshape(-1)
        loss = torch.linalg.vector_norm(diff, ord=self.ord)

        if self.normalize:
            denom = torch.linalg.vector_norm(true.reshape(-1), ord=self.ord)
            loss  = loss / (denom + 1e-8)

        return loss if self.square_root else loss ** 2
