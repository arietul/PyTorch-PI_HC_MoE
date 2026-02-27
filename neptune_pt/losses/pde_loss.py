"""
PDE residual loss (physics loss).
PyTorch equivalent of the JAX/Equinox PDELoss.
"""
import torch
import torch.nn as nn

from .mse import MSE
from ..geometry import Function


class PDELoss(nn.Module):
    """Measures how well the predicted solution satisfies the governing PDE.

    Computes ||lhs(u) - rhs||_F per sample, then averages over the batch.
    """

    def __init__(self, pde) -> None:
        super().__init__()
        self.pde = pde
        self.mse = MSE(normalize=False, square_root=True)

    def single_pde(self,
                   predicted: Function,
                   pde_param: Function) -> torch.Tensor:
        """PDE residual norm for a single sample."""
        out = self.pde.compute_pde_residual_terms(predicted, pde_param)
        if isinstance(out, tuple):          # (terms_dict, rhs)
            lhs_dict, rhs = out
            lhs, _ = self.pde.compute_pde_residual(out)
        else:                               # just terms dict
            lhs, rhs = self.pde.compute_pde_residual(out)

        return torch.linalg.vector_norm((lhs - rhs).reshape(-1))

    def forward(self,
                predicted_batch: Function,
                pde_param_batch: Function) -> torch.Tensor:
        """Average PDE residual over the batch.

        Both arguments are assumed to have a leading batch dimension.
        """
        B = predicted_batch.image.shape[0]
        losses = []
        for i in range(B):
            pred_i = Function(
                predicted_batch.domain,
                predicted_batch.image[i],
            )
            pp_i   = Function(
                pde_param_batch.domain,
                pde_param_batch.image[i],
            )
            losses.append(self.single_pde(pred_i, pp_i))

        return torch.stack(losses).mean()
