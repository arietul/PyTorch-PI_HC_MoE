"""
Initial-condition mollifier module.
PyTorch equivalent of the JAX/Equinox ICMollifier.

The mollifier enforces the initial condition by either:
  - Multiplying the prediction by t / t_max  (when ic is None)
  - Adding the IC directly                   (when ic is provided)

Optionally subtracts the spatial mean to enforce zero-mean vorticity
conservation in 2-D / 3-D problems.
"""
import torch
import torch.nn as nn


class ICMollifier(nn.Module):
    """Smoothly enforce initial conditions on the model output."""

    def __init__(self, scaling: float, subtract_mean: bool) -> None:
        super().__init__()
        self.scaling       = scaling
        self.subtract_mean = subtract_mean

    def forward(self,
                u: torch.Tensor,
                t: torch.Tensor = None,
                ic: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            u:  Predicted solution, shape (..., n_channels).
            t:  Time coordinates, shape (nt, ...).  Used when ic is None.
            ic: Initial condition image.  When provided, added to u.

        Returns:
            Mollified solution with same shape as u.
        """
        if self.scaling is None:
            return u

        if ic is None:
            # Temporal scaling: u *= scaling * t / t_max
            u = u * (self.scaling * t / t[-1:])
        else:
            u = u + ic

        # Mean subtraction
        if self.subtract_mean:
            if u.ndim == 3:          # (nt, nx, n_ch)
                u = u - u.mean(dim=1, keepdim=True)
            elif u.ndim == 4:        # (nt, nx, ny, n_ch)
                u = u - u.mean(dim=(1, 2), keepdim=True)

        return u
