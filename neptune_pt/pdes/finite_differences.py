"""
Finite-difference operators for computing spatial and temporal derivatives.
PyTorch equivalent of the JAX finite_differences module.

All functions operate on tensors of shape (..., n_channels) where the
differentiation axis is given by ``axis``.
"""
import torch


def fdm_first_order_derivative(u: torch.Tensor,
                                domain: torch.Tensor,
                                axis: int) -> torch.Tensor:
    """First-order FDM derivative using central differences in the interior
    and forward/backward differences at the boundaries.

    Args:
        u:      Field values, shape (nt, nx[, ny], n_channels).
        domain: Grid coordinates,  shape (nt, nx[, ny], ndim).
        axis:   Axis along which to differentiate (0=t, 1=x, ...).

    Returns:
        Derivative tensor with the same shape as ``u``.
    """
    size = u.shape[axis]
    assert size >= 3, "Need at least 3 points for FDM."

    # Slice helpers
    def _sl(start, stop):
        idx = [slice(None)] * u.ndim
        idx[axis] = slice(start, stop)
        return tuple(idx)

    # Interior: central differences
    df_interior = central_fdm(u[_sl(1, -1)], domain[_sl(1, -1)], axis)

    # Lower boundary: forward difference (2-point stencil)
    df_lower = forward_fdm(u[_sl(0, 2)], domain[_sl(0, 2)], axis)

    # Upper boundary: backward difference (2-point stencil)
    df_upper = backward_fdm(u[_sl(-2, None)], domain[_sl(-2, None)], axis)

    return torch.cat([df_lower, df_interior, df_upper], dim=axis)


def central_fdm(image: torch.Tensor,
                domain: torch.Tensor,
                axis: int) -> torch.Tensor:
    """(1 / dx) * (f(x + dx) - f(x - dx)), applied to interior points."""
    def _sl(start, stop):
        idx = [slice(None)] * image.ndim
        idx[axis] = slice(start, stop)
        return tuple(idx)

    # domain[..., axis] gives the coordinate values along the axis
    coord = domain[..., axis].unsqueeze(-1)  # (..., 1)
    lower_x = coord[_sl(0, -2)]
    upper_x = coord[_sl(2, None)]
    dx = upper_x - lower_x                   # 2 * grid_spacing

    f_lower = image[_sl(0, -2)]
    f_upper = image[_sl(2, None)]
    return (f_upper - f_lower) / dx


def forward_fdm(image: torch.Tensor,
                domain: torch.Tensor,
                axis: int) -> torch.Tensor:
    """Forward difference: (f(x+dx) - f(x)) / dx."""
    def _sl(start, stop):
        idx = [slice(None)] * image.ndim
        idx[axis] = slice(start, stop)
        return tuple(idx)

    coord = domain[..., axis].unsqueeze(-1)
    x      = coord[_sl(0, -1)]
    x_up   = coord[_sl(1, None)]
    dx     = x_up - x

    f      = image[_sl(0, -1)]
    f_up   = image[_sl(1, None)]
    return (f_up - f) / dx


def backward_fdm(image: torch.Tensor,
                 domain: torch.Tensor,
                 axis: int) -> torch.Tensor:
    """Backward difference: (f(x) - f(x-dx)) / dx."""
    def _sl(start, stop):
        idx = [slice(None)] * image.ndim
        idx[axis] = slice(start, stop)
        return tuple(idx)

    coord = domain[..., axis].unsqueeze(-1)
    x      = coord[_sl(1, None)]
    x_low  = coord[_sl(0, -1)]
    dx     = x - x_low

    f      = image[_sl(1, None)]
    f_low  = image[_sl(0, -1)]
    return (f - f_low) / dx
