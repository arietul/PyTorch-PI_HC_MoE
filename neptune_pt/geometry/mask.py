"""
Random domain sampling masks for constraint enforcement.
PyTorch equivalent of the JAX mask module.
"""
from __future__ import annotations
import torch
from dataclasses import dataclass
from typing import Optional

from .function import Function
from .grid import DenseGrid


@dataclass
class Mask:
    mask: torch.Tensor   # Boolean tensor of domain shape
    mask_size: int       # Number of True entries


def generate_single_mask(o: Function,
                         mask_size: int,
                         generator: Optional[torch.Generator] = None) -> Mask:
    """Generate a random boolean mask sampling ``mask_size`` points from ``o``."""
    flat_size = o.image[..., 0].numel()
    perm = torch.randperm(flat_size, generator=generator, device=o.image.device)
    mask_flat = torch.zeros(flat_size, dtype=torch.bool, device=o.image.device)
    actual_size = min(mask_size, flat_size)
    mask_flat[perm[:actual_size]] = True
    shape = o.image.shape[:-1]
    mask = mask_flat.reshape(shape)
    return Mask(mask=mask, mask_size=actual_size)


def apply_mask(o: Function, mask: Mask) -> torch.Tensor:
    """Return the image values at masked positions, shape (mask_size, n_channels)."""
    # o.image: (..., n_channels)
    flat_image = o.image.reshape(-1, o.image.shape[-1])
    flat_mask = mask.mask.reshape(-1)
    return flat_image[flat_mask]
