"""
Mixture-of-Experts utilities: domain partitioning / unpartitioning.
PyTorch equivalent of the JAX/Equinox moe_utils module.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, List, Optional, Tuple

import torch


@dataclass(frozen=True)
class MoEConfig:
    """Configuration for the Mixture-of-Experts constraint layer.

    Attributes:
        split: Decomposition strategy.
            'spatialtemporal' – experts are assigned spatial/temporal sub-domains.
            'None'            – MoE disabled.
        num_experts: Number of experts per dimension, e.g. [1, 2, 2] for
                     1 temporal × 2×2 spatial experts.
    """
    split:       Literal['spatialtemporal', 'None'] = 'None'
    num_experts: Optional[List[int]] = None


def dimension_partition(array: torch.Tensor,
                        experts: Tuple[int, ...]) -> torch.Tensor:
    """Partition a domain tensor across N = prod(experts) expert sub-domains.

    Original: (nt, nx[, ny], d)
    Result:   (N,  nt//e0, nx//e1[, ny//e2], d)

    The split is done sequentially along axes 0, 1, … of the spatial-temporal
    dimensions (axis 0 = temporal, axis 1 = first spatial, …).
    """
    array = array.unsqueeze(0)   # (1, nt, nx, ..., d)

    for i, n_split in enumerate(experts, start=1):
        # Split along dimension i, yielding n_split chunks
        chunks = torch.chunk(array, n_split, dim=i)
        array  = torch.cat(chunks, dim=0)

    return array


def dimension_unpartition(array: torch.Tensor,
                           experts: Tuple[int, ...]) -> torch.Tensor:
    """Inverse of dimension_partition.

    (N, nt//e0, nx//e1[, ny//e2], d) -> (nt, nx[, ny], d)
    """
    for i, n_split in reversed(list(enumerate(experts, start=1))):
        # Split N along dim-0 into n_split groups, then concatenate along dim i
        chunks = torch.chunk(array, n_split, dim=0)
        array  = torch.cat(chunks, dim=i)

    return array.squeeze(0)
