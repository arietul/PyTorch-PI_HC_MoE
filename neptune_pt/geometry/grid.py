"""
Grid data structures for representing spatial-temporal domains.
PyTorch equivalent of the JAX/Equinox implementation.
"""
from __future__ import annotations
import typing
import torch


class SparseGrid:
    """Sparse representation of a spatio-temporal grid.
    Stores axes separately (not as a full meshgrid).
    """

    def __init__(self, temporal: torch.Tensor, *spatial: torch.Tensor) -> None:
        self.temporal = temporal
        self.spatial = spatial

    @property
    def is_sparse(self) -> bool:
        return True

    @property
    def ndim(self) -> int:
        return 1 + len(self.spatial)

    @property
    def shape(self) -> typing.Tuple[int, ...]:
        return (self.temporal.shape[0], *self.spatial[0].shape, self.ndim)


class DenseGrid:
    """Dense meshgrid representation of a spatio-temporal domain.
    grid has shape (nt, nx, [ny], ndim).
    """

    def __init__(self, grid: torch.Tensor) -> None:
        self.grid = grid

    @property
    def is_sparse(self) -> bool:
        return False

    @property
    def ndim(self) -> int:
        return self.grid.shape[-1]

    @property
    def shape(self) -> typing.Tuple[int, ...]:
        return tuple(self.grid.shape)


Grid = typing.Union[SparseGrid, DenseGrid]
