"""
Function data structure pairing a domain grid with field values.
PyTorch equivalent of the JAX/Equinox implementation.
"""
from __future__ import annotations
import typing
import torch

from .grid import Grid


class Function:
    """Associates a domain (Grid) with a field image (Tensor).

    Attributes:
        domain: The spatial-temporal grid this function is defined on.
        image:  Field values, shape (nt, nx[, ny], n_channels).
    """

    def __init__(self, domain: Grid, image: torch.Tensor) -> None:
        self.domain = domain
        self.image = image

    @property
    def is_sparse(self) -> bool:
        return self.domain.is_sparse

    @property
    def ndim(self) -> int:
        return self.domain.ndim

    @property
    def shape(self) -> typing.Tuple[int, ...]:
        return tuple(self.image.shape)
