"""
3-D Fourier Neural Operator (FNO3D).
PyTorch equivalent of the JAX/Equinox FNO3D.

Architecture mirrors FNO2D but with SpectralConv3d and Conv3d layers.

Data format (channel-first internally):
    Input:  (in_dim, nt, nx, ny)
    Output: (out_dim, nt, nx, ny)

The model receives batched input of shape (B, nt, nx, ny, in_dim).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .modules import SpectralConv3d, get_activation
from .model_utils import ModelConfig


@dataclass(frozen=True)
class FNO3DConfig(ModelConfig):
    modes1: Optional[List[int]] = None
    modes2: Optional[List[int]] = None
    modes3: Optional[List[int]] = None
    layers: Optional[List[int]] = None
    fc_dim: int = 256
    out_dim: int = 1
    activation: str = "gelu"
    activate_last_layer: bool = True
    mollifier: Optional[float] = None   # temporal scaling factor


class FNO3D(nn.Module):
    """3-D Fourier Neural Operator."""

    def __init__(self, cfg: FNO3DConfig, in_dim: int) -> None:
        super().__init__()
        self.config = cfg

        sp_convs, convs = [], []
        for in_ch, out_ch, m1, m2, m3 in zip(
                cfg.layers, cfg.layers[1:],
                cfg.modes1, cfg.modes2, cfg.modes3):
            sp_convs.append(SpectralConv3d(in_ch, out_ch, m1, m2, m3))
            convs.append(nn.Conv3d(in_ch, out_ch, kernel_size=1))
        self.sp_convs = nn.ModuleList(sp_convs)
        self.convs    = nn.ModuleList(convs)

        self.fc0 = nn.Linear(in_dim,         cfg.layers[0])
        self.fc1 = nn.Linear(cfg.layers[-1], cfg.fc_dim)
        self.fc2 = nn.Linear(cfg.fc_dim,     cfg.out_dim)

        self.activation = get_activation(cfg.activation)

    def _run_conv3d(self, conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
        """Apply 1×1×1 Conv3d: expect (ch, nt, nx, ny)."""
        return conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (nt, nx, ny, in_dim)

        Returns:
            (nt, nx, ny, out_dim)
        """
        cfg = self.config

        x = self.fc0(x)               # (nt, nx, ny, layers[0])
        x = x.permute(3, 0, 1, 2)    # (layers[0], nt, nx, ny)

        for sp_conv, conv in zip(self.sp_convs, self.convs):
            x1 = sp_conv(x)
            x2 = self._run_conv3d(conv, x)
            x  = self.activation(x1 + x2)

        # (layers[-1], nt, nx, ny) -> (nt, nx, ny, layers[-1])
        x = x.permute(1, 2, 3, 0)
        x = self.activation(self.fc1(x))
        x = self.fc2(x)               # (nt, nx, ny, out_dim)

        if cfg.activate_last_layer:
            x = self.activation(x)

        return x
