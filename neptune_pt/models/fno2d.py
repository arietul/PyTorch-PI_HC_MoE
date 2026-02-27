"""
2-D Fourier Neural Operator (FNO2D).
PyTorch equivalent of the JAX/Equinox FNO2D.

Architecture:
    1. Lift input to latent dimension via fc0.
    2. N layers of (SpectralConv2d + Conv2d) with residual additions + activation.
    3. Project latent to output via fc1 -> fc2.

Data format (channel-first internally, matching JAX version):
    Input:  (in_dim, nt, nx)
    Output: (out_dim, nt, nx)

The model receives batched input of shape (B, nt, nx, in_dim) and internally
transposes to channel-first before forward propagation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .modules import SpectralConv2d, get_activation
from .model_utils import ModelConfig


@dataclass(frozen=True)
class FNO2DConfig(ModelConfig):
    modes1: Optional[List[int]] = None          # Fourier modes along t per layer
    modes2: Optional[List[int]] = None          # Fourier modes along x per layer
    layers: Optional[List[int]] = None          # Channel widths per layer
    fc_dim: int = 128
    out_dim: int = 1
    activation: str = "tanh"
    activate_last_layer: bool = False


class FNO2D(nn.Module):
    """2-D Fourier Neural Operator."""

    def __init__(self, cfg: FNO2DConfig, in_dim: int) -> None:
        super().__init__()
        self.config = cfg

        # Spectral + pointwise convolution layers
        sp_convs, convs = [], []
        for in_ch, out_ch, m1, m2 in zip(
                cfg.layers, cfg.layers[1:], cfg.modes1, cfg.modes2):
            sp_convs.append(SpectralConv2d(in_ch, out_ch, m1, m2))
            convs.append(nn.Conv2d(in_ch, out_ch, kernel_size=1))
        self.sp_convs = nn.ModuleList(sp_convs)
        self.convs    = nn.ModuleList(convs)

        # Fully-connected lifting / projection layers
        # Applied point-wise over (nt, nx): use Linear then transpose
        self.fc0 = nn.Linear(in_dim,         cfg.layers[0])
        self.fc1 = nn.Linear(cfg.layers[-1], cfg.fc_dim)
        self.fc2 = nn.Linear(cfg.fc_dim,     cfg.out_dim)

        self.activation = get_activation(cfg.activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (nt, nx, in_dim)  – single sample (no batch dim)

        Returns:
            (nt, nx, out_dim)
        """
        cfg = self.config

        # (nt, nx, in_dim) -> (in_dim, nt, nx)  channel-first
        x = self.fc0(x)                        # (nt, nx, layers[0])
        x = x.permute(2, 0, 1)                 # (layers[0], nt, nx)

        for sp_conv, conv in zip(self.sp_convs, self.convs):
            x1 = sp_conv(x)
            x2 = conv(x)
            x  = self.activation(x1 + x2)

        # (layers[-1], nt, nx) -> (nt, nx, layers[-1])
        x = x.permute(1, 2, 0)
        x = self.activation(self.fc1(x))       # (nt, nx, fc_dim)
        x = self.fc2(x)                        # (nt, nx, out_dim)

        if cfg.activate_last_layer:
            x = self.activation(x)

        return x
