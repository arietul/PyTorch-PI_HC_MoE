"""
Optimiser construction helpers.
PyTorch equivalent of the JAX/Optax optimizers module.
"""
from __future__ import annotations
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import (ExponentialLR, CosineAnnealingLR,
                                       SequentialLR, LinearLR)
from typing import Tuple

from .train_utils import OptimizerConfig


def construct_optimizer(
        model: torch.nn.Module,
        config: OptimizerConfig,
        num_epochs: int,
        steps_per_epoch: int = 1,
) -> Tuple[optim.Optimizer, object]:
    """Build an optimiser and optional learning-rate scheduler.

    Returns:
        (optimizer, scheduler)  – scheduler may be None.
    """
    name = config.name.lower()
    lr   = config.learning_rate

    if name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {name!r}")

    scheduler = _build_scheduler(optimizer, config.scheduler, num_epochs, steps_per_epoch)
    return optimizer, scheduler


def _build_scheduler(optimizer, name: str, num_epochs: int, steps_per_epoch: int):
    total_steps = num_epochs * steps_per_epoch
    name = name.lower()

    if name in ('ds', 'exponential'):
        # Exponential decay: 1e-3 -> 1e-4 over ~800 steps (matches JAX version)
        gamma = (1e-4 / optimizer.param_groups[0]['lr']) ** (1 / max(total_steps, 1))
        return ExponentialLR(optimizer, gamma=gamma)

    elif name == 'cosine':
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    elif name in ('ns', 'ns_exp'):
        # Navier-Stokes schedule: moderate exponential decay
        base_lr = optimizer.param_groups[0]['lr']
        gamma   = (1e-3 / base_lr) ** (1.0 / max(total_steps, 1))
        return ExponentialLR(optimizer, gamma=gamma)

    elif name in ('none', ''):
        return None

    else:
        raise ValueError(f"Unknown scheduler: {name!r}")
