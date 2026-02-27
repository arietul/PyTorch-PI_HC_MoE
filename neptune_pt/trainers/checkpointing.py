"""
Checkpoint saving / loading utilities.
PyTorch equivalent of the JAX/Equinox checkpointing module.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn


def save_checkpoint(model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    step: int,
                    loss: float,
                    ckpt_dir: str,
                    best: bool = False,
                    scheduler=None) -> Path:
    """Save model + optimiser state to disk.

    Args:
        model:     PyTorch model.
        optimizer: PyTorch optimizer.
        epoch:     Current epoch index.
        step:      Global step counter.
        loss:      Current validation loss.
        ckpt_dir:  Directory to write checkpoints into.
        best:      If True, also save as ``best.pt``.
        scheduler: Optional LR scheduler state.

    Returns:
        Path to the saved checkpoint file.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {
        'epoch':         epoch,
        'step':          step,
        'loss':          loss,
        'model_state':   model.state_dict(),
        'optim_state':   optimizer.state_dict(),
        'scheduler':     scheduler.state_dict() if scheduler is not None else None,
    }

    path = ckpt_dir / f'step_{step:08d}.pt'
    torch.save(state, path)

    if best:
        torch.save(state, ckpt_dir / 'best.pt')

    # Prune old checkpoints (keep last 3)
    all_ckpts = sorted(ckpt_dir.glob('step_*.pt'))
    for old in all_ckpts[:-3]:
        old.unlink(missing_ok=True)

    return path


def load_checkpoint(path: str,
                    model: nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler=None,
                    device: str = 'cpu') -> dict:
    """Restore model (and optionally optimiser) from checkpoint.

    Returns:
        State dict with 'epoch', 'step', 'loss'.
    """
    state = torch.load(path, map_location=device)
    model.load_state_dict(state['model_state'])

    if optimizer is not None and 'optim_state' in state:
        optimizer.load_state_dict(state['optim_state'])

    if scheduler is not None and state.get('scheduler') is not None:
        scheduler.load_state_dict(state['scheduler'])

    return {'epoch': state.get('epoch', 0),
            'step':  state.get('step',  0),
            'loss':  state.get('loss',  float('inf'))}
