"""
I/O callbacks (checkpoint saving, artefact uploading).
"""
from __future__ import annotations
from pathlib import Path
import torch

from ..types import CallbackPayload


def save_predictions(payload: CallbackPayload, out_dir: str = './predictions') -> None:
    """Save predicted and ground-truth solutions to disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred = payload.predicted_solution.image.detach().cpu()
    true = payload.pde_sol.image.detach().cpu()

    torch.save({'predicted': pred, 'true': true, 'epoch': payload.epoch},
               out_dir / f'epoch_{payload.epoch:04d}_{payload.split}.pt')
