"""
Visualisation callbacks for logging to W&B.
PyTorch equivalent of the JAX visualize module.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

try:
    import matplotlib
    matplotlib.rcParams['figure.autolayout'] = True
    import matplotlib.pyplot as plt
    _MPL = True
except ImportError:
    _MPL = False

try:
    import wandb as _wandb
    _WANDB = True
except ImportError:
    _WANDB = False

from ..types import CallbackPayload


def log_heatmaps(payload: CallbackPayload) -> None:
    """Log predicted vs. ground-truth heatmaps to W&B.

    Works for both 2D (DS: nt×nx) and 3D (NS: nt×nx×ny) solutions.
    """
    if not (_MPL and _WANDB):
        return

    pred  = payload.predicted_solution.image.detach().cpu().numpy()
    true  = payload.pde_sol.image.detach().cpu().numpy()
    epoch = payload.epoch
    split = payload.split

    # Take first sample in batch, first channel
    if pred.ndim == 4:     # (B, nt, nx, 1) – DS
        pred = pred[0, :, :, 0]
        true = true[0, :, :, 0]
    elif pred.ndim == 5:   # (B, nt, nx, ny, 1) – NS: show mid-slice
        pred = pred[0, :, pred.shape[2]//2, :, 0]
        true = true[0, :, true.shape[2]//2, :, 0]
    else:
        return

    vmin = min(pred.min(), true.min())
    vmax = max(pred.max(), true.max())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, data, title in zip(
            axes,
            [pred, true, np.abs(pred - true)],
            ['Predicted', 'Ground Truth', '|Error|']):
        im = ax.imshow(data.T, aspect='auto', origin='lower',
                       vmin=vmin if title != '|Error|' else None,
                       vmax=vmax if title != '|Error|' else None,
                       cmap='viridis')
        ax.set_title(title)
        plt.colorbar(im, ax=ax)

    plt.suptitle(f'Epoch {epoch} | {split}')
    _wandb.log({f'{split}/heatmap': _wandb.Image(fig)}, commit=False)
    plt.close(fig)


def log_time_series(payload: CallbackPayload, nx_idx: int = 0) -> None:
    """Log 1-D time-series slice (useful for DS solutions)."""
    if not (_MPL and _WANDB):
        return

    pred  = payload.predicted_solution.image.detach().cpu().numpy()
    true  = payload.pde_sol.image.detach().cpu().numpy()

    if pred.ndim < 3:
        return

    # (B, nt, nx, 1) -> (nt,) at x=nx_idx
    p = pred[0, :, nx_idx, 0]
    t = true[0, :, nx_idx, 0]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(p, label='Predicted')
    ax.plot(t, label='True')
    ax.legend()
    ax.set_title(f'Time series at x_idx={nx_idx}')

    _wandb.log({f'{payload.split}/time_series': _wandb.Image(fig)}, commit=False)
    plt.close(fig)
