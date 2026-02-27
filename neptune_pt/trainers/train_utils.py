"""
Training configuration and per-step helpers.
PyTorch equivalent of the JAX train_utils module.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..types import ModelInput, ModelOutput, LoggingMetrics
from ..geometry import Function, DenseGrid
from ..losses import MSE, PDELoss
from ..pdes.abstract_pde import AbstractPDE


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OptimizerConfig:
    name:          str   = 'adam'
    learning_rate: float = 1e-3
    scheduler:     str   = 'exponential'   # 'exponential' | 'cosine' | 'none'


@dataclass
class TrainingConfig:
    num_epochs:           int            = 500
    optimizer:            OptimizerConfig = field(default_factory=OptimizerConfig)
    seed:                 int            = 42
    save_checkpoints:     bool           = True
    log_every_n_steps:    int            = 25
    num_callback_points:  int            = 16
    ic_loss_weight:       float          = 1.0
    bc_loss_weight:       float          = 0.0
    interior_loss_weight: float          = 0.0
    pde_loss_weight:      float          = 1.0
    data_loss_normalize:  bool           = True
    icbc_loss_normalize:  bool           = True
    use_tqdm:             bool           = True
    max_steps:            int            = -1
    device:               str            = 'cuda' if torch.cuda.is_available() else 'cpu'


# ---------------------------------------------------------------------------
# Per-step helpers
# ---------------------------------------------------------------------------

def rel_l2_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Relative L2 error (Frobenius norm)."""
    diff  = (pred - true).reshape(-1)
    denom = true.reshape(-1)
    return torch.linalg.norm(diff) / (torch.linalg.norm(denom) + 1e-8)


def global_gradient_norm(model: nn.Module) -> float:
    """Compute global gradient L2 norm across all parameters."""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def compute_loss(model: nn.Module,
                 batch: Dict[str, torch.Tensor],
                 pde: AbstractPDE,
                 cfg: TrainingConfig,
                 device: torch.device) -> Tuple[torch.Tensor, LoggingMetrics]:
    """Compute the combined loss for one batch.

    Returns:
        (total_loss, LoggingMetrics)
    """
    mse_fn = MSE(normalize=cfg.data_loss_normalize,  square_root=False)
    ic_mse = MSE(normalize=cfg.icbc_loss_normalize,  square_root=False)
    pde_loss_fn = PDELoss(pde)

    # Process batch through PDE to get ModelInput + ground truth Function
    from ..geometry import mesh_utils as mu

    # pde.process_input expects a single sample dict; we must loop over batch
    model_inputs, pde_sols = [], []
    for b in range(batch['u'].shape[0]):
        sample = {k: v[b].to(device) for k, v in batch.items()}
        mi, ps = pde.process_input(sample)
        model_inputs.append(mi)
        pde_sols.append(ps)

    # Stack into a batched ModelInput for the model forward
    def _stack_fn(fns):
        imgs   = torch.stack([f.image  for f in fns], dim=0)
        grids  = torch.stack([f.domain.grid for f in fns], dim=0)
        return Function(DenseGrid(grids), imgs)

    def _stack_mi(mis):
        dom_grids = torch.stack([m.domain.grid for m in mis], dim=0)
        pp_fn     = _stack_fn([m.pde_param        for m in mis])
        ic_fn     = _stack_fn([m.initial_condition for m in mis])
        return ModelInput(domain=DenseGrid(dom_grids),
                          pde_param=pp_fn,
                          initial_condition=ic_fn)

    batch_mi  = _stack_mi(model_inputs)
    batch_sol = _stack_fn(pde_sols)

    # Forward
    out: ModelOutput = model(batch_mi)
    pred_image = out.solution.image   # (B, nt, nx[, ny], n_ch)
    true_image = batch_sol.image

    # Data loss
    data_loss = mse_fn(pred_image, true_image)

    # IC loss
    pred_ic = pred_image[:, 0:1]
    true_ic = true_image[:, 0:1]
    ic_loss_val = ic_mse(pred_ic, true_ic)

    # BC loss (Diffusion-Sorption only)
    left_bc_loss  = torch.tensor(0., device=device)
    right_bc_loss = torch.tensor(0., device=device)
    if hasattr(pde, 'compute_boundary_condition_terms') and cfg.bc_loss_weight > 0:
        for i in range(len(model_inputs)):
            pred_fn = Function(DenseGrid(out.solution.domain.grid[i]),
                               pred_image[i])
            pp_fn   = Function(DenseGrid(batch_mi.pde_param.domain.grid[i]),
                               batch_mi.pde_param.image[i])
            bc_terms = pde.compute_boundary_condition_terms(pred_fn, pp_fn)
            bcs      = pde.compute_boundary_conditions(bc_terms)
            if isinstance(bcs, tuple):
                left_bc_loss  += ic_mse(bcs[0], torch.zeros_like(bcs[0]))
                right_bc_loss += ic_mse(bcs[1], torch.zeros_like(bcs[1]))

    # PDE loss
    pde_loss_val = pde_loss_fn(out.solution, batch_mi.pde_param)

    total_loss = (
        cfg.ic_loss_weight       * ic_loss_val
        + cfg.bc_loss_weight     * (left_bc_loss + right_bc_loss)
        + cfg.pde_loss_weight    * pde_loss_val
        + cfg.interior_loss_weight * data_loss
    )

    metrics = LoggingMetrics(
        predicted_solution = out.solution,
        loss               = total_loss.item(),
        ic_loss            = ic_loss_val.item(),
        left_bc_loss       = left_bc_loss.item()
                             if isinstance(left_bc_loss, torch.Tensor) else 0.,
        right_bc_loss      = right_bc_loss.item()
                             if isinstance(right_bc_loss, torch.Tensor) else 0.,
        data_loss          = rel_l2_loss(pred_image, true_image).item(),
        pde_loss           = pde_loss_val.item(),
    )
    return total_loss, metrics


def train_step(model: nn.Module,
               optimizer: torch.optim.Optimizer,
               batch: Dict,
               pde: AbstractPDE,
               cfg: TrainingConfig,
               device: torch.device) -> Tuple[float, LoggingMetrics]:
    """One gradient update step."""
    model.train()
    optimizer.zero_grad()

    loss, metrics = compute_loss(model, batch, pde, cfg, device)
    loss.backward()

    grad_norm = global_gradient_norm(model)
    optimizer.step()

    metrics.grad_norm = grad_norm
    return loss.item(), metrics


@torch.no_grad()
def test_step(model: nn.Module,
              batch: Dict,
              pde: AbstractPDE,
              cfg: TrainingConfig,
              device: torch.device) -> Tuple[float, LoggingMetrics]:
    """Validation step (no gradient computation)."""
    model.eval()
    loss, metrics = compute_loss(model, batch, pde, cfg, device)
    return loss.item(), metrics
