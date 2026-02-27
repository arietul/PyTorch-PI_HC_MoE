"""
Core data-structure types used throughout the PyTorch PI-HC-MoE package.
PyTorch equivalent of the JAX/Equinox types module.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable, Any, List
import torch

from .geometry import Function, DenseGrid


# ---------------------------------------------------------------------------
# Callable type aliases
# ---------------------------------------------------------------------------

Callback     = Callable[..., None]
Loss         = Callable[..., torch.Tensor]
Forward_func = Callable[..., Any]


# ---------------------------------------------------------------------------
# Model input / output
# ---------------------------------------------------------------------------

@dataclass
class ModelInput:
    """Everything the model needs for a single PDE sample.

    Attributes:
        domain:            Dense spatiotemporal grid.
        pde_param:         PDE parameters broadcast over the grid.
        initial_condition: Solution at t = 0.
    """
    domain:            DenseGrid
    pde_param:         Function
    initial_condition: Function


@dataclass
class ModelOutput:
    """Output of the model (raw FNO or constrained).

    Attributes:
        solution:       Predicted field as a Function.
        weight:         Basis weights found by the constraint solver.
        solver_iter:    Number of solver iterations (scalar or tensor).
        solver_status:  True  = converged / successful.
        solver_error:   Residual norm at convergence.
    """
    solution:      Function
    weight:        Optional[torch.Tensor] = None
    solver_iter:   Optional[Any]          = None
    solver_status: Optional[Any]          = None
    solver_error:  Optional[Any]          = None


# ---------------------------------------------------------------------------
# Callback payload
# ---------------------------------------------------------------------------

@dataclass
class CallbackPayload:
    """Data bundle passed to visualisation / I/O callbacks."""
    epoch:              int
    loss:               torch.Tensor
    predicted_solution: Function
    pde_sol:            Function
    pde_param:          Function
    pde:                Any
    split:              str

    def merge(self, other: 'CallbackPayload') -> 'CallbackPayload':
        """Concatenate two payloads along the batch dimension."""
        def _cat(a: Function, b: Function) -> Function:
            image  = torch.cat([a.image,  b.image],  dim=0)
            # Re-use domain from `a` – grids are assumed identical per sample
            domain_grid = torch.cat([a.domain.grid, b.domain.grid], dim=0)
            return Function(DenseGrid(domain_grid), image)

        return CallbackPayload(
            epoch              = self.epoch,
            loss               = (self.loss + other.loss) / 2,
            predicted_solution = _cat(self.predicted_solution, other.predicted_solution),
            pde_sol            = _cat(self.pde_sol,            other.pde_sol),
            pde_param          = _cat(self.pde_param,           other.pde_param),
            pde                = self.pde,
            split              = self.split,
        )


# ---------------------------------------------------------------------------
# Logging metrics
# ---------------------------------------------------------------------------

@dataclass
class LoggingMetrics:
    """Aggregated metrics produced by the training / validation step."""
    predicted_solution: Optional[Function]       = None
    loss:               float                    = 0.0
    ic_loss:            float                    = 0.0
    left_bc_loss:       float                    = 0.0
    right_bc_loss:      float                    = 0.0
    data_loss:          float                    = 0.0
    pde_loss:           float                    = 0.0
    grad_norm:          float                    = 0.0
    weight_deltas:      float                    = 0.0
    gt_residual:        float                    = 0.0
    solver_status:      Optional[Any]            = None
    solver_iter:        Optional[Any]            = None
    solver_weight:      Optional[Any]            = None
