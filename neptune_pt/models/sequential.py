"""
SequentialModel – wraps the backbone FNO with an optional constraint layer / MoE.
PyTorch equivalent of the JAX/Equinox SequentialModel.
"""
from __future__ import annotations
from typing import Optional, TYPE_CHECKING

import torch
import torch.nn as nn

from .MoE import MoEConfig, SpatialTemporalMoE
from .constraints import ConstraintConfig, HardConstraintLayer
from ..geometry import Function, DenseGrid

if TYPE_CHECKING:
    from ..pdes.abstract_pde import AbstractPDE
    from ..types import ModelInput, ModelOutput


class SequentialModel(nn.Module):
    """Composes backbone + optional constraint (hard or MoE).

    The forward pass:
      1. Prepares the input by concatenating the normalised grid with the
         initial condition broadcast across time.
      2. Runs the backbone FNO.
      3. Optionally applies the hard constraint (single or MoE variant).
    """

    def __init__(self,
                 model: nn.Module,
                 constraint_cfg: Optional[ConstraintConfig] = None,
                 moe_cfg: Optional[MoEConfig] = None,
                 pde: Optional['AbstractPDE'] = None,
                 n_basis: int = 1) -> None:
        super().__init__()

        self.model      = model
        self.constraint = None
        self.moe        = None

        if moe_cfg is not None and moe_cfg.split == 'spatialtemporal':
            self.moe = SpatialTemporalMoE(moe_cfg, constraint_cfg, pde, n_basis)
        elif constraint_cfg is not None and constraint_cfg.system != 'none':
            self.constraint = HardConstraintLayer(constraint_cfg, pde, n_basis)

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    @staticmethod
    def prepare_input(input_data: 'ModelInput') -> torch.Tensor:
        """Concatenate the normalised grid with the IC broadcast across time.

        Returns:
            (nt, nx[, ny], in_dim)
        """
        ic   = input_data.initial_condition.image   # (1, nx[, ny], out_ch)
        grid = input_data.domain.grid               # (nt, nx[, ny], ndim)
        nt   = grid.shape[0]

        # Broadcast IC across the time dimension
        ic_broad = ic.expand(nt, *ic.shape[1:])     # (nt, nx[, ny], out_ch)
        x = torch.cat([grid, ic_broad], dim=-1)     # (nt, nx[, ny], ndim + out_ch)
        return x

    # ------------------------------------------------------------------
    # Batch forward
    # ------------------------------------------------------------------

    def forward(self,
                input_data_batch: 'ModelInput',
                pde_sol_batch: Optional[Function] = None) -> 'ModelOutput':
        """Process a **batched** ModelInput (batch dim is the outermost).

        Each sample is processed independently via a simple Python loop
        (equivalent to jax.vmap in the original).

        Args:
            input_data_batch: Batched ModelInput (batch dim = 0 on all tensors).
            pde_sol_batch:    Ground-truth solution (unused in forward, for API
                              compatibility).

        Returns:
            Batched ModelOutput.
        """
        from ..types import ModelOutput

        B = input_data_batch.domain.grid.shape[0]
        outputs = [self._forward_single(input_data_batch, i) for i in range(B)]

        # Stack outputs
        solutions = [o.solution.image for o in outputs]
        stacked   = torch.stack(solutions, dim=0)

        # Re-assemble domain (each sample may have a different grid)
        domain_grids = [o.solution.domain.grid for o in outputs]
        domain_stack = torch.stack(domain_grids, dim=0)

        return ModelOutput(
            solution = Function(DenseGrid(domain_stack), stacked),
            weight   = (torch.stack([o.weight for o in outputs
                                     if o.weight is not None], dim=0)
                        if outputs[0].weight is not None else None),
        )

    def _forward_single(self,
                        batch: 'ModelInput',
                        idx: int) -> 'ModelOutput':
        """Forward pass for sample ``idx`` within the batch."""
        from ..types import ModelInput, ModelOutput

        # Extract single sample from batch
        single = ModelInput(
            domain            = DenseGrid(batch.domain.grid[idx]),
            pde_param         = Function(DenseGrid(batch.pde_param.domain.grid[idx]),
                                         batch.pde_param.image[idx]),
            initial_condition = Function(DenseGrid(batch.initial_condition.domain.grid[idx]),
                                         batch.initial_condition.image[idx]),
        )

        x          = self.prepare_input(single)         # (nt, nx[, ny], in_dim)
        model_out  = self.model(x)                      # (nt, nx[, ny], out_dim)

        # Wrap as Function
        u_fn = Function(single.domain, model_out)
        raw  = ModelOutput(solution=u_fn)

        # Apply mollifier if configured
        use_mollifier = (
            hasattr(self.model, 'config')
            and hasattr(self.model.config, 'mollifier')
            and self.model.config.mollifier is not None
        )
        if use_mollifier:
            scaling = self.model.config.mollifier
            t       = single.domain.grid[..., 0]          # (nt, nx[, ny])
            u_mol   = model_out * (scaling * t.unsqueeze(-1) / t.reshape(-1)[...,None].max())
            if u_mol.ndim == 4:
                u_mol -= u_mol.mean(dim=(1, 2), keepdim=True)
            raw = ModelOutput(solution=Function(single.domain, u_mol))

        # Constraint / MoE
        if self.moe is not None:
            constrained = self.moe(raw.solution, single.initial_condition, single.pde_param)
        elif self.constraint is not None:
            constrained = self.constraint(raw.solution, single.pde_param, single.initial_condition)
        else:
            constrained = raw

        # Add IC back (mollifier IC addition step)
        if use_mollifier and constrained.solution is not None:
            img = constrained.solution.image + single.initial_condition.image
            if img.ndim == 4:
                img -= img.mean(dim=(1, 2), keepdim=True)
            constrained = ModelOutput(
                solution      = Function(single.domain, img),
                weight        = constrained.weight,
                solver_iter   = constrained.solver_iter,
                solver_status = constrained.solver_status,
            )

        return constrained
