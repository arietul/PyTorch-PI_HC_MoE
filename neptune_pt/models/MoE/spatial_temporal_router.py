"""
Spatial-temporal Mixture-of-Experts router.
PyTorch equivalent of the JAX/Equinox SpatialTemporalMoE.

Each expert is an independent HardConstraintLayer operating on a sub-domain.
Experts run sequentially (or could be parallelised via vmap / multiprocessing).
After solving, sub-domain solutions are stitched back into the full domain.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, List, Tuple

import torch
import torch.nn as nn

from .moe_utils import MoEConfig, dimension_partition, dimension_unpartition
from ..constraints import HardConstraintLayer, ConstraintConfig
from ...geometry import Function, DenseGrid

if TYPE_CHECKING:
    from ...pdes.abstract_pde import AbstractPDE
    from ...types import ModelOutput


class SpatialTemporalMoE(nn.Module):
    """Routes the constraint problem across spatial-temporal expert sub-domains.

    Args:
        cfg:    MoE configuration (split strategy, num_experts).
        expert: A HardConstraintLayer that each expert will share (weights are
                not distinguished between experts – they solve independently).
        pde:    PDE object.
    """

    def __init__(self,
                 cfg: MoEConfig,
                 constraint_cfg: ConstraintConfig,
                 pde: 'AbstractPDE',
                 n_basis: int = 1) -> None:
        super().__init__()
        self.cfg    = cfg
        self.pde    = pde
        self.expert = HardConstraintLayer(constraint_cfg, pde, n_basis)

    @property
    def num_experts(self) -> Tuple[int, ...]:
        return tuple(self.cfg.num_experts)

    def forward(self,
                u: Function,
                initial_condition: Function,
                pde_params: Function) -> 'ModelOutput':
        """Route solution across experts and reassemble.

        Args:
            u:                 FNO output (single sample).
            initial_condition: IC function.
            pde_params:        PDE parameters.

        Returns:
            ModelOutput with the reassembled constrained solution.
        """
        from ...types import ModelOutput

        experts = self.num_experts

        # Partition the solution image across sub-domains
        # u.image: (nt, nx[, ny], n_ch)
        u_parts = dimension_partition(u.image, experts)          # (N, nt', nx', …, n_ch)
        grid_parts = dimension_partition(u.domain.grid, experts) # (N, nt', nx', …, ndim)
        N = u_parts.shape[0]

        # Diffusion-Sorption: IC / BC need special replication handling
        is_ds = hasattr(self.pde, 'name') and 'Diffusion-Sorption' in self.pde.name

        # Partition or replicate IC and PDE params
        ic_image   = initial_condition.image
        ic_domain  = initial_condition.domain.grid

        if is_ds:
            # For 1-D DS: IC is (1, nx, 1); partition spatially only
            ic_parts = dimension_partition(ic_image, (1, *experts[1:]))
            ic_dom_p = dimension_partition(ic_domain, (1, *experts[1:]))
        else:
            # For NS: IC is (1, nx, ny, 1); replicate per expert
            ic_parts  = ic_image.unsqueeze(0).expand(N, *ic_image.shape)
            ic_dom_p  = ic_domain.unsqueeze(0).expand(N, *ic_domain.shape)

        pp_image = dimension_partition(pde_params.image, experts)
        pp_grid  = dimension_partition(pde_params.domain.grid, experts)

        # Run each expert independently
        expert_outputs: List[torch.Tensor] = []
        weights: List[torch.Tensor] = []
        statuses: List[bool] = []
        iters: List[int] = []

        for i in range(N):
            expert_u = Function(
                DenseGrid(grid_parts[i]),
                u_parts[i],
            )
            expert_ic = Function(
                DenseGrid(ic_dom_p[i] if ic_dom_p.ndim == ic_image.ndim + 1
                          else ic_dom_p),
                ic_parts[i] if is_ds else ic_image,
            )
            expert_pp = Function(
                DenseGrid(pp_grid[i]),
                pp_image[i],
            )

            out: ModelOutput = self.expert(expert_u, expert_pp, expert_ic)
            expert_outputs.append(out.solution.image)
            weights.append(out.weight)
            statuses.append(out.solver_status)
            iters.append(out.solver_iter)

        # Re-assemble: stack along expert dim, then unpartition
        stacked = torch.stack(expert_outputs, dim=0)   # (N, nt', nx', …, n_ch)
        full    = dimension_unpartition(stacked, experts)

        return ModelOutput(
            solution      = Function(u.domain, full),
            weight        = torch.stack(weights, dim=0),
            solver_iter   = torch.tensor(iters, dtype=torch.float32),
            solver_status = torch.tensor(statuses, dtype=torch.bool),
        )
