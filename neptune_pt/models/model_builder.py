"""
Factory functions for constructing models from configuration objects.
PyTorch equivalent of the JAX model_builder module.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from .fno2d import FNO2D, FNO2DConfig
from .fno3d import FNO3D, FNO3DConfig
from .sequential import SequentialModel
from .constraints import ConstraintConfig
from .MoE import MoEConfig

if TYPE_CHECKING:
    from ..types import ModelInput
    from ..pdes.abstract_pde import AbstractPDE


def get_model(model_cfg,
              pde: 'AbstractPDE',
              model_input: 'ModelInput'):
    """Instantiate the full model (backbone + constraint) from config.

    Args:
        model_cfg:   FNO2DConfig or FNO3DConfig (plus constraint / MoE sub-configs).
        pde:         PDE object.
        model_input: A single ModelInput used to infer the input dimensionality.

    Returns:
        A SequentialModel wrapping backbone + constraint.
    """
    # Infer input dimensionality from a sample grid + IC
    grid_dim = model_input.domain.grid.shape[-1]
    ic_dim   = model_input.initial_condition.image.shape[-1]
    in_dim   = grid_dim + ic_dim

    # Build backbone
    model_name = getattr(model_cfg, 'model', 'fno2d').lower()
    if model_name == 'fno2d':
        backbone = FNO2D(model_cfg, in_dim)
    elif model_name == 'fno3d':
        backbone = FNO3D(model_cfg, in_dim)
    else:
        raise ValueError(f"Unknown model type: {model_name!r}")

    # Extract sub-configs (may or may not be present in model_cfg)
    constraint_cfg = getattr(model_cfg, 'constraint', ConstraintConfig())
    moe_cfg        = getattr(model_cfg, 'moe_config',  MoEConfig())
    n_basis        = getattr(model_cfg, 'n_basis',     1)

    return SequentialModel(
        model          = backbone,
        constraint_cfg = constraint_cfg,
        moe_cfg        = moe_cfg,
        pde            = pde,
        n_basis        = n_basis,
    )
