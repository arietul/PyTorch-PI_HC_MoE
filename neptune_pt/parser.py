"""
Command-line argument parser.
PyTorch equivalent of the JAX parser module.

Produces typed configuration objects from YAML files or CLI flags.
"""
from __future__ import annotations
import argparse
import yaml
from pathlib import Path
from typing import Optional

from .models.fno2d import FNO2DConfig
from .models.fno3d import FNO3DConfig
from .models.constraints import ConstraintConfig
from .models.MoE import MoEConfig
from .datasets import DatasetConfig
from .trainers.train_utils import TrainingConfig, OptimizerConfig
from .pdes import DiffusionSorption1D, NavierStokes2D


def load_yaml(path: Optional[str]) -> dict:
    if path is None:
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='PyTorch Physics-Informed HC-MoE')
    p.add_argument('--model_config',    type=str, default=None)
    p.add_argument('--dataset_config',  type=str, default=None)
    p.add_argument('--training_config', type=str, default=None)
    p.add_argument('--wandb_project',   type=str, default='pytorch-pi-hc-moe')
    p.add_argument('--ckpt_dir',        type=str, default='./checkpoints')
    p.add_argument('--resume',          type=str, default=None,
                   help='Path to checkpoint to resume from.')
    return p


def parse_configs(args=None):
    """Parse CLI arguments and YAML configs.

    Returns:
        (model_cfg, dataset_cfg, training_cfg, pde)
    """
    parser = build_arg_parser()
    ns     = parser.parse_args(args)

    model_d    = load_yaml(ns.model_config)
    dataset_d  = load_yaml(ns.dataset_config)
    training_d = load_yaml(ns.training_config)

    # ------------------------------------------------------------------
    # Model config
    # ------------------------------------------------------------------
    constraint_d = model_d.pop('constraint', {})
    moe_d        = model_d.pop('moe_config', {})

    constraint_cfg = ConstraintConfig(**constraint_d) if constraint_d else ConstraintConfig()
    moe_cfg        = MoEConfig(**moe_d)               if moe_d        else MoEConfig()

    model_name = model_d.get('model', 'fno2d').lower()
    if model_name == 'fno2d':
        model_cfg = FNO2DConfig(**{**model_d,
                                   'constraint': constraint_cfg,
                                   'moe_config':  moe_cfg})
    elif model_name == 'fno3d':
        model_cfg = FNO3DConfig(**{**model_d,
                                   'constraint': constraint_cfg,
                                   'moe_config':  moe_cfg})
    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    # ------------------------------------------------------------------
    # Dataset config
    # ------------------------------------------------------------------
    dataset_cfg = DatasetConfig(**dataset_d)

    # ------------------------------------------------------------------
    # Training config
    # ------------------------------------------------------------------
    optim_d  = training_d.pop('optimizer', {})
    optim_cfg = OptimizerConfig(**optim_d) if optim_d else OptimizerConfig()
    training_cfg = TrainingConfig(**{**training_d, 'optimizer': optim_cfg})

    # ------------------------------------------------------------------
    # PDE
    # ------------------------------------------------------------------
    pde_name = dataset_cfg.name.lower()
    if 'navier' in pde_name or 'ns' in pde_name:
        pde = NavierStokes2D()
    else:
        pde = DiffusionSorption1D()

    return model_cfg, dataset_cfg, training_cfg, pde, ns
