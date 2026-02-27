"""
neptune_pt – PyTorch Physics-Informed Hard Constraint MoE package.

Mirrors the structure of the original JAX 'neptune' package from:
  ASK-Berkeley/physics-NNs-hard-constraints

Key package layout:
  geometry/   – Grid / Function data structures and geometric operations
  pdes/       – PDE definitions (DS1D, NS2D) with residual + NLLS objectives
  models/     – FNO2D, FNO3D, hard constraint layer (Theseus), MoE router
  losses/     – MSE, PDE residual loss
  datasets/   – PyTorch DataLoaders for DS and NS datasets
  trainers/   – Training loop, checkpointing, metrics (W&B)
  callbacks/  – Visualisation and I/O callbacks
"""
from .constants import setup, DatasetSplit
setup()

from .types import (ModelInput, ModelOutput, CallbackPayload, LoggingMetrics)
from .geometry import *
from .pdes import AbstractPDE, DiffusionSorption1D, NavierStokes2D
from .models import (get_model, FNO2D, FNO2DConfig, FNO3D, FNO3DConfig,
                     ConstraintConfig, MoEConfig, SequentialModel)
from .datasets import DatasetConfig, get_dataloaders
from .losses import MSE, PDELoss
from .trainers import Trainer, TrainingConfig, OptimizerConfig
from .callbacks import log_heatmaps, log_time_series, save_predictions
