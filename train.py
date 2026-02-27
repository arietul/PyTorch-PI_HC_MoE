"""
Main training entry point.
PyTorch equivalent of the JAX train.py.

Usage examples
--------------
# Diffusion-Sorption soft constraint (FNO2D, no hard constraints)
python train.py \
    --model_config    configs/models/fno2d-64-8m.yaml \
    --dataset_config  configs/datasets/diffusion-sorption.yaml \
    --training_config configs/training/ds.yaml

# Diffusion-Sorption hard constraint
python train.py \
    --model_config    configs/models/fno2d-64-8m-hard-constraint.yaml \
    --dataset_config  configs/datasets/diffusion-sorption.yaml \
    --training_config configs/training/ds.yaml

# Navier-Stokes MoE hard constraint
python train.py \
    --model_config    configs/models/fno3d-64-8m-hard-constraint-moe.yaml \
    --dataset_config  configs/datasets/navier-stokes.yaml \
    --training_config configs/training/ns.yaml

Environment
-----------
Set USE_FLOAT64=1 to enable double precision (recommended for hard constraints).
"""
import os
import logging

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s | %(levelname)s | %(message)s')

from neptune_pt.parser import parse_configs
from neptune_pt.trainers import Trainer
from neptune_pt.trainers.metrics import MetricsLogger
from neptune_pt.callbacks import log_heatmaps, log_time_series


def main():
    model_cfg, dataset_cfg, training_cfg, pde, ns = parse_configs()

    # Optional double-precision for constraint solvers
    if os.environ.get('USE_FLOAT64', '0') == '1':
        import torch
        torch.set_default_dtype(torch.float64)

    # Set up logging
    logger = MetricsLogger(
        project    = ns.wandb_project,
        pde_name   = pde.name,
        model_cfg  = model_cfg,
        train_cfg  = training_cfg,
        dataset_cfg= dataset_cfg,
    )

    trainer = Trainer(
        model_cfg    = model_cfg,
        dataset_cfg  = dataset_cfg,
        training_cfg = training_cfg,
        pde          = pde,
        callbacks    = [log_heatmaps],
        logger       = logger,
        ckpt_dir     = ns.ckpt_dir,
    )

    if ns.resume:
        trainer.restore(ns.resume)

    trainer.train()


if __name__ == '__main__':
    main()
