"""
Validation / test script.
PyTorch equivalent of the JAX test.py.

Usage
-----
python test.py \
    --model_config    configs/models/fno2d-64-8m-hard-constraint.yaml \
    --dataset_config  configs/datasets/diffusion-sorption.yaml \
    --training_config configs/training/ds.yaml \
    --resume          ./checkpoints/best.pt
"""
import logging
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

import torch

from neptune_pt.parser import parse_configs
from neptune_pt.models import get_model
from neptune_pt.datasets import get_dataloaders
from neptune_pt.trainers.checkpointing import load_checkpoint
from neptune_pt.trainers.train_utils import test_step
from neptune_pt.geometry import Function, DenseGrid


def main():
    model_cfg, dataset_cfg, training_cfg, pde, ns = parse_configs()
    device = torch.device(training_cfg.device)

    # Build data loader (validation split)
    _, val_loader = get_dataloaders(dataset_cfg)

    # Build model
    sample_batch = next(iter(val_loader))
    sample       = {k: v[0].to(device) for k, v in sample_batch.items()}
    mi, _        = pde.process_input(sample)
    model        = get_model(model_cfg, pde, mi).to(device)

    # Restore checkpoint
    if ns.resume is None:
        raise RuntimeError("--resume path must be specified for test.py")
    load_checkpoint(ns.resume, model, device=str(device))

    # Evaluate
    all_data_losses = []
    all_pde_losses  = []

    for batch in val_loader:
        _, metrics = test_step(model, batch, pde, training_cfg, device)
        all_data_losses.append(metrics.data_loss)
        all_pde_losses.append(metrics.pde_loss)

    mean_data = float(np.mean(all_data_losses))
    std_data  = float(np.std(all_data_losses))
    mean_pde  = float(np.mean(all_pde_losses))

    logger.info("=" * 50)
    logger.info(f"Relative L2 Error:  {mean_data:.4f} ± {std_data:.4f}")
    logger.info(f"PDE Residual Loss:  {mean_pde:.4f}")
    logger.info("=" * 50)


if __name__ == '__main__':
    main()
