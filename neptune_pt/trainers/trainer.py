"""
Main training-loop orchestrator.
PyTorch equivalent of the JAX/Equinox Trainer.
"""
from __future__ import annotations
import logging
import numpy as np
from pathlib import Path
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from .train_utils import TrainingConfig, train_step, test_step
from .optimizers import construct_optimizer
from .checkpointing import save_checkpoint, load_checkpoint
from .metrics import MetricsLogger
from ..datasets import DatasetConfig, get_dataloaders
from ..models import get_model
from ..pdes.abstract_pde import AbstractPDE
from ..types import LoggingMetrics

INFO = logging.getLogger(__name__).info


class Trainer:
    """Orchestrates data loading, model construction, and training.

    Args:
        model_cfg:    FNO2DConfig / FNO3DConfig (includes constraint / MoE sub-cfg).
        dataset_cfg:  DatasetConfig.
        training_cfg: TrainingConfig.
        pde:          AbstractPDE instance.
        callbacks:    List of callables invoked after each log step.
        finish_callbacks: Invoked at the end of training.
        logger:       Optional MetricsLogger (created if None).
        ckpt_dir:     Directory to save checkpoints.
    """

    def __init__(self,
                 model_cfg,
                 dataset_cfg: DatasetConfig,
                 training_cfg: TrainingConfig,
                 pde: AbstractPDE,
                 callbacks: List[Callable] = None,
                 finish_callbacks: List[Callable] = None,
                 logger: Optional[MetricsLogger] = None,
                 ckpt_dir: str = './checkpoints') -> None:

        self.model_cfg    = model_cfg
        self.dataset_cfg  = dataset_cfg
        self.training_cfg = training_cfg
        self.pde          = pde
        self.callbacks    = callbacks or []
        self.finish_callbacks = finish_callbacks or []
        self.ckpt_dir     = ckpt_dir

        self.device = torch.device(training_cfg.device)
        torch.manual_seed(training_cfg.seed)

        # Logger
        self.logger = logger or MetricsLogger(
            project='pytorch-pi-hc-moe',
            pde_name=pde.name,
            model_cfg=model_cfg,
            train_cfg=training_cfg,
            dataset_cfg=dataset_cfg,
        )

        self.step  = 0
        self.epoch = 0
        self._best_val_loss = float('inf')

        self._setup()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        # Data
        self.train_loader, self.val_loader = get_dataloaders(self.dataset_cfg)
        INFO(f'Training batches:   {len(self.train_loader)}')
        INFO(f'Validation batches: {len(self.val_loader)}')

        # Model – infer in_dim from first batch
        sample_batch = next(iter(self.train_loader))
        sample       = {k: v[0].to(self.device) for k, v in sample_batch.items()}
        mi, _        = self.pde.process_input(sample)

        self.model = get_model(self.model_cfg, self.pde, mi).to(self.device)
        INFO(f'Model parameters: {sum(p.numel() for p in self.model.parameters()):,}')

        # Optimiser
        self.optimizer, self.scheduler = construct_optimizer(
            self.model,
            self.training_cfg.optimizer,
            num_epochs=self.training_cfg.num_epochs,
            steps_per_epoch=len(self.train_loader),
        )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        INFO('Begin Training.')
        cfg = self.training_cfg

        for _ in range(self.epoch, cfg.num_epochs):
            if cfg.max_steps != -1 and self.step >= cfg.max_steps:
                break
            self._run_epoch()
            self.logger.next_epoch()
            self.epoch += 1

        self._cleanup()
        INFO('Done Training!')

    def _run_epoch(self) -> None:
        cfg = self.training_cfg
        pbar = tqdm(self.train_loader,
                    desc=f'Epoch {self.epoch}',
                    disable=not cfg.use_tqdm)

        for batch in pbar:
            if self.step % cfg.log_every_n_steps == 0:
                self._log_step()

            loss, metrics = train_step(
                self.model, self.optimizer, batch,
                self.pde, cfg, self.device,
            )

            if self.scheduler is not None:
                self.scheduler.step()

            pbar.set_description(
                f'Loss: {loss:.4f} | IC: {metrics.ic_loss:.4f} | '
                f'Data: {metrics.data_loss:.4f} | PDE: {metrics.pde_loss:.4f}'
            )

            self.logger.add('training/loss',     loss)
            self.logger.add('training/grad',     metrics.grad_norm)
            self.logger.add('loss/ic',           metrics.ic_loss)
            self.logger.add('loss/pde',          metrics.pde_loss)
            self.logger.add('error',             metrics.data_loss)
            self.logger.commit(step=self.step, ignore_zeros=True)

            self.step += 1
            if cfg.max_steps != -1 and self.step >= cfg.max_steps:
                return

    def _validation(self) -> float:
        cfg = self.training_cfg
        losses = []
        pbar = tqdm(self.val_loader,
                    desc=f'Step {self.step} (Validation)',
                    leave=False,
                    disable=not cfg.use_tqdm)

        for batch in pbar:
            loss, metrics = test_step(self.model, batch, self.pde, cfg, self.device)
            losses.append(metrics.data_loss)
            self.logger.add('val/error',    metrics.data_loss)
            self.logger.add('val/loss/ic',  metrics.ic_loss)
            self.logger.add('val/loss/pde', metrics.pde_loss)

        avg = float(np.mean(losses))
        self.logger.add('val/error', avg)
        self.logger.commit()
        return avg

    def _log_step(self) -> None:
        val_loss  = self._validation()
        best      = val_loss < self._best_val_loss
        self._best_val_loss = min(self._best_val_loss, val_loss)

        if self.training_cfg.save_checkpoints:
            save_checkpoint(
                self.model, self.optimizer,
                epoch=self.epoch, step=self.step,
                loss=val_loss, ckpt_dir=self.ckpt_dir,
                best=best, scheduler=self.scheduler,
            )

        # Run visualisation / IO callbacks
        for fn in self.callbacks:
            fn()

    def _cleanup(self) -> None:
        for fn in self.finish_callbacks:
            fn()
        if self.logger.has_uncommitted:
            self._log_step()
        self.logger.end()

    # ------------------------------------------------------------------
    # Resume from checkpoint
    # ------------------------------------------------------------------

    def restore(self, path: str) -> None:
        """Restore model and optimizer state from ``path``."""
        state = load_checkpoint(
            path, self.model, self.optimizer, self.scheduler,
            device=str(self.device),
        )
        self.epoch = state['epoch']
        self.step  = state['step']
        INFO(f'Restored checkpoint: epoch={self.epoch}, step={self.step}')
