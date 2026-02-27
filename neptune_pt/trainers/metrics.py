"""
Metrics logging via Weights & Biases.
PyTorch equivalent of the JAX MetricsLogger.
"""
from __future__ import annotations
from typing import Dict, Optional, Any
import logging

_logger = logging.getLogger(__name__)


class MetricsLogger:
    """Accumulates metrics and logs them to W&B at commit time.

    Falls back to standard Python logging if W&B is not installed.
    """

    def __init__(self,
                 project: str,
                 pde_name: str,
                 model_cfg,
                 train_cfg,
                 dataset_cfg,
                 run_name: Optional[str] = None,
                 entity: Optional[str] = None,
                 use_wandb: bool = True) -> None:
        self._metrics: Dict[str, float] = {}
        self._count:   Dict[str, int]   = {}
        self.epoch     = 0
        self.has_uncommitted = False
        self._use_wandb = False

        if use_wandb:
            try:
                import wandb
                wandb.init(
                    project=project,
                    name=run_name,
                    entity=entity,
                    config={
                        'pde':     pde_name,
                        'model':   vars(model_cfg) if hasattr(model_cfg, '__dict__') else str(model_cfg),
                        'train':   vars(train_cfg) if hasattr(train_cfg, '__dict__') else str(train_cfg),
                        'dataset': vars(dataset_cfg) if hasattr(dataset_cfg, '__dict__') else str(dataset_cfg),
                    },
                )
                self._wandb     = wandb
                self._use_wandb = True
            except ImportError:
                _logger.warning("wandb not installed – logging to stdout only.")

    def add(self, key: str, value: Any) -> None:
        """Accumulate a metric value (averages over multiple calls before commit)."""
        if isinstance(value, (int, float)):
            self._metrics[key] = self._metrics.get(key, 0.0) + value
            self._count[key]   = self._count.get(key, 0) + 1
            self.has_uncommitted = True

    def __getitem__(self, key: str) -> float:
        return self._metrics.get(key, 0.0)

    def commit(self, step: Optional[int] = None, ignore_zeros: bool = False) -> None:
        """Log accumulated averages and reset."""
        averaged = {}
        for k, v in self._metrics.items():
            n = self._count.get(k, 1)
            avg = v / n if n > 0 else v
            if not (ignore_zeros and avg == 0.0):
                averaged[k] = avg

        if self._use_wandb:
            self._wandb.log(averaged, step=step)
        else:
            _logger.info("Step %s | %s", step,
                         "  ".join(f"{k}={v:.4f}" for k, v in averaged.items()))

        self._metrics.clear()
        self._count.clear()
        self.has_uncommitted = False

    def log_solver_info(self,
                         solver_statuses,
                         solver_iters,
                         solver_weights) -> None:
        """Log constraint-solver statistics."""
        if solver_iters is not None:
            import torch
            if hasattr(solver_iters, 'float'):
                self.add('solver/iters', float(solver_iters.float().mean()))
        if solver_statuses is not None:
            if hasattr(solver_statuses, 'float'):
                self.add('solver/converged', float(solver_statuses.float().mean()))

    def next_epoch(self) -> None:
        self.epoch += 1

    def end(self) -> None:
        if self._use_wandb:
            self._wandb.finish()
