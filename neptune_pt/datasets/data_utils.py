"""
Dataset configuration and common utilities.
PyTorch equivalent of the JAX data_utils module.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any


@dataclass
class DatasetConfig:
    """Configuration for data loading.

    Attributes:
        name:        Dataset identifier ('navier-stokes' or 'diffusion-sorption').
        batch_size:  Samples per mini-batch.
        data_root:   Root directory (or HDF5 / NumPy file path).
        train_frac:  Fraction of data used for training (remainder = validation).
        num_workers: DataLoader worker processes.
        prefetch:    Number of batches to pre-fetch.
    """
    name:         str
    batch_size:   int
    data_root:    str
    train_frac:   float                  = 0.8
    num_workers:  int                    = 0
    prefetch:     int                    = 4
    # Grid / time window configuration
    t:            Optional[float]        = None
    grid_shape:   Optional[Tuple[int]]   = None
    trange:       Tuple[float, float]    = (None, None)
    xrange:       Tuple[float, float]    = (None, None)
    yrange:       Tuple[float, float]    = (None, None)
