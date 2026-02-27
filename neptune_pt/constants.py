"""
Global constants and setup functions.
PyTorch equivalent of the JAX constants module.
"""
from enum import Enum
import torch
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
)


class DatasetSplit(Enum):
    TRAIN      = 'train'
    VALIDATION = 'val'
    TEST       = 'test'
    ALL        = 'all'


def setup(use_float64: bool = False) -> None:
    """Configure global PyTorch settings.

    Args:
        use_float64: If True, set default dtype to float64.
                     (Equivalent to JAX_ENABLE_X64 for constraint solvers.)
    """
    if use_float64:
        torch.set_default_dtype(torch.float64)
    else:
        torch.set_default_dtype(torch.float32)

    torch.backends.cuda.matmul.allow_tf32 = True   # faster on Ampere+ GPUs
    torch.backends.cudnn.allow_tf32        = True
