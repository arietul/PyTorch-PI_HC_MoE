"""
Base model configuration dataclass.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ModelConfig:
    """Base configuration shared by all model types."""
    model: str = 'fno2d'
    n_basis: int = 1   # number of basis functions for the constraint layer
