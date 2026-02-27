"""
Activation function factory.
PyTorch equivalent of the JAX/Equinox activations module.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable


def get_activation(activation: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the activation function corresponding to the given name."""
    activations = {
        'tanh': torch.tanh,
        'gelu': F.gelu,
        'relu': F.relu,
        'silu': F.silu,
        'elu':  F.elu,
    }
    if activation not in activations:
        raise ValueError(
            f"Activation '{activation}' not implemented. "
            f"Choose from: {list(activations.keys())}"
        )
    return activations[activation]


# Alias for API compatibility with JAX version
Activation_Function = get_activation
