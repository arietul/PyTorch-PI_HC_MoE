"""
Abstract base class defining the API every PDE must satisfy.
PyTorch equivalent of the JAX/Equinox AbstractPDE.
"""
from __future__ import annotations
import typing
from abc import ABC, abstractmethod
import torch

from ..geometry import Function


class AbstractPDE(ABC):
    """Base class for PDE specifications used in physics-informed training.

    Every concrete PDE subclass must implement:
      - process_input
      - compute_boundary_condition_terms
      - compute_boundary_conditions
      - compute_pde_residual_terms
      - compute_pde_residual
      - vector_objective_function
    """

    name: str = 'AbstractPDE'

    # ------------------------------------------------------------------
    # Helper shared across PDEs
    # ------------------------------------------------------------------

    def reweight_matrix(self,
                        weight: torch.Tensor,
                        matrix: torch.Tensor) -> torch.Tensor:
        """Apply basis weights: (n x k) @ (k,) -> (n, 1)."""
        out = matrix @ weight          # (..., n_basis) @ (n_basis,) -> (...)
        return out.unsqueeze(-1)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def process_input(self, input_dict: typing.Dict[str, torch.Tensor]):
        """Convert a raw data dictionary into (ModelInput, Function) pair."""

    @abstractmethod
    def compute_boundary_condition_terms(
            self,
            u: Function,
            pde_params: Function) -> typing.Dict[str, torch.Tensor]:
        """Extract boundary-relevant quantities from solution ``u``."""

    @abstractmethod
    def compute_boundary_conditions(
            self,
            terms: typing.Dict[str, torch.Tensor]):
        """Compute boundary condition residuals from extracted terms."""

    @abstractmethod
    def compute_pde_residual_terms(
            self,
            u: Function,
            pde_params: Function,
            ic: bool = False) -> typing.Dict[str, torch.Tensor]:
        """Compute all partial-derivative quantities needed for the PDE residual."""

    @abstractmethod
    def compute_pde_residual(
            self,
            terms) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Return (lhs, rhs) tensors whose difference is the PDE residual."""

    @abstractmethod
    def vector_objective_function(self,
                                  weight: torch.Tensor,
                                  args) -> torch.Tensor:
        """Return the vector of residuals for the NLLS constraint problem."""

    def scalar_objective_function(self, weight: torch.Tensor, *args) -> torch.Tensor:
        """L2 norm of the vector objective (scalar loss)."""
        return torch.linalg.norm(self.vector_objective_function(weight, *args))
