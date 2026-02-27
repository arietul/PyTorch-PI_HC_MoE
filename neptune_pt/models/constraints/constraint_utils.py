"""
Configuration for the hard constraint layer.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass(frozen=True)
class ConstraintConfig:
    """Configuration for the hard constraint layer.

    Attributes:
        system: Optimisation backend. One of:
            'none'                – no constraint (soft loss only)
            'levenbergmarquardt'  – Theseus Levenberg-Marquardt NLLS solver
            'gaussnewton'         – Theseus Gauss-Newton NLLS solver
            'bfgs'                – SciPy-backed BFGS (no gradients through solver)
        num_sampled_points: Number of random collocation points sampled per step.
        max_iterations:     Maximum solver iterations.
        step_size:          Step-size / damping for iterative solvers.
        mask_boundary_conditions: Whether to include BCs in the constraint objective.
        abs_err_tolerance:  Absolute error tolerance for convergence.
        rel_err_tolerance:  Relative error tolerance for convergence.
    """
    system:                  Literal['none', 'levenbergmarquardt',
                                     'gaussnewton', 'bfgs'] = 'none'
    num_sampled_points:      int   = 10000
    max_iterations:          int   = 50
    step_size:               float = 0.1
    mask_boundary_conditions: bool  = True
    abs_err_tolerance:       float = 1e-6
    rel_err_tolerance:       float = 1e-4
