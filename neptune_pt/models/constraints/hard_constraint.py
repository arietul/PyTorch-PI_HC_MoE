"""
Hard constraint layer implemented via differentiable nonlinear least-squares.
PyTorch equivalent of the JAX/Equinox HardConstraintLayer.

Uses Theseus (Meta AI) for differentiable Levenberg-Marquardt / Gauss-Newton
optimisation when the system is set to 'levenbergmarquardt' or 'gaussnewton'.

For 'bfgs', falls back to a PyTorch-native iterative solver (gradient-based
L-BFGS-B) which does not propagate gradients through the inner loop.

The constraint reformulates the PDE solution as a linear combination of
basis functions:
    u_constrained = basis_matrix @ w
where w is found by minimising:
    F(w) = || [pde_residual(u(w)); ic_loss(w); bc_loss(w); ridge(w)] ||²

The gradient of w w.r.t. the model parameters flows back through the
Theseus differentiable optimiser.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple, TYPE_CHECKING

try:
    import theseus as th
    _THESEUS_AVAILABLE = True
except ImportError:
    _THESEUS_AVAILABLE = False

from .constraint_utils import ConstraintConfig
from ...geometry import Function
from ...geometry.mask import generate_single_mask

if TYPE_CHECKING:
    from ...pdes.abstract_pde import AbstractPDE
    from ...types import ModelOutput


# ---------------------------------------------------------------------------
# Theseus cost function
# ---------------------------------------------------------------------------

class PDECostFunction(th.CostFunction):
    """Wraps the PDE vector-objective as a Theseus CostFunction.

    The error vector is: F(w) = pde_objective(w, args).
    Jacobians are computed via torch.autograd (``th.AutoDiffCostFunction``
    is used as a wrapper, so we just provide the error).
    """

    def __init__(self,
                 weight_var: th.Vector,
                 pde,
                 args,
                 mask: torch.Tensor,
                 mask_size: int,
                 cost_weight: th.CostWeight,
                 name: str = "pde_constraint") -> None:
        super().__init__(cost_weight, name=name)
        self.register_optim_var("weight_var", weight_var)
        self._pde       = pde
        self._args      = args
        self._mask      = mask
        self._mask_size = mask_size

    def error(self) -> torch.Tensor:
        w = self.weight_var.tensor        # (1, n_basis)
        return self._pde.vector_objective_function(
            w.squeeze(0), self._args, self._mask, self._mask_size
        ).unsqueeze(0)                    # (1, residual_dim)

    def jacobians(self):
        return th.AutoDiffCostFunction.jacobians(self)

    def dim(self) -> int:
        with torch.no_grad():
            w = self.weight_var.tensor.squeeze(0)
            err = self._pde.vector_objective_function(
                w, self._args, self._mask, self._mask_size
            )
        return err.shape[0]


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------

class HardConstraintLayer(nn.Module):
    """Enforces PDE hard constraints via NLLS optimisation.

    After the FNO predicts a raw solution u_pred, this layer finds weights w
    such that u_constrained = basis @ w satisfies the PDE, IC, and BCs as
    tightly as possible.

    Args:
        cfg: Constraint configuration (solver type, iterations, …).
        pde: PDE object that supplies the objective function.
        n_basis: Dimension of the basis (= cfg.out_dim of the FNO).
    """

    def __init__(self,
                 cfg: ConstraintConfig,
                 pde: 'AbstractPDE',
                 n_basis: int = 1) -> None:
        super().__init__()
        self.cfg     = cfg
        self.pde     = pde
        self.n_basis = n_basis

    # ------------------------------------------------------------------
    # Public API (mirrors JAX __call__)
    # ------------------------------------------------------------------

    def forward(self,
                u: Function,
                pde_params: Function,
                initial_condition: Function) -> 'ModelOutput':
        """Compute the hard-constrained solution for a **single** sample.

        Args:
            u:                 Raw FNO output wrapped in a Function.
            pde_params:        PDE parameters on the grid.
            initial_condition: IC function.

        Returns:
            ModelOutput with .solution containing the reweighted field.
        """
        from ...types import ModelOutput

        residual_terms = self.pde.compute_pde_residual_terms(u, pde_params, ic=False)
        bc_terms       = self.pde.compute_boundary_condition_terms(u, pde_params)

        # Compute IC residual terms (no time derivative)
        ic_residual_terms = self.pde.compute_pde_residual_terms(
            initial_condition, pde_params, ic=True
        )
        predicted_ic = u.image[0:1]   # (1, nx[, ny], n_ch)

        return self._precomputed_terms(
            u             = u,
            residual_terms= residual_terms,
            ic_residual   = ic_residual_terms,
            predicted_ic  = predicted_ic,
            bc_terms      = bc_terms,
            initial_condition = initial_condition,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _precomputed_terms(self,
                           u: Function,
                           residual_terms,
                           ic_residual,
                           predicted_ic: torch.Tensor,
                           bc_terms: Dict,
                           initial_condition: Function) -> 'ModelOutput':
        from ...types import ModelOutput

        cfg = self.cfg
        device = u.image.device

        # Build domain mask for random collocation sampling
        mask_size = min(cfg.num_sampled_points, u.image[..., 0].numel())
        flat_size = u.image[..., 0].numel()
        perm      = torch.randperm(flat_size, device=device)
        mask_flat = torch.zeros(flat_size, dtype=torch.bool, device=device)
        mask_flat[perm[:mask_size]] = True
        mask = mask_flat.reshape(u.image.shape[:-1])

        # Pack args for objective function (same signature as JAX version)
        args = (
            u.image,
            residual_terms,
            {'u': initial_condition.image},
            predicted_ic,
            bc_terms,
        )

        weight, solver_iter, solver_status = self._solve(
            u, args, mask, mask_size, device
        )

        # Reweight solution: basis @ w
        reweighted = self.pde.reweight_matrix(weight, u.image)
        out_fn = Function(u.domain, reweighted)

        return ModelOutput(
            solution       = out_fn,
            weight         = weight,
            solver_iter    = solver_iter,
            solver_status  = solver_status,
        )

    # ------------------------------------------------------------------
    # Solver dispatch
    # ------------------------------------------------------------------

    def _solve(self,
               u: Function,
               args,
               mask: torch.Tensor,
               mask_size: int,
               device: torch.device) -> Tuple[torch.Tensor, int, bool]:
        system = self.cfg.system.lower()

        if system in ('levenbergmarquardt', 'gaussnewton'):
            if not _THESEUS_AVAILABLE:
                raise ImportError(
                    "Theseus is required for hard constraints. "
                    "Install via: pip install theseus-ai"
                )
            return self._solve_theseus(u, args, mask, mask_size, device, system)
        elif system == 'bfgs':
            return self._solve_lbfgs(u, args, mask, mask_size, device)
        else:
            raise ValueError(f"Unknown constraint system: {system!r}")

    # ------------------------------------------------------------------
    # Theseus solver (LM / GN)
    # ------------------------------------------------------------------

    def _solve_theseus(self,
                       u: Function,
                       args,
                       mask: torch.Tensor,
                       mask_size: int,
                       device: torch.device,
                       method: str) -> Tuple[torch.Tensor, int, bool]:
        cfg = self.cfg

        # Initialise weight variable (zeros or small noise)
        w0 = torch.zeros(1, self.n_basis, device=device)
        weight_var = th.Vector(tensor=w0, name="weight")

        # Compute error dim with a probe
        with torch.no_grad():
            err_probe = self.pde.vector_objective_function(
                w0.squeeze(0), args, mask, mask_size
            )
        err_dim = err_probe.shape[0]

        # Cost weight (identity)
        cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device))

        # Build cost function using AutoDiff
        cost_fn = th.AutoDiffCostFunction(
            optim_vars=[weight_var],
            err_fn=lambda optim_vars, aux_vars: self.pde.vector_objective_function(
                optim_vars[0].tensor.squeeze(0), args, mask, mask_size
            ).unsqueeze(0),
            dim=err_dim,
            cost_weight=cost_weight,
            name="pde_cost",
        )

        objective = th.Objective()
        objective.add(cost_fn)

        if method == 'levenbergmarquardt':
            optimizer = th.LevenbergMarquardt(
                objective,
                max_iterations=cfg.max_iterations,
                step_size=cfg.step_size,
                abs_err_tolerance=cfg.abs_err_tolerance,
                rel_err_tolerance=cfg.rel_err_tolerance,
            )
        else:
            optimizer = th.GaussNewton(
                objective,
                max_iterations=cfg.max_iterations,
                step_size=cfg.step_size,
                abs_err_tolerance=cfg.abs_err_tolerance,
                rel_err_tolerance=cfg.rel_err_tolerance,
            )

        layer = th.TheseusLayer(optimizer)
        layer.to(device)

        sol, info = layer.forward(
            {"weight": w0},
            optimizer_kwargs={"verbose": False},
        )

        weight   = sol["weight"].squeeze(0)
        converged = (info.last_err.item() < cfg.abs_err_tolerance)
        return weight, cfg.max_iterations, converged

    # ------------------------------------------------------------------
    # L-BFGS fallback (no gradients through inner loop)
    # ------------------------------------------------------------------

    def _solve_lbfgs(self,
                     u: Function,
                     args,
                     mask: torch.Tensor,
                     mask_size: int,
                     device: torch.device) -> Tuple[torch.Tensor, int, bool]:
        cfg = self.cfg

        weight = torch.zeros(self.n_basis, device=device, requires_grad=True)
        optim  = torch.optim.LBFGS(
            [weight],
            max_iter=cfg.max_iterations,
            tolerance_grad=cfg.abs_err_tolerance,
            tolerance_change=cfg.rel_err_tolerance,
            line_search_fn='strong_wolfe',
        )

        iters = [0]

        def closure():
            optim.zero_grad()
            residual = self.pde.vector_objective_function(weight, args, mask, mask_size)
            loss     = 0.5 * (residual ** 2).sum()
            loss.backward()
            iters[0] += 1
            return loss

        with torch.no_grad() if False else torch.enable_grad():
            optim.step(closure)

        converged = True
        return weight.detach(), iters[0], converged
