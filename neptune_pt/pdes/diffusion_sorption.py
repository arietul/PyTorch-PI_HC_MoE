"""
1-D Diffusion-Sorption PDE.
PyTorch equivalent of the JAX/Equinox DiffusionSorption1D.

Physical model:
    R(u) * du/dt = D * d²u/dx²
where the retardation factor R depends on u (nonlinear).

Boundary conditions:
    u(t, 0)   = 1          (Dirichlet left)
    u(t, 1)   = D * du/dx  (flux right)
"""
from __future__ import annotations
import typing
from functools import partial

import torch

from .abstract_pde import AbstractPDE
from .finite_differences import fdm_first_order_derivative
from ..geometry import SparseGrid, Function
from ..geometry import mesh_utils as mu


class DiffusionSorption1D(AbstractPDE):
    """1-D Diffusion-Sorption PDE solver."""

    name: str = 'Diffusion-Sorption1D'

    # Physical constants (fixed in the paper)
    D: float = 5e-4
    por: float = 0.29       # porosity phi
    rho_s: float = 2880.0   # bulk density
    k_f: float = 3.5e-4
    n_f: float = 0.874

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def process_input(self, input_dict: typing.Dict[str, torch.Tensor]):
        """Convert raw data dict into (ModelInput, Function).

        Expects keys: D, phi, rho_s, n_f, k, u, x, t.
        All tensors should already be on the desired device.
        """
        from ..types import ModelInput

        # Scalar PDE parameters (may be 0-d tensors)
        D     = input_dict['D']
        phi   = input_dict['phi']
        rho_s = input_dict['rho_s']
        n_f   = input_dict['n_f']
        k     = input_dict['k']

        u_raw = input_dict['u']   # (nt, nx) or (nt, nx, 1)
        x     = input_dict['x']   # (nx,)
        t     = input_dict['t']   # (nt,)

        # Normalise coordinates to [0, 1]
        x_norm = x / x.max()
        t_norm = t / t.max()

        # Build grids
        sparse_grid      = SparseGrid(t,      x)
        sparse_grid_norm = SparseGrid(t_norm, x_norm)
        dense_grid       = mu.to_dense(sparse_grid)
        dense_grid_norm  = mu.to_dense(sparse_grid_norm)

        # Ensure u is 3-D: (nt, nx, 1)
        if u_raw.ndim == 2:
            u_raw = u_raw.unsqueeze(-1)

        pde_sol = Function(dense_grid_norm, u_raw)

        # Broadcast PDE parameters to grid shape (nt, nx, n_params)
        params_shape = dense_grid.shape[:-1]   # (nt, nx)
        pde_params = self._broadcast_pde_params(D, phi, rho_s, n_f, k, params_shape)
        pde_params_fn = Function(dense_grid, pde_params)

        ic = mu.initial_condition(pde_sol)

        model_input = ModelInput(
            domain=dense_grid_norm,
            pde_param=pde_params_fn,
            initial_condition=ic,
        )
        return model_input, pde_sol

    def _broadcast_pde_params(self, D, phi, rho_s, n_f, k, grid_shape):
        device = D.device if isinstance(D, torch.Tensor) else torch.device('cpu')
        params = torch.stack([
            D.float().reshape(()),
            phi.float().reshape(()),
            rho_s.float().reshape(()),
            n_f.float().reshape(()),
            k.float().reshape(()),
        ]).to(device)   # (5,)
        params = params.reshape(1, 1, 5)
        params = params.expand(*grid_shape, 5)
        return params

    # ------------------------------------------------------------------
    # Boundary conditions
    # ------------------------------------------------------------------

    def compute_boundary_condition_terms(
            self,
            u: Function,
            pde_params: Function) -> typing.Dict[str, torch.Tensor]:
        domain = u.domain.grid     # (nt, nx, ndim)
        img    = u.image           # (nt, nx, 1)
        u_dx   = fdm_first_order_derivative(img, domain, axis=1)
        return dict(
            left    = img[1:, 0],      # (nt-1, 1)  skip t=0
            right_u  = img[1:, -1],
            right_dx = u_dx[1:, -1],
        )

    def compute_boundary_conditions(
            self,
            terms: typing.Dict[str, torch.Tensor]):
        left_u = terms['left']
        left_bc = left_u - 1.0

        right_u  = terms['right_u']
        right_dx = terms['right_dx']
        right_bc = right_u - self.D * right_dx

        return (left_bc, right_bc)

    # ------------------------------------------------------------------
    # PDE residual
    # ------------------------------------------------------------------

    def compute_pde_residual_terms(
            self,
            u: Function,
            pde_params: Function,
            ic: bool = False) -> typing.Dict[str, torch.Tensor]:
        domain = pde_params.domain.grid   # (nt, nx, ndim)
        img    = u.image                  # (nt, nx, 1)

        if not ic:
            u_dt = fdm_first_order_derivative(img, domain, axis=0)
        else:
            u_dt = torch.zeros_like(img)

        u_dx  = fdm_first_order_derivative(img, domain, axis=1)
        u_dxx = fdm_first_order_derivative(u_dx, domain,  axis=1)

        return dict(u=img, u_dx=u_dx, u_dxx=u_dxx, u_dt=u_dt)

    def compute_pde_residual(
            self,
            terms: typing.Dict[str, torch.Tensor]):
        u     = terms['u']
        u_dxx = terms['u_dxx']
        u_dt  = terms['u_dt']

        safe_u = torch.where(u > 0, u, torch.zeros_like(u))
        retardation = (
            1.0
            + ((1 - self.por) / self.por)
            * self.rho_s
            * self.k_f
            * self.n_f
            * torch.where(
                u > 0,
                torch.pow(safe_u + 1e-6, self.n_f - 1),
                torch.full_like(u, 1e-6 ** (self.n_f - 1)),
            )
        )
        lhs = u_dt - (self.D / retardation) * u_dxx
        rhs = torch.zeros_like(lhs)
        return lhs, rhs

    # ------------------------------------------------------------------
    # NLLS objective (used by the hard constraint layer)
    # ------------------------------------------------------------------

    def vector_objective_function(self,
                                  weight: torch.Tensor,
                                  args) -> torch.Tensor:
        (_, sampled_residual_terms, initial_condition,
         predicted_ic, boundary_condition_terms) = args

        # Reweight each term
        sampled_residual_terms = {
            k: self.reweight_matrix(weight, v)
            for k, v in sampled_residual_terms.items()
        }
        predicted_ic = self.reweight_matrix(weight, predicted_ic)
        boundary_condition_terms = {
            k: self.reweight_matrix(weight, v)
            for k, v in boundary_condition_terms.items()
        }

        # Residual loss
        lhs, rhs = self.compute_pde_residual(sampled_residual_terms)
        residual_loss = (lhs - rhs).reshape(-1)

        # IC loss (normalised)
        ic_true = initial_condition['u']
        ic_loss = (predicted_ic - ic_true).reshape(-1) / (ic_true.reshape(-1) + 1e-8)

        # Boundary condition losses
        bcs = self.compute_boundary_conditions(boundary_condition_terms)
        bc_losses = [bc.reshape(-1) for bc in bcs]

        # Ridge regularisation
        ridge_weight = 1e-4
        ridge_loss = ridge_weight * weight.reshape(-1)

        return torch.cat([residual_loss, ic_loss, *bc_losses, ridge_loss])
