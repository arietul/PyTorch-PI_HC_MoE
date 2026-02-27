"""
2-D Navier-Stokes in vorticity formulation.
PyTorch equivalent of the JAX/Equinox NavierStokes2D.

PDE (vorticity form):
    dw/dt + u·∇w = (1/Re) * Δw + f(x,y,t)

where w is the vorticity, u = (u_x, u_y) is the divergence-free velocity
recovered from w via the stream-function:
    u_x =  dψ/dy,  u_y = -dψ/dx,  -Δψ = w
"""
from __future__ import annotations
import typing
from typing import Dict
from functools import partial

import torch
import torch.nn.functional as F

from .abstract_pde import AbstractPDE
from ..geometry import SparseGrid, Function
from ..geometry import mesh_utils as mu


class NavierStokes2D(AbstractPDE):
    """2-D Navier-Stokes PDE (vorticity formulation, Re = 10 000)."""

    name: str = 'Navier-Stokes2D'

    Re: float = 1e4

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def process_input(self, input_dict: typing.Dict[str, torch.Tensor]):
        from ..types import ModelInput

        reynolds_no = input_dict['reynolds_no']
        u_np        = input_dict['u']       # (nt, nx, ny) or (nt, nx, ny, 1)
        t           = input_dict['t']
        x           = input_dict['x']
        y           = input_dict['y']

        if u_np.ndim == 3:
            u_np = u_np.unsqueeze(-1)        # (nt, nx, ny, 1)

        grid      = mu.to_dense(SparseGrid(t, x, y))
        pde_sol   = Function(grid, u_np)

        pde_params_data = self._broadcast_pde_params(reynolds_no, grid.shape[:-1])
        pde_params      = Function(grid, pde_params_data)

        ic = mu.initial_condition(pde_sol)
        model_input = ModelInput(
            domain=grid,
            pde_param=pde_params,
            initial_condition=ic,
        )
        return model_input, pde_sol

    def _broadcast_pde_params(self, reynolds_no, grid_shape):
        device = (reynolds_no.device
                  if isinstance(reynolds_no, torch.Tensor)
                  else torch.device('cpu'))
        re = torch.as_tensor(reynolds_no, dtype=torch.float32, device=device)
        re = re.reshape(1, 1, 1)
        re = re.expand(*grid_shape, 1)
        return re

    # ------------------------------------------------------------------
    # Spectral velocity recovery
    # ------------------------------------------------------------------

    def _wavenumbers(self, nx: int, ny: int, device: torch.device):
        kx = torch.fft.fftfreq(nx, device=device) * nx * 2 * torch.pi
        ky = torch.fft.fftfreq(ny, device=device) * ny * 2 * torch.pi
        kx = kx[:, None].expand(nx, ny)
        ky = ky[None, :].expand(nx, ny)
        delta = kx ** 2 + ky ** 2
        delta[0, 0] = 1.0   # avoid division by zero
        return kx, ky, delta

    def _velocity_from_vorticity(self,
                                  w: torch.Tensor,
                                  kx: torch.Tensor,
                                  ky: torch.Tensor,
                                  delta: torch.Tensor):
        """Recover (u_x, u_y) from vorticity w via spectral method.

        w: (nx, ny)  -> u_x, u_y: (nx, ny)
        """
        w_hat = torch.fft.fft2(w)
        # stream function ψ: -Δψ = w  =>  ψ_hat = w_hat / Δ
        # u_x =  dψ/dy  =>  u_x_hat = i*ky * ψ_hat
        # u_y = -dψ/dx  =>  u_y_hat = -i*kx * ψ_hat
        psi_hat = w_hat / delta
        u_x = torch.fft.irfft2(1j * ky * psi_hat, s=w.shape)
        u_y = torch.fft.irfft2(-1j * kx * psi_hat, s=w.shape)
        # irfft2 expects the last dimension to be the rfft size;
        # use fft2 / ifft2 to stay consistent with complex full spectrum.
        u_x = torch.real(torch.fft.ifft2(1j * ky * psi_hat))
        u_y = torch.real(torch.fft.ifft2(-1j * kx * psi_hat))
        return u_x, u_y

    # ------------------------------------------------------------------
    # Boundary conditions (periodic – no explicit BCs for NS)
    # ------------------------------------------------------------------

    def compute_boundary_condition_terms(
            self,
            u: Function,
            pde_params: Function) -> Dict[str, torch.Tensor]:
        return dict(ux=torch.zeros_like(u.image))

    def compute_boundary_conditions(self, terms: Dict[str, torch.Tensor]):
        return torch.zeros_like(terms['ux'])

    # ------------------------------------------------------------------
    # PDE residual terms
    # ------------------------------------------------------------------

    def compute_pde_residual_terms(
            self,
            u: Function,
            pde_params: Function,
            ic: bool = False) -> typing.Union[Dict[str, torch.Tensor],
                                              typing.Tuple]:
        w = u.image           # (nt, nx, ny, 1)
        nt, nx, ny, _ = w.shape
        device = w.device

        kx, ky, delta = self._wavenumbers(nx, ny, device)

        # Squeeze channel dim for spectral ops -> (nt, nx, ny)
        w_sq = w[..., 0]

        # Compute per-timestep quantities
        ux_list, uy_list, wx_list, wy_list, wlap_list = [], [], [], [], []

        for i in range(nt):
            wi = w_sq[i]                                       # (nx, ny)
            ux_i, uy_i = self._velocity_from_vorticity(wi, kx, ky, delta)

            # Gradients via central differences (torch.gradient)
            dw = torch.gradient(wi, dim=[0, 1])
            wx_i  = dw[0]
            wy_i  = dw[1]

            # Laplacian in spectral space
            wi_hat  = torch.fft.fft2(wi)
            wlap_i  = torch.real(torch.fft.ifft2(-(kx**2 + ky**2) * wi_hat))

            ux_list.append(ux_i)
            uy_list.append(uy_i)
            wx_list.append(wx_i)
            wy_list.append(wy_i)
            wlap_list.append(wlap_i)

        def _stack(lst):
            return torch.stack(lst, dim=0).unsqueeze(-1)   # (nt, nx, ny, 1)

        terms = dict(
            ux   = _stack(ux_list),
            uy   = _stack(uy_list),
            wx   = _stack(wx_list),
            wy   = _stack(wy_list),
            wlap = _stack(wlap_list),
        )

        if ic:
            return terms

        # Time derivative via finite differences
        t_grid = u.domain.grid[..., 0]   # (nt, nx, ny)
        dt = (t_grid.max() - t_grid.min()) / (nt - 1)
        wt = torch.gradient(w_sq, dim=0)[0] / dt
        terms["wt"] = wt.unsqueeze(-1)

        rhs = torch.zeros_like(w)
        return terms, rhs

    def compute_pde_residual_lhs(self,
                                  lhs: Dict[str, torch.Tensor],
                                  Re: float) -> torch.Tensor:
        Dw = lhs["ux"] * lhs["wx"] + lhs["uy"] * lhs["wy"]
        return lhs["wt"] + Dw - lhs["wlap"] / Re

    def compute_pde_residual(self, terms) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        lhs_dict, rhs = terms
        lhs = self.compute_pde_residual_lhs(lhs_dict, self.Re)
        return lhs, rhs

    # ------------------------------------------------------------------
    # NLLS objective
    # ------------------------------------------------------------------

    def vector_objective_function(self,
                                  weight: torch.Tensor,
                                  args,
                                  mask: torch.Tensor,
                                  mask_size: int) -> torch.Tensor:
        sol, residual_terms, ic, predicted_ic, boundary_condition_terms = args
        lhs_dict, rhs = residual_terms

        # Reweight
        lhs_dict = {k: self.reweight_matrix(weight, v) for k, v in lhs_dict.items()}

        # Add IC derivatives (linearise around IC)
        lhs_dict["ux"]   = lhs_dict["ux"]   + ic["ux"]
        lhs_dict["uy"]   = lhs_dict["uy"]   + ic["uy"]
        lhs_dict["wx"]   = lhs_dict["wx"]   + ic["wx"]
        lhs_dict["wy"]   = lhs_dict["wy"]   + ic["wy"]
        lhs_dict["wlap"] = lhs_dict["wlap"] + ic["wlap"]

        lhs, rhs = self.compute_pde_residual(terms=(lhs_dict, rhs))

        # Apply mask
        lhs_flat = lhs.reshape(-1)
        rhs_flat = rhs.reshape(-1)
        mask_flat = mask.reshape(-1)
        idx = torch.where(mask_flat)[0][:mask_size]
        lhs_m = lhs_flat[idx]
        rhs_m = rhs_flat[idx]

        ridge_weight = 1e-4
        return torch.cat([
            (lhs_m - rhs_m),
            ridge_weight * weight.reshape(-1),
        ])
