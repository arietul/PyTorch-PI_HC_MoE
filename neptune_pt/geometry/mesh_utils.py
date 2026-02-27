"""
Geometric transformations: boundary conditions, interior extraction, grid conversion.
PyTorch equivalent of the JAX mesh_utils module.
"""
from __future__ import annotations
import typing
import torch

from .grid import SparseGrid, DenseGrid
from .function import Function
from .utils import Dimension

Geometry_T = typing.Union[Function, SparseGrid, DenseGrid]
Dense_T = typing.Union[DenseGrid, Function]


# ---------------------------------------------------------------------------
# Initial condition (left boundary in time)
# ---------------------------------------------------------------------------

def initial_condition(o: Geometry_T) -> Geometry_T:
    return left_boundary_condition(o, dim=Dimension.t)


# ---------------------------------------------------------------------------
# Left / lower boundary conditions
# ---------------------------------------------------------------------------

def left_boundary_condition(o: Geometry_T, dim: Dimension) -> Geometry_T:
    if isinstance(o, SparseGrid):
        return _left_bc_sparse(o, dim)
    elif isinstance(o, DenseGrid):
        return _left_bc_dense(o, dim)
    elif isinstance(o, Function):
        return _left_bc_function(o, dim)
    elif isinstance(o, torch.Tensor):
        return _left_bc_dense(DenseGrid(o), dim).grid
    raise TypeError(f"Unsupported type: {type(o)}")


def _left_bc_sparse(o: SparseGrid, dim: Dimension) -> SparseGrid:
    temporal = o.temporal
    spatial = list(o.spatial)
    if dim == Dimension.t:
        temporal = temporal[[0]]
    else:
        idx = dim.value - 1
        spatial[idx] = spatial[idx][[0]]
    return SparseGrid(temporal, *spatial)


def _left_bc_dense(o: DenseGrid, dim: Dimension) -> DenseGrid:
    grid = o.grid.select(dim.value, 0).unsqueeze(dim.value)
    return DenseGrid(grid)


def _left_bc_function(o: Function, dim: Dimension) -> Function:
    domain = left_boundary_condition(o.domain, dim)
    image = o.image.select(dim.value, 0).unsqueeze(dim.value)
    return Function(domain, image)


# ---------------------------------------------------------------------------
# Right / upper boundary conditions
# ---------------------------------------------------------------------------

def right_boundary_condition(o: Geometry_T, dim: Dimension) -> Geometry_T:
    if isinstance(o, SparseGrid):
        return _right_bc_sparse(o, dim)
    elif isinstance(o, DenseGrid):
        return _right_bc_dense(o, dim)
    elif isinstance(o, Function):
        return _right_bc_function(o, dim)
    elif isinstance(o, torch.Tensor):
        return _right_bc_dense(DenseGrid(o), dim).grid
    raise TypeError(f"Unsupported type: {type(o)}")


def _right_bc_sparse(o: SparseGrid, dim: Dimension) -> SparseGrid:
    temporal = o.temporal
    spatial = list(o.spatial)
    if dim == Dimension.t:
        temporal = temporal[[-1]]
    else:
        idx = dim.value - 1
        spatial[idx] = spatial[idx][[-1]]
    return SparseGrid(temporal, *spatial)


def _right_bc_dense(o: DenseGrid, dim: Dimension) -> DenseGrid:
    grid = o.grid.select(dim.value, -1).unsqueeze(dim.value)
    return DenseGrid(grid)


def _right_bc_function(o: Function, dim: Dimension) -> Function:
    domain = right_boundary_condition(o.domain, dim)
    image = o.image.select(dim.value, -1).unsqueeze(dim.value)
    return Function(domain, image)


# ---------------------------------------------------------------------------
# Interior (strip first and last along every spatial-temporal axis)
# ---------------------------------------------------------------------------

def interior(o: typing.Union[Geometry_T, torch.Tensor]) -> Geometry_T:
    if isinstance(o, SparseGrid):
        return _interior_sparse(o)
    elif isinstance(o, DenseGrid):
        return _interior_dense(o)
    elif isinstance(o, Function):
        return _interior_function(o)
    elif isinstance(o, torch.Tensor):
        return _interior_dense(DenseGrid(o)).grid
    return None


def _interior_sparse(o: SparseGrid) -> SparseGrid:
    temporal = o.temporal[1:-1]
    spatial = [s[1:-1] for s in o.spatial]
    return SparseGrid(temporal, *spatial)


def _interior_dense(o: DenseGrid) -> DenseGrid:
    grid = o.grid
    ndim_spatial = grid.ndim - 1  # last dim is coordinate channel
    slices = [slice(1, -1)] * ndim_spatial + [slice(None)]
    return DenseGrid(grid[slices])


def _interior_function(o: Function) -> Function:
    domain = interior(o.domain)
    image = o.image
    ndim_spatial = image.ndim - 1
    slices = [slice(1, -1)] * ndim_spatial + [slice(None)]
    return Function(domain, image[slices])


# ---------------------------------------------------------------------------
# Convert sparse grid to dense meshgrid
# ---------------------------------------------------------------------------

def to_dense(o: Geometry_T) -> Dense_T:
    if isinstance(o, SparseGrid):
        return _to_dense_sparse(o)
    elif isinstance(o, DenseGrid):
        return o
    elif isinstance(o, Function):
        return Function(to_dense(o.domain), o.image)
    return None


def _to_dense_sparse(o: SparseGrid) -> DenseGrid:
    arrays = [o.temporal] + list(o.spatial)
    mesh = torch.meshgrid(*arrays, indexing='ij')
    grid = torch.stack(mesh, dim=-1)
    return DenseGrid(grid)
