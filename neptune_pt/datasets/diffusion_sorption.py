"""
Diffusion-Sorption 1D dataset (PyTorch DataLoader version).
Original data comes from PDEBench (HDF5 format).

Each sample contains:
  u  – solution field  (nt, nx)
  x  – spatial grid    (nx,)
  t  – temporal grid   (nt,)
  D, phi, rho_s, n_f, k – scalar PDE parameters

The PDEBench HDF5 layout expected:
  /0000/data   – (n_samples, nt, nx)  solution
  /x-coordinate – (nx,)
  /t-coordinate – (nt,)
  Scalar parameters are either global attributes or per-sample datasets.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from .data_utils import DatasetConfig


class DiffusionSorption1DDataset(Dataset):
    """PyTorch Dataset for the 1-D Diffusion-Sorption PDE.

    Args:
        data_root: Path to the HDF5 or NumPy data file.
        split:     'train' or 'val'.
        train_frac: Fraction of samples used for training.
    """

    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 train_frac: float = 0.8) -> None:
        super().__init__()
        self._split      = split
        self._train_frac = train_frac
        self._load(data_root)

    def _load(self, data_root: str) -> None:
        path = Path(data_root)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        if path.suffix in ('.h5', '.hdf5'):
            self._load_hdf5(path)
        elif path.suffix == '.npz':
            self._load_npz(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def _load_hdf5(self, path: Path) -> None:
        try:
            import h5py
        except ImportError:
            raise ImportError("h5py is required for HDF5 datasets: pip install h5py")

        with h5py.File(path, 'r') as f:
            # Typical PDEBench layout
            keys = list(f.keys())
            sample_keys = [k for k in keys if k.isdigit()]

            u_list, D_list, phi_list, rhos_list, nf_list, k_list = ([] for _ in range(6))
            for sk in sorted(sample_keys):
                g = f[sk]
                u_list.append(g['data'][()])
                D_list.append(float(g.attrs.get('D', 5e-4)))
                phi_list.append(float(g.attrs.get('phi', 0.29)))
                rhos_list.append(float(g.attrs.get('rho_s', 2880.)))
                nf_list.append(float(g.attrs.get('n_f', 0.874)))
                k_list.append(float(g.attrs.get('k', 3.5e-4)))

            self.u     = np.stack(u_list, axis=0).astype(np.float32)
            self.D     = np.array(D_list,    dtype=np.float32)
            self.phi   = np.array(phi_list,  dtype=np.float32)
            self.rho_s = np.array(rhos_list, dtype=np.float32)
            self.n_f   = np.array(nf_list,   dtype=np.float32)
            self.k     = np.array(k_list,    dtype=np.float32)

            self.x = f.get('x-coordinate', f.get('x', None))
            if self.x is None:
                nx = self.u.shape[-1]
                self.x = np.linspace(0, 1, nx, dtype=np.float32)
            else:
                self.x = self.x[()].astype(np.float32)

            self.t = f.get('t-coordinate', f.get('t', None))
            if self.t is None:
                nt = self.u.shape[1]
                self.t = np.linspace(0, 1, nt, dtype=np.float32)
            else:
                self.t = self.t[()].astype(np.float32)

        self._split_data()

    def _load_npz(self, path: Path) -> None:
        data     = np.load(path)
        self.u   = data['u'].astype(np.float32)
        self.x   = data['x'].astype(np.float32)
        self.t   = data['t'].astype(np.float32)
        n        = len(self.u)
        self.D     = data.get('D',     np.full(n, 5e-4, np.float32))
        self.phi   = data.get('phi',   np.full(n, 0.29, np.float32))
        self.rho_s = data.get('rho_s', np.full(n, 2880., np.float32))
        self.n_f   = data.get('n_f',   np.full(n, 0.874, np.float32))
        self.k     = data.get('k',     np.full(n, 3.5e-4, np.float32))
        self._split_data()

    def _split_data(self) -> None:
        n     = len(self.u)
        n_trn = int(n * self._train_frac)
        if self._split == 'train':
            sl = slice(0, n_trn)
        else:
            sl = slice(n_trn, None)
        self.u     = self.u[sl]
        self.D     = self.D[sl]
        self.phi   = self.phi[sl]
        self.rho_s = self.rho_s[sl]
        self.n_f   = self.n_f[sl]
        self.k     = self.k[sl]

    def __len__(self) -> int:
        return len(self.u)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'u':     torch.from_numpy(self.u[idx]),
            'x':     torch.from_numpy(self.x),
            't':     torch.from_numpy(self.t),
            'D':     torch.tensor(self.D[idx]),
            'phi':   torch.tensor(self.phi[idx]),
            'rho_s': torch.tensor(self.rho_s[idx]),
            'n_f':   torch.tensor(self.n_f[idx]),
            'k':     torch.tensor(self.k[idx]),
        }


def get_diffusion_sorption_dataloaders(cfg: DatasetConfig):
    """Return (train_loader, val_loader) for Diffusion-Sorption."""
    train_ds = DiffusionSorption1DDataset(cfg.data_root, split='train',
                                           train_frac=cfg.train_frac)
    val_ds   = DiffusionSorption1DDataset(cfg.data_root, split='val',
                                           train_frac=cfg.train_frac)
    train_loader = DataLoader(train_ds,
                              batch_size=cfg.batch_size,
                              shuffle=True,
                              num_workers=cfg.num_workers,
                              pin_memory=True,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,
                              batch_size=cfg.batch_size,
                              shuffle=False,
                              num_workers=cfg.num_workers,
                              pin_memory=True)
    return train_loader, val_loader
