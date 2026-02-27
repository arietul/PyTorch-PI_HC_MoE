"""
Navier-Stokes 2D dataset (PyTorch DataLoader version).
Compatible with the PDEBench HDF5 format and plain NumPy/mat files.

Each sample contains:
  u           – vorticity field   (nt, nx, ny)
  x           – x-grid            (nx,)
  y           – y-grid            (ny,)
  t           – temporal grid     (nt,)
  reynolds_no – scalar Re number
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .data_utils import DatasetConfig


class NavierStokes2DDataset(Dataset):
    """PyTorch Dataset for the 2-D Navier-Stokes PDE (vorticity form).

    Args:
        data_root:   Path to HDF5 or NumPy data file.
        split:       'train' or 'val'.
        train_frac:  Fraction of samples used for training.
        t_slice:     If given, only keep the first ``t_slice`` time steps.
    """

    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 train_frac: float = 0.8,
                 t_slice: int = None) -> None:
        super().__init__()
        self._split      = split
        self._train_frac = train_frac
        self._t_slice    = t_slice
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
            raise ImportError("h5py is required: pip install h5py")

        with h5py.File(path, 'r') as f:
            keys = list(f.keys())
            sample_keys = [k for k in keys if k.isdigit()]

            u_list, re_list = [], []
            for sk in sorted(sample_keys):
                g = f[sk]
                u_list.append(g['data'][()])
                re_list.append(float(g.attrs.get('reynolds_no', 1e4)))

            self.u           = np.stack(u_list, axis=0).astype(np.float32)
            self.reynolds_no = np.array(re_list, dtype=np.float32)

            nx = self.u.shape[2]
            ny = self.u.shape[3]
            nt = self.u.shape[1]

            self.x = f.get('x-coordinate', None)
            self.x = (self.x[()] if self.x is not None
                      else np.linspace(0, 2*np.pi, nx, dtype=np.float32))
            self.y = f.get('y-coordinate', None)
            self.y = (self.y[()] if self.y is not None
                      else np.linspace(0, 2*np.pi, ny, dtype=np.float32))
            self.t = f.get('t-coordinate', None)
            self.t = (self.t[()] if self.t is not None
                      else np.linspace(0, 1, nt, dtype=np.float32))

        if self._t_slice is not None:
            self.u = self.u[:, :self._t_slice]
            self.t = self.t[:self._t_slice]

        self._split_data()

    def _load_npz(self, path: Path) -> None:
        data           = np.load(path)
        self.u         = data['u'].astype(np.float32)
        self.x         = data['x'].astype(np.float32)
        self.y         = data['y'].astype(np.float32)
        self.t         = data['t'].astype(np.float32)
        n              = len(self.u)
        self.reynolds_no = data.get('reynolds_no',
                                    np.full(n, 1e4, np.float32))
        if self._t_slice is not None:
            self.u = self.u[:, :self._t_slice]
            self.t = self.t[:self._t_slice]
        self._split_data()

    def _split_data(self) -> None:
        n     = len(self.u)
        n_trn = int(n * self._train_frac)
        sl    = slice(0, n_trn) if self._split == 'train' else slice(n_trn, None)
        self.u           = self.u[sl]
        self.reynolds_no = self.reynolds_no[sl]

    def __len__(self) -> int:
        return len(self.u)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'u':          torch.from_numpy(self.u[idx]),
            'x':          torch.from_numpy(self.x),
            'y':          torch.from_numpy(self.y),
            't':          torch.from_numpy(self.t),
            'reynolds_no': torch.tensor(self.reynolds_no[idx]),
        }


def get_navier_stokes_dataloaders(cfg: DatasetConfig):
    """Return (train_loader, val_loader) for Navier-Stokes 2D."""
    t_slice = int(cfg.t) if cfg.t is not None else None

    train_ds = NavierStokes2DDataset(cfg.data_root, split='train',
                                      train_frac=cfg.train_frac, t_slice=t_slice)
    val_ds   = NavierStokes2DDataset(cfg.data_root, split='val',
                                      train_frac=cfg.train_frac, t_slice=t_slice)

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
