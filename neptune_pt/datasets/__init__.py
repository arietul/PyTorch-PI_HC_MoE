from .data_utils import DatasetConfig
from .diffusion_sorption import (DiffusionSorption1DDataset,
                                  get_diffusion_sorption_dataloaders)
from .navier_stokes import (NavierStokes2DDataset,
                             get_navier_stokes_dataloaders)


def get_dataloaders(cfg: DatasetConfig):
    """Return (train_loader, val_loader) for the dataset specified in ``cfg``."""
    name = cfg.name.lower()
    if 'navier' in name or 'ns' in name:
        return get_navier_stokes_dataloaders(cfg)
    elif 'diffusion' in name or 'ds' in name:
        return get_diffusion_sorption_dataloaders(cfg)
    else:
        raise ValueError(f"Unknown dataset: {cfg.name!r}")
