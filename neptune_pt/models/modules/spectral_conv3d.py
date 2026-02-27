"""
3-D Spectral Convolution layer (FNO building block).
PyTorch equivalent of the JAX/Equinox SpectralConv3d.

Adapted from https://github.com/neural-operator/fourier_neural_operator
"""
import torch
import torch.nn as nn


def compl_mul3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex multiplication in 3-D Fourier space.

    a: (in_ch, t, x, y)         – input Fourier coefficients
    b: (in_ch, out_ch, t, x, y) – weight tensor
    -> (out_ch, t, x, y)
    """
    return torch.einsum("ixyz,ioxyz->oxyz", a, b)


class SpectralConv3d(nn.Module):
    """3-D Spectral (Fourier) convolution layer.

    Uses four weight matrices corresponding to the four corners of the
    2-D spatial Fourier domain, for each time frequency.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        modes1, modes2, modes3: Fourier modes kept along t, x, y axes.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 modes1: int,
                 modes2: int,
                 modes3: int) -> None:
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)

        def _w():
            return nn.Parameter(
                scale * torch.view_as_real(
                    torch.rand(in_channels, out_channels, modes1, modes2, modes3,
                               dtype=torch.complex64)
                )
            )

        self.weights1 = _w()
        self.weights2 = _w()
        self.weights3 = _w()
        self.weights4 = _w()

    def _c(self, raw: torch.Tensor) -> torch.Tensor:
        return torch.view_as_complex(raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (in_ch, nt, nx, ny)

        Returns:
            (out_ch, nt, nx, ny)
        """
        _, nt, nx, ny = x.shape

        x_ft = torch.fft.rfftn(x, dim=[1, 2, 3])   # complex, (..., ny//2+1)
        z_dim = min(x_ft.shape[3], self.modes3)

        out_ft = torch.zeros(
            self.out_channels, x_ft.shape[1], x_ft.shape[2], self.modes3,
            dtype=torch.complex64, device=x.device
        )

        def _coeff(sl_t, sl_x):
            c = torch.zeros(
                self.in_channels, self.modes1, self.modes2, self.modes3,
                dtype=torch.complex64, device=x.device
            )
            c[..., :z_dim] = x_ft[:, sl_t, sl_x, :z_dim]
            return c

        # Four corners of the (t, x) Fourier plane
        corners = [
            (slice(None, self.modes1),   slice(None, self.modes2),   self.weights1),
            (slice(-self.modes1, None),  slice(None, self.modes2),   self.weights2),
            (slice(None, self.modes1),   slice(-self.modes2, None),  self.weights3),
            (slice(-self.modes1, None),  slice(-self.modes2, None),  self.weights4),
        ]

        for sl_t, sl_x, w_raw in corners:
            coeff = _coeff(sl_t, sl_x)
            val   = compl_mul3d(coeff, self._c(w_raw))
            out_ft[:, sl_t, sl_x, :] = val

        return torch.fft.irfftn(out_ft, s=(nt, nx, ny), dim=[1, 2, 3])
