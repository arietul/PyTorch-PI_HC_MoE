"""
2-D Spectral Convolution layer (FNO building block).
PyTorch equivalent of the JAX/Equinox SpectralConv2d.

Adapted from https://github.com/neural-operator/fourier_neural_operator
"""
import torch
import torch.nn as nn
import math


def compl_mul2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex multiplication in 2-D Fourier space.

    a: (in_ch, t, x)       – input Fourier coefficients
    b: (in_ch, out_ch, t, x) – weight tensor
    -> (out_ch, t, x)
    """
    return torch.einsum("itx,iotx->otx", a, b)


class SpectralConv2d(nn.Module):
    """2-D Spectral (Fourier) convolution layer.

    Applies learned weights in the truncated Fourier domain then transforms
    back to physical space.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        modes1:       Number of Fourier modes to keep along the time axis.
        modes2:       Number of Fourier modes to keep along the space axis.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 modes1: int,
                 modes2: int) -> None:
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes1       = modes1
        self.modes2       = modes2

        scale = 1.0 / math.sqrt((in_channels + out_channels) / 2.0)

        # Two weight tensors (lower and upper Fourier blocks)
        # Shape: (in_ch, out_ch, modes1, modes2)  – complex
        self.weights1 = nn.Parameter(
            scale * torch.view_as_real(
                torch.randn(2, in_channels, out_channels, modes1, modes2,
                            dtype=torch.complex64)
            )
        )
        self.weights2 = nn.Parameter(
            scale * torch.view_as_real(
                torch.randn(2, in_channels, out_channels, modes1, modes2,
                            dtype=torch.complex64)
            )
        )

    def _get_weights(self, raw: torch.Tensor) -> torch.Tensor:
        """Convert stored real-valued pair back to complex."""
        return torch.view_as_complex(raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (in_ch, nt, nx)

        Returns:
            (out_ch, nt, nx)
        """
        _, nt, nx = x.shape

        # Forward FFT
        x_ft = torch.fft.rfftn(x, dim=[1, 2])   # (in_ch, nt, nx//2+1) complex

        out_ft = torch.zeros(
            self.out_channels, nt, nx // 2 + 1,
            dtype=torch.complex64, device=x.device
        )

        w1 = self._get_weights(self.weights1)  # (2, in, out, m1, m2)
        w2 = self._get_weights(self.weights2)

        # Lower Fourier block: [:modes1, :modes2]
        out_ft[:, :self.modes1, :self.modes2] = compl_mul2d(
            x_ft[:, :self.modes1, :self.modes2], w1[0]
        )
        # Upper Fourier block: [-modes1:, :modes2]
        out_ft[:, -self.modes1:, :self.modes2] = compl_mul2d(
            x_ft[:, -self.modes1:, :self.modes2], w2[0]
        )

        # Inverse FFT
        return torch.fft.irfftn(out_ft, s=(nt, nx), dim=[1, 2])
