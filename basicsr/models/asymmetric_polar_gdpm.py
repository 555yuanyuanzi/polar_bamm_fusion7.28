from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.arch_util import LayerNorm2d


class PolarDegradationPrior(nn.Module):
    """Encode one blurred-input spectrum into a compact degradation vector."""

    def __init__(
        self,
        in_channels: int = 3,
        prior_size: int = 64,
        radial_bins: int = 32,
        angle_bins: int = 32,
        hidden_channels: int = 16,
        prior_dim: int = 64,
        use_hann_window: bool = True,
    ) -> None:
        super().__init__()
        if prior_size < 8:
            raise ValueError("prior_size must be at least 8.")
        if radial_bins < 4 or angle_bins < 4:
            raise ValueError("polar grid must contain at least 4x4 bins.")
        if prior_dim < 8:
            raise ValueError("prior_dim must be at least 8.")

        self.in_channels = int(in_channels)
        self.prior_size = int(prior_size)
        self.prior_dim = int(prior_dim)

        hann = torch.hann_window(prior_size, periodic=False)
        window = hann[:, None] * hann[None, :]
        if not use_hann_window:
            window.fill_(1.0)
        self.register_buffer(
            "hann_window",
            window.view(1, 1, prior_size, prior_size),
            persistent=False,
        )

        radius = torch.linspace(0.0, 1.0, radial_bins)
        angle = torch.arange(angle_bins, dtype=torch.float32)
        angle = angle * (math.pi / angle_bins)
        angle_grid, radius_grid = torch.meshgrid(angle, radius, indexing="ij")
        sample_grid = torch.stack(
            (
                radius_grid * torch.cos(angle_grid),
                radius_grid * torch.sin(angle_grid),
            ),
            dim=-1,
        )
        coordinates = torch.stack(
            (
                radius_grid,
                torch.sin(2.0 * angle_grid),
                torch.cos(2.0 * angle_grid),
            ),
            dim=0,
        )
        self.register_buffer(
            "polar_sample_grid",
            sample_grid.unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "polar_coordinates",
            coordinates.unsqueeze(0),
            persistent=False,
        )

        self.encoder = nn.Sequential(
            nn.Conv2d(5, hidden_channels, 3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(hidden_channels, prior_dim, 1, bias=True),
        )
        self.projection = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(prior_dim, prior_dim),
            nn.GELU(),
            nn.LayerNorm(prior_dim),
        )
        self._last_stats: dict[str, torch.Tensor] = {}

    @staticmethod
    def _standardize(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        variance = (x - mean).square().mean(dim=(-2, -1), keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 1e-6)

    def _luminance(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3:
            weights = x.new_tensor((0.299, 0.587, 0.114))
            return (x * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        return x.mean(dim=1, keepdim=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        work = F.interpolate(
            inp.float(),
            size=(self.prior_size, self.prior_size),
            mode="bilinear",
            align_corners=False,
        )
        luminance = self._luminance(work)
        luminance = luminance - luminance.mean(dim=(-2, -1), keepdim=True)
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(luminance * self.hann_window, norm="ortho"),
            dim=(-2, -1),
        )
        log_amplitude = torch.log1p(spectrum.abs())
        grid = self.polar_sample_grid.expand(work.shape[0], -1, -1, -1)
        polar = F.grid_sample(
            log_amplitude,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        polar_global = self._standardize(polar)
        radial_trend = polar.mean(dim=-2, keepdim=True)
        polar_directional = self._standardize(polar - radial_trend)
        coordinates = self.polar_coordinates.expand(work.shape[0], -1, -1, -1)
        encoded = self.encoder(
            torch.cat((polar_global, polar_directional, coordinates), dim=1)
        ).mean(dim=(-2, -1))
        prior = self.projection(encoded)
        self._last_stats = {
            "polar_std": polar.detach().std(),
            "directional_std": polar_directional.detach().std(),
            "prior_abs_mean": prior.detach().abs().mean(),
        }
        return prior

    def get_last_stats(self) -> dict[str, torch.Tensor]:
        return self._last_stats


class PriorLogitHead(nn.Module):
    """Generate a bounded stage-specific logit correction from the prior."""

    def __init__(
        self,
        prior_dim: int,
        out_dim: int,
        hidden_dim: int = 32,
        limit: float = 0.5,
    ) -> None:
        super().__init__()
        self.limit = float(limit)
        self.net = nn.Sequential(
            nn.Linear(prior_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prior: torch.Tensor) -> torch.Tensor:
        return self.limit * torch.tanh(self.net(prior))


class AsymmetricStageModulation(nn.Module):
    """Suppress degradation in encoders and gate recovery in decoders."""

    def __init__(
        self,
        channels: int,
        prior_dim: int,
        mode: str,
        hidden_dim: int = 32,
        gamma_limit: float = 0.25,
        scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if mode not in {"encoder", "decoder"}:
            raise ValueError("mode must be 'encoder' or 'decoder'.")
        self.mode = mode
        self.gamma_limit = float(gamma_limit)
        self.norm = LayerNorm2d(channels)
        self.scale = nn.Parameter(
            torch.full((1, channels, 1, 1), float(scale_init))
        )

        if mode == "encoder":
            self.condition = nn.Sequential(
                nn.Linear(prior_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, channels * 2),
            )
            nn.init.zeros_(self.condition[-1].weight)
            nn.init.zeros_(self.condition[-1].bias)
            self.depthwise = None
            self.output = None
        else:
            self.condition = nn.Sequential(
                nn.Linear(prior_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, channels),
            )
            nn.init.zeros_(self.condition[-1].weight)
            nn.init.zeros_(self.condition[-1].bias)
            self.depthwise = nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=True,
            )
            self.output = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, feature: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(feature)
        if self.mode == "encoder":
            gamma, beta = self.condition(prior).chunk(2, dim=1)
            gamma = self.gamma_limit * torch.tanh(gamma)
            residual = gamma[:, :, None, None] * normalized + beta[:, :, None, None]
        else:
            gate = torch.sigmoid(self.condition(prior))[:, :, None, None]
            residual = self.output(self.depthwise(normalized) * gate)
        return feature + self.scale * residual


__all__ = [
    "PolarDegradationPrior",
    "PriorLogitHead",
    "AsymmetricStageModulation",
]
