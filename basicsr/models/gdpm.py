from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GDPMEncoder(nn.Module):
    """Extract one compact global directional prior per blurred input image.

    The prompt contains ``num_dirs`` directional contrast values followed by
    high-frequency energy and the high-minus-low frequency energy gap.
    """

    def __init__(
        self,
        in_channels: int = 3,
        prior_size: int = 64,
        num_dirs: int = 4,
        dir_band_start: float = 0.35,
        dir_band_end: float = 0.80,
        low_cutoff: float = 0.22,
        high_band_start: float = 0.45,
        high_band_end: float = 0.85,
        band_tau: float = 0.04,
        dir_sigma: float | None = None,
        num_radial_bins: int = 32,
        use_grayscale: bool = True,
    ) -> None:
        super().__init__()
        if not (
            0.0
            < low_cutoff
            < dir_band_start
            < dir_band_end
            < high_band_end
            <= 1.0
        ):
            raise ValueError(
                "Expected 0 < low_cutoff < dir_band_start < "
                "dir_band_end < high_band_end <= 1."
            )
        if not (0.0 < high_band_start < high_band_end <= 1.0):
            raise ValueError(
                "Expected 0 < high_band_start < high_band_end <= 1."
            )
        if prior_size < 4:
            raise ValueError("prior_size must be at least 4.")
        if num_dirs < 1:
            raise ValueError("num_dirs must be positive.")
        if band_tau <= 0.0:
            raise ValueError("band_tau must be positive.")
        if num_radial_bins < 4:
            raise ValueError("num_radial_bins must be at least 4.")

        self.in_channels = in_channels
        self.prior_size = prior_size
        self.num_dirs = num_dirs
        self.prior_dim = num_dirs + 2
        self.dir_band_start = dir_band_start
        self.dir_band_end = dir_band_end
        self.low_cutoff = low_cutoff
        self.high_band_start = high_band_start
        self.high_band_end = high_band_end
        self.band_tau = band_tau
        self.num_radial_bins = num_radial_bins
        self.use_grayscale = use_grayscale
        self.dir_sigma = (
            math.pi / max(2 * num_dirs, 4)
            if dir_sigma is None
            else dir_sigma
        )

        self._cache_key: tuple[object, ...] | None = None
        self._cached_radius: torch.Tensor | None = None
        self._cached_dir_masks: torch.Tensor | None = None
        self._cached_radial_bins: torch.Tensor | None = None
        self._last_prompt_stats: dict[str, torch.Tensor] = {}

    @staticmethod
    def _build_radius_map(
        size: int,
        device: torch.device,
    ) -> torch.Tensor:
        coord = torch.linspace(
            -1.0,
            1.0,
            steps=size,
            device=device,
            dtype=torch.float32,
        )
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square())
        radius = radius / radius.max().clamp_min(1e-6)
        return radius.view(1, 1, size, size)

    @staticmethod
    def _build_angle_map(
        size: int,
        device: torch.device,
    ) -> torch.Tensor:
        coord = torch.linspace(
            -1.0,
            1.0,
            steps=size,
            device=device,
            dtype=torch.float32,
        )
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        theta = torch.remainder(torch.atan2(yy, xx), math.pi)
        return theta.view(1, 1, size, size)

    def _build_direction_masks(
        self,
        angle_map: torch.Tensor,
    ) -> torch.Tensor:
        centers = (
            torch.arange(
                self.num_dirs,
                device=angle_map.device,
                dtype=angle_map.dtype,
            )
            * math.pi
            / self.num_dirs
        ).view(1, self.num_dirs, 1, 1)
        diff = torch.abs(angle_map - centers)
        diff = torch.minimum(diff, math.pi - diff)
        masks = torch.exp(
            -diff.square() / (2.0 * self.dir_sigma**2)
        )
        return masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def _build_ring_mask(
        self,
        radius: torch.Tensor,
        inner: float,
        outer: float,
    ) -> torch.Tensor:
        return (
            torch.sigmoid((radius - inner) / self.band_tau)
            * torch.sigmoid((outer - radius) / self.band_tau)
        )

    def _build_low_mask(
        self,
        radius: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(
            (self.low_cutoff - radius) / self.band_tau
        )

    def _get_cached_geometry(
        self,
        size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (
            size,
            str(device),
            self.num_dirs,
            self.num_radial_bins,
            float(self.dir_sigma),
        )
        if self._cache_key != key:
            with torch.no_grad():
                radius = self._build_radius_map(size, device)
                angle_map = self._build_angle_map(size, device)
                dir_masks = self._build_direction_masks(angle_map)
                radial_bins = torch.clamp(
                    torch.round(
                        radius[0, 0] * (self.num_radial_bins - 1)
                    ).long(),
                    min=0,
                    max=self.num_radial_bins - 1,
                ).view(1, 1, size, size)
            self._cache_key = key
            self._cached_radius = radius
            self._cached_dir_masks = dir_masks
            self._cached_radial_bins = radial_bins

        assert self._cached_radius is not None
        assert self._cached_dir_masks is not None
        assert self._cached_radial_bins is not None
        return (
            self._cached_radius,
            self._cached_dir_masks,
            self._cached_radial_bins,
        )

    def clear_cache(self) -> None:
        self._cache_key = None
        self._cached_radius = None
        self._cached_dir_masks = None
        self._cached_radial_bins = None

    @staticmethod
    def _masked_mean(
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        denom = mask.sum(dim=(-2, -1)).clamp_min(1e-6)
        value = (x * mask).sum(dim=(-2, -1)) / denom
        return value.squeeze(1)

    def _compute_radial_mean(
        self,
        x: torch.Tensor,
        radial_bins: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, height, width = x.shape
        flat_x = x.reshape(batch, -1)
        flat_bins = radial_bins.reshape(1, -1).expand(batch, -1)
        radial_sum = x.new_zeros(batch, self.num_radial_bins)
        radial_count = x.new_zeros(batch, self.num_radial_bins)
        radial_sum.scatter_add_(1, flat_bins, flat_x)
        radial_count.scatter_add_(
            1,
            flat_bins,
            torch.ones_like(flat_x),
        )
        radial_mean = radial_sum / radial_count.clamp_min(1.0)
        return radial_mean.gather(1, flat_bins).view(
            batch,
            1,
            height,
            width,
        )

    def _to_single_channel(
        self,
        x_img: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_grayscale or x_img.shape[1] == 1:
            return x_img[:, :1]
        if x_img.shape[1] < 3:
            return x_img.mean(dim=1, keepdim=True)
        return (
            0.299 * x_img[:, 0:1]
            + 0.587 * x_img[:, 1:2]
            + 0.114 * x_img[:, 2:3]
        )

    def forward(
        self,
        x_img: torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x_img.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"got {x_img.shape[1]}."
            )

        x_small = F.interpolate(
            self._to_single_channel(x_img),
            size=(self.prior_size, self.prior_size),
            mode="bilinear",
            align_corners=False,
        )
        x_small = x_small - x_small.mean(
            dim=(-2, -1),
            keepdim=True,
        )

        spectrum = torch.fft.fft2(
            x_small.float(),
            dim=(-2, -1),
        )
        spectrum = torch.fft.fftshift(
            spectrum,
            dim=(-2, -1),
        )
        log_mag = torch.log1p(torch.abs(spectrum))

        radius, dir_masks, radial_bins = self._get_cached_geometry(
            self.prior_size,
            x_img.device,
        )
        radial_mean = self._compute_radial_mean(
            log_mag,
            radial_bins,
        )
        log_mag_norm = log_mag - radial_mean
        dir_band_mask = self._build_ring_mask(
            radius,
            self.dir_band_start,
            self.dir_band_end,
        ).to(dtype=log_mag.dtype)

        direction_prior = torch.stack(
            [
                self._masked_mean(
                    log_mag_norm,
                    dir_masks[:, index : index + 1]
                    * dir_band_mask,
                )
                for index in range(self.num_dirs)
            ],
            dim=1,
        )
        direction_prior = (
            direction_prior
            - direction_prior.mean(dim=1, keepdim=True)
        )

        low_mask = self._build_low_mask(radius).to(
            dtype=log_mag.dtype
        )
        high_mask = self._build_ring_mask(
            radius,
            self.high_band_start,
            self.high_band_end,
        ).to(dtype=log_mag.dtype)
        low_energy = self._masked_mean(log_mag, low_mask)
        high_energy = self._masked_mean(log_mag, high_mask)
        high_minus_low = high_energy - low_energy
        prompt = torch.cat(
            [
                direction_prior,
                torch.stack(
                    [high_energy, high_minus_low],
                    dim=1,
                ),
            ],
            dim=1,
        )

        dir_gap = (
            direction_prior.max(dim=1).values
            - direction_prior.min(dim=1).values
        )
        self._last_prompt_stats = {
            "high_energy": high_energy.mean().detach(),
            "low_energy": low_energy.mean().detach(),
            "high_minus_low": high_minus_low.mean().detach(),
            "dir_gap": dir_gap.mean().detach(),
        }

        if return_stats:
            return prompt, dict(self._last_prompt_stats)
        return prompt

    def get_last_prompt_stats(self) -> dict[str, torch.Tensor]:
        return self._last_prompt_stats


class GDPMStageInjection(nn.Module):
    """Map a shared GDPM prompt to one stage's channel modulation."""

    def __init__(
        self,
        prior_dim: int,
        feat_channels: int,
        mlp_hidden: int = 32,
        gamma_limit: float = 0.25,
        scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if gamma_limit <= 0.0:
            raise ValueError("gamma_limit must be positive.")
        if scale_init < 0.0:
            raise ValueError("scale_init must be non-negative.")

        self.prior_dim = prior_dim
        self.feat_channels = feat_channels
        self.gamma_limit = gamma_limit
        self.prior_norm = nn.LayerNorm(prior_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(prior_dim, mlp_hidden, bias=True),
            nn.GELU(),
            nn.Linear(mlp_hidden, feat_channels, bias=True),
        )
        self.scale = nn.Parameter(
            torch.tensor(float(scale_init))
        )
        self._last_stats: dict[str, torch.Tensor] = {}

    def forward(
        self,
        feat: torch.Tensor,
        prior: torch.Tensor,
    ) -> torch.Tensor:
        if feat.shape[1] != self.feat_channels:
            raise ValueError(
                f"Expected {self.feat_channels} feature channels, "
                f"got {feat.shape[1]}."
            )
        if prior.shape[1] != self.prior_dim:
            raise ValueError(
                f"Expected prior dimension {self.prior_dim}, "
                f"got {prior.shape[1]}."
            )

        gamma = self.mlp(self.prior_norm(prior))
        gamma = self.gamma_limit * torch.tanh(gamma)
        gamma = gamma.to(dtype=feat.dtype).view(
            feat.shape[0],
            self.feat_channels,
            1,
            1,
        )
        out = feat * (1.0 + self.scale * gamma)
        self._last_stats = {
            "scale": self.scale.detach(),
            "gamma_abs_mean": gamma.abs().mean().detach(),
        }
        return out

    def get_last_prompt_stats(self) -> dict[str, torch.Tensor]:
        return self._last_stats


__all__ = ["GDPMEncoder", "GDPMStageInjection"]
