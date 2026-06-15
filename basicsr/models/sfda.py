from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.arch_util import LayerNorm2d


class HaarDWT2d(nn.Module):
    """Fixed one-level Haar decomposition that keeps signed high-frequency bands."""

    def __init__(self, padding_mode: str = "reflect") -> None:
        super().__init__()
        if padding_mode not in {"reflect", "replicate"}:
            raise ValueError("padding_mode must be 'reflect' or 'replicate'.")
        filters = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],
                [[-0.5, -0.5], [0.5, 0.5]],
                [[-0.5, 0.5], [-0.5, 0.5]],
                [[0.5, -0.5], [-0.5, 0.5]],
            ],
            dtype=torch.float32,
        ).view(4, 1, 2, 2)
        self.padding_mode = padding_mode
        self.register_buffer("filters", filters)

    def _filters(self, channels: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return self.filters.to(device=device, dtype=dtype).repeat(channels, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = x.shape
        pad_h = height % 2
        pad_w = width % 2
        if pad_h or pad_w:
            mode = self.padding_mode
            if (pad_h and height == 1) or (pad_w and width == 1):
                mode = "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

        wave_input = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        coeffs = F.conv2d(
            wave_input,
            self._filters(channels, wave_input.dtype, wave_input.device),
            stride=2,
            groups=channels,
        )
        coeffs = coeffs.view(batch, channels, 4, coeffs.shape[-2], coeffs.shape[-1])
        low = coeffs[:, :, 0]
        high = coeffs[:, :, 1:].reshape(batch, channels * 3, coeffs.shape[-2], coeffs.shape[-1])
        return low.to(dtype=x.dtype), high.to(dtype=x.dtype)


class CrossGateAlignment(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.delta = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(
        self,
        frequency: torch.Tensor,
        spatial: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.gate(torch.cat([frequency, spatial, (frequency - spatial).abs()], dim=1))
        aligned = spatial + gate * self.delta(frequency - spatial)
        return aligned, gate


class SpatialFrequencyDegradationAlignment(nn.Module):
    """Hierarchical spatial-frequency degradation alignment for NAFNet stages."""

    def __init__(
        self,
        channels: int,
        reduction: int = 8,
        min_channels: int = 32,
        max_channels: int = 64,
        strip_kernel_size: int = 7,
        dwt_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")
        if min_channels <= 0 or max_channels <= 0:
            raise ValueError("min_channels and max_channels must be positive.")
        if min_channels > max_channels:
            raise ValueError("min_channels must be <= max_channels.")
        if strip_kernel_size % 2 == 0:
            raise ValueError("strip_kernel_size must be odd.")

        hidden_channels = max(channels // reduction, min_channels)
        hidden_channels = min(hidden_channels, max_channels, channels)
        strip_padding = strip_kernel_size // 2

        self.channels = channels
        self.hidden_channels = hidden_channels
        self.norm = LayerNorm2d(channels)
        self.reduce = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True)
        self.dwt = HaarDWT2d(padding_mode=dwt_padding_mode)

        self.low_norm = LayerNorm2d(hidden_channels)
        self.low_proj = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
        )
        self.high_norm = LayerNorm2d(hidden_channels * 3)
        self.high_proj = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
        )

        self.global_norm = LayerNorm2d(hidden_channels)
        self.global_h = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=(1, strip_kernel_size),
            padding=(0, strip_padding),
            groups=hidden_channels,
            bias=True,
        )
        self.global_v = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=(strip_kernel_size, 1),
            padding=(strip_padding, 0),
            groups=hidden_channels,
            bias=True,
        )
        self.direction_gate = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.global_proj = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
        )

        self.local_norm = LayerNorm2d(hidden_channels)
        self.local_dw = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )
        self.local_proj = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
        )

        self.low_align = CrossGateAlignment(hidden_channels)
        self.high_align = CrossGateAlignment(hidden_channels)
        self.fuse = nn.Sequential(
            LayerNorm2d(hidden_channels * 3),
            nn.Conv2d(hidden_channels * 3, hidden_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
        )
        self.expand = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1) * 1e-3)
        self._last_aux: dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        reduced = self.reduce(self.norm(x))
        low, high = self.dwt(reduced)

        low = self.low_proj(self.low_norm(low))
        high = self.high_proj(self.high_norm(high))

        spatial = F.avg_pool2d(reduced, kernel_size=2, stride=2, ceil_mode=True)
        global_in = self.global_norm(spatial)
        global_h = self.global_h(global_in)
        global_v = self.global_v(global_in)
        direction_gate = self.direction_gate(global_in)
        global_feat = self.global_proj(
            direction_gate * global_h + (1.0 - direction_gate) * global_v
        )

        local_in = self.local_norm(spatial)
        local_feat = self.local_proj(self.local_dw(local_in))

        low_aligned, low_gate = self.low_align(low, global_feat)
        high_aligned, high_gate = self.high_align(high, local_feat)
        fused = self.fuse(torch.cat([low_aligned, high_aligned, spatial], dim=1))
        fused = F.interpolate(fused, size=(height, width), mode="bilinear", align_corners=False)
        refine = self.expand(fused)
        out = x + self.gamma * refine

        self._last_aux = {
            "gamma_abs_mean": self.gamma.abs().mean().detach(),
            "low_gate_mean": low_gate.mean().detach(),
            "high_gate_mean": high_gate.mean().detach(),
            "direction_gate_mean": direction_gate.mean().detach(),
            "low_abs_mean": low.abs().mean().detach(),
            "high_abs_mean": high.abs().mean().detach(),
        }
        return out

    def get_last_aux(self) -> dict[str, torch.Tensor]:
        return self._last_aux


HSFDA = SpatialFrequencyDegradationAlignment

__all__ = [
    "HaarDWT2d",
    "CrossGateAlignment",
    "SpatialFrequencyDegradationAlignment",
    "HSFDA",
]
