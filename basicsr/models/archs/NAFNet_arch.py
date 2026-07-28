from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.arch_util import LayerNorm2d
from basicsr.models.archs.local_arch import Local_Base
from basicsr.models.bamm import BlurAwareModulation
from basicsr.models.dfpb_fusion import ReliableDeformSkipFusion
from basicsr.models.gdpm import GDPMEncoder, GDPMStageInjection


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Standard NAFBlock with an optional, unchanged BAMM module."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_out_rate: float = 0.0,
        use_block_bamm: bool = False,
        block_bamm_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        dw_channels = channels * dw_expand
        gate_channels = dw_channels // 2

        self.conv1 = nn.Conv2d(channels, dw_channels, 1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            3,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.conv3 = nn.Conv2d(gate_channels, channels, 1, bias=True)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, gate_channels, 1, bias=True),
        )
        self.sg = SimpleGate()
        self.block_bamm = (
            BlurAwareModulation(
                gate_channels,
                **(block_bamm_kwargs or {}),
            )
            if use_block_bamm
            else nn.Identity()
        )

        ffn_channels = channels * ffn_expand
        self.conv4 = nn.Conv2d(channels, ffn_channels, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, 1, bias=True)

        self.norm1 = LayerNorm2d(channels)
        self.norm2 = LayerNorm2d(channels)
        self.dropout1 = (
            nn.Dropout(drop_out_rate)
            if drop_out_rate > 0.0
            else nn.Identity()
        )
        self.dropout2 = (
            nn.Dropout(drop_out_rate)
            if drop_out_rate > 0.0
            else nn.Identity()
        )
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.norm1(inp))
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.block_bamm(x)
        x = self.dropout1(self.conv3(x))
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.dropout2(self.conv5(x))
        return y + x * self.gamma


class NAFNet(nn.Module):
    """NAFNet with BAMM, reliable skip fusion, and shared GDPM only."""

    def __init__(
        self,
        img_channel: int = 3,
        width: int = 64,
        middle_blk_num: int = 1,
        enc_blk_nums: list[int] | tuple[int, ...] = (1, 1, 1, 28),
        dec_blk_nums: list[int] | tuple[int, ...] = (1, 1, 1, 1),
        use_block_bamm: bool = False,
        block_bamm_stages: list[str] | tuple[str, ...] | None = None,
        block_bamm_kwargs: dict | None = None,
        use_dfpb_skip_fusion: bool = False,
        dfpb_skip_fusion_stages: list[str] | tuple[str, ...] | None = None,
        dfpb_skip_fusion_kwargs: dict | None = None,
        use_gdpm: bool = False,
        gdpm_stages: list[str] | tuple[str, ...] | None = None,
        gdpm_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError(
                "enc_blk_nums and dec_blk_nums must have the same length."
            )

        encoder_stage_names = {
            f"enc{index}"
            for index in range(1, len(enc_blk_nums) + 1)
        }
        decoder_stage_names = {
            f"dec{index}"
            for index in range(1, len(dec_blk_nums) + 1)
        }
        restoration_stage_names = (
            encoder_stage_names | decoder_stage_names | {"middle"}
        )

        bamm_stages = set(block_bamm_stages or [])
        fusion_stages = set(dfpb_skip_fusion_stages or [])
        requested_gdpm_stages = set(gdpm_stages or [])
        self._validate_stages(
            "block_bamm_stages",
            bamm_stages,
            encoder_stage_names | decoder_stage_names,
        )
        self._validate_stages(
            "dfpb_skip_fusion_stages",
            fusion_stages,
            decoder_stage_names,
        )
        self._validate_stages(
            "gdpm_stages",
            requested_gdpm_stages,
            restoration_stage_names,
        )

        self.intro = nn.Conv2d(
            img_channel,
            width,
            3,
            padding=1,
            bias=True,
        )
        self.ending = nn.Conv2d(
            width,
            img_channel,
            3,
            padding=1,
            bias=True,
        )
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.skip_fusions = nn.ModuleDict()
        self.gdpm_injections = nn.ModuleDict()

        bamm_kwargs = dict(block_bamm_kwargs or {})
        fusion_kwargs = dict(dfpb_skip_fusion_kwargs or {})

        gdpm_config = dict(gdpm_kwargs or {})
        gdpm_mlp_hidden = gdpm_config.pop("mlp_hidden", 32)
        gdpm_gamma_limit = gdpm_config.pop("gamma_limit", 0.25)
        gdpm_scale_init = gdpm_config.pop("scale_init", 1e-3)
        if use_gdpm:
            self.gdpm_encoder: GDPMEncoder | None = GDPMEncoder(
                in_channels=img_channel,
                **gdpm_config,
            )
            prior_dim = self.gdpm_encoder.prior_dim
        else:
            self.gdpm_encoder = None
            prior_dim = 0

        def make_stage(
            channels: int,
            num_blocks: int,
            stage_name: str,
        ) -> nn.Sequential:
            enable_bamm = use_block_bamm and stage_name in bamm_stages
            return nn.Sequential(
                *[
                    NAFBlock(
                        channels,
                        use_block_bamm=enable_bamm,
                        block_bamm_kwargs=bamm_kwargs,
                    )
                    for _ in range(num_blocks)
                ]
            )

        def register_gdpm(channels: int, stage_name: str) -> None:
            if use_gdpm and stage_name in requested_gdpm_stages:
                self.gdpm_injections[stage_name] = GDPMStageInjection(
                    prior_dim=prior_dim,
                    feat_channels=channels,
                    mlp_hidden=gdpm_mlp_hidden,
                    gamma_limit=gdpm_gamma_limit,
                    scale_init=gdpm_scale_init,
                )

        channels = width
        for enc_index, num_blocks in enumerate(enc_blk_nums, start=1):
            stage_name = f"enc{enc_index}"
            self.encoders.append(
                make_stage(channels, num_blocks, stage_name)
            )
            register_gdpm(channels, stage_name)
            self.downs.append(nn.Conv2d(channels, 2 * channels, 2, 2))
            channels *= 2

        self.middle_blks = make_stage(
            channels,
            middle_blk_num,
            "middle",
        )
        register_gdpm(channels, "middle")

        for dec_index, num_blocks in enumerate(dec_blk_nums, start=1):
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels * 2, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            channels //= 2
            stage_name = f"dec{dec_index}"
            if (
                use_dfpb_skip_fusion
                and stage_name in fusion_stages
            ):
                self.skip_fusions[stage_name] = ReliableDeformSkipFusion(
                    channels=channels,
                    **fusion_kwargs,
                )
            self.decoders.append(
                make_stage(channels, num_blocks, stage_name)
            )
            register_gdpm(channels, stage_name)

        self.padder_size = 2 ** len(self.encoders)

    @staticmethod
    def _validate_stages(
        option_name: str,
        stages: set[str],
        valid_stages: set[str],
    ) -> None:
        invalid = stages - valid_stages
        if invalid:
            raise ValueError(
                f"Unknown {option_name}: {sorted(invalid)}. "
                f"Valid stages: {sorted(valid_stages)}."
            )

    def _apply_gdpm(
        self,
        stage_name: str,
        feature: torch.Tensor,
        prior: torch.Tensor | None,
    ) -> torch.Tensor:
        if prior is not None and stage_name in self.gdpm_injections:
            return self.gdpm_injections[stage_name](feature, prior)
        return feature

    def _fuse_skip(
        self,
        stage_name: str,
        decoder_feature: torch.Tensor,
        encoder_feature: torch.Tensor,
    ) -> torch.Tensor:
        if stage_name in self.skip_fusions:
            return self.skip_fusions[stage_name](
                decoder_feature,
                encoder_feature,
            )
        return decoder_feature + encoder_feature

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, height, width = inp.shape
        inp = self.check_image_size(inp)

        # The input spectrum is encoded once and shared by all stages.
        prior = (
            self.gdpm_encoder(inp)
            if self.gdpm_encoder is not None
            else None
        )
        x = self.intro(inp)
        encoder_features = []

        for enc_index, (encoder, down) in enumerate(
            zip(self.encoders, self.downs),
            start=1,
        ):
            stage_name = f"enc{enc_index}"
            x = encoder(x)
            # One injection after the complete stage. For enc4 this is
            # after all 28 NAFBlocks, never inside the block sequence.
            x = self._apply_gdpm(stage_name, x, prior)
            encoder_features.append(x)
            x = down(x)

        x = self.middle_blks(x)
        x = self._apply_gdpm("middle", x, prior)

        for dec_index, (decoder, up, encoder_feature) in enumerate(
            zip(self.decoders, self.ups, encoder_features[::-1]),
            start=1,
        ):
            stage_name = f"dec{dec_index}"
            x = up(x)
            x = self._fuse_skip(stage_name, x, encoder_feature)
            x = decoder(x)
            x = self._apply_gdpm(stage_name, x, prior)

        x = self.ending(x) + inp
        return x[:, :, :height, :width]

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        pad_height = (
            self.padder_size - height % self.padder_size
        ) % self.padder_size
        pad_width = (
            self.padder_size - width % self.padder_size
        ) % self.padder_size
        return F.pad(x, (0, pad_width, 0, pad_height))


class NAFNetLocal(Local_Base, NAFNet):
    def __init__(
        self,
        *args,
        train_size: tuple[int, int, int, int] = (1, 3, 256, 256),
        fast_imp: bool = False,
        **kwargs,
    ) -> None:
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)

        _, _, height, width = train_size
        base_size = (int(height * 1.5), int(width * 1.5))
        self.eval()
        with torch.no_grad():
            self.convert(
                base_size=base_size,
                train_size=train_size,
                fast_imp=fast_imp,
            )


__all__ = ["NAFBlock", "NAFNet", "NAFNetLocal"]
