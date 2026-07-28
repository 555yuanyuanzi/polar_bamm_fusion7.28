# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------

'''
Simple Baselines for Image Restoration

@article{chen2022simple,
  title={Simple Baselines for Image Restoration},
  author={Chen, Liangyu and Chu, Xiaojie and Zhang, Xiangyu and Sun, Jian},
  journal={arXiv preprint arXiv:2204.04676},
  year={2022}
}
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from basicsr.models.archs.arch_util import LayerNorm2d
from basicsr.models.archs.local_arch import Local_Base
from basicsr.models.dfpb_fusion import (
    DualFrequencySkipFusion as DualFrequencySkipFusionDeform,
    ReliableDeformSkipFusion,
)
from basicsr.models.dfpb_fusion_1 import DualFrequencySkipFusionGated
from basicsr.models.dfpb_fusion_no_deform import DualFrequencySkipFusionNoDeform
from basicsr.models.bamm import BlurAwareModulation
from basicsr.models.mccm import MultiScaleContextCalibration
from basicsr.models.sfda import SpatialFrequencyDegradationAlignment
import time

DFPB_SKIP_FUSION_REGISTRY = {
    'deform': DualFrequencySkipFusionDeform,
    'reliable_deform': ReliableDeformSkipFusion,
    'gated': DualFrequencySkipFusionGated,
    'no_deform': DualFrequencySkipFusionNoDeform,
}

class PolarRouter(nn.Module):
    """
    Polar frequency-guided router.

    Input:
        x: [B, C, H, W]

    Output:
        routing_weights: [B, K]

    思想：
    1. 对特征做 FFT；
    2. 得到频谱幅值；
    3. 在频谱图上做极坐标采样；
    4. 沿半径和通道聚合，得到角度能量分布；
    5. 根据角度能量分布生成 K 个专家的路由权重。
    """

    def __init__(
        self,
        channels: int,
        k: int = 4,
        n_theta: int = 32,
        n_r: int = 16,
        gate_hidden: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.channels = channels
        self.k = k
        self.n_theta = n_theta
        self.n_r = n_r
        self.eps = eps

        self.router_head = nn.Sequential(
            nn.Linear(n_theta, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, k)
        )

        self._cache_key = None
        self._cached_grid = None

    def _build_polar_grid(self, H, W, device, dtype):
        """
        构建用于 grid_sample 的极坐标采样网格。

        grid shape:
            [1, n_r, n_theta, 2]

        注意：
        grid_sample 的最后一维是 [x, y]，范围是 [-1, 1]。
        """

        theta = torch.linspace(
            0,
            2 * math.pi,
            steps=self.n_theta,
            device=device,
            dtype=dtype
        ).view(1, 1, self.n_theta)

        r_max = 0.5 * math.sqrt(H ** 2 + W ** 2)

        r = torch.linspace(
            0.0,
            r_max,
            steps=self.n_r,
            device=device,
            dtype=dtype
        ).view(1, self.n_r, 1)

        x = r * torch.cos(theta)
        y = r * torch.sin(theta)

        # 归一化到 grid_sample 需要的 [-1, 1]
        x_norm = x / (W * 0.5)
        y_norm = y / (H * 0.5)

        grid = torch.stack([x_norm, y_norm], dim=-1)  # [1, n_r, n_theta, 2]
        return grid

    def _get_grid(self, H, W, device, dtype):
        key = (H, W, device, dtype)

        if self._cache_key != key:
            self._cached_grid = self._build_polar_grid(H, W, device, dtype)
            self._cache_key = key

        return self._cached_grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # FFT 建议用 float32，更稳定
        x_fft = x.float()

        # [B, C, H, W], complex
        X = torch.fft.fft2(x_fft, dim=(-2, -1))
        X = torch.fft.fftshift(X, dim=(-2, -1))

        # 频谱幅值
        mag = torch.log1p(torch.abs(X))  # [B, C, H, W]

        # grid_sample 支持 float32，半精度训练时这里也用 float32 更稳
        grid = self._get_grid(H, W, mag.device, mag.dtype)
        grid = grid.repeat(B, 1, 1, 1)  # [B, n_r, n_theta, 2]

        # 极坐标采样
        # 输出: [B, C, n_r, n_theta]
        mag_polar = F.grid_sample(
            mag,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True
        )

        # 沿通道和半径聚合，保留角度维度
        # Keep mid/high-frequency direction cues: [B, n_theta]
        r_start = self.n_r // 4
        mag_band = mag_polar[:, :, r_start:, :]
        theta_energy = mag_band.mean(dim=(1, 2))

        # 归一化角度能量分布，避免尺度影响
        # Normalize directional contrast instead of total energy.
        theta_energy = theta_energy - theta_energy.mean(dim=-1, keepdim=True)
        theta_energy = theta_energy / theta_energy.std(dim=-1, keepdim=True).clamp_min(self.eps)

        # [B, K]
        routing_logits = self.router_head(theta_energy)
        routing_weights = F.softmax(routing_logits, dim=-1)

        return routing_weights
    
class PolarMoEEnhancedDWConv(nn.Module):
    """
    用 PolarRouter 增强 NAFBlock 中的 depthwise conv。

    原始 NAFBlock:
        conv2 = 3x3 DWConv

    替换后:
        conv2 = base 3x3 DWConv + polar-guided MoE DWConv

    输入输出 shape 不变:
        [B, C, H, W] -> [B, C, H, W]
    """

    def __init__(
        self,
        dim: int,
        n_experts: int = 4,
        n_theta: int = 32,
        n_r: int = 16,
        ksize: int = 7,
        gate_hidden: int = 64,
        use_local_gate: bool = True,
        init_scale: float = 1e-3,
    ):
        super().__init__()

        assert n_experts == 4, "当前这个版本默认使用 4 个专家。"

        # 保留原始 NAFNet 的 3x3 depthwise conv，保证稳定
        self.base_dw = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim,
            bias=True
        )

        # Polar frequency router
        self.router = PolarRouter(
            channels=dim,
            k=n_experts,
            n_theta=n_theta,
            n_r=n_r,
            gate_hidden=gate_hidden
        )

        # 四个轻量方向/尺度专家
        self.experts = nn.ModuleList([
            # Expert 0: 普通局部 3x3
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
                groups=dim,
                bias=True
            ),

            # Expert 1: 水平方向条带卷积
            nn.Conv2d(
                dim,
                dim,
                kernel_size=(1, ksize),
                padding=(0, ksize // 2),
                groups=dim,
                bias=True
            ),

            # Expert 2: 垂直方向条带卷积
            nn.Conv2d(
                dim,
                dim,
                kernel_size=(ksize, 1),
                padding=(ksize // 2, 0),
                groups=dim,
                bias=True
            ),

            # Expert 3: 膨胀卷积，扩大局部感受野
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=dim,
                bias=True
            ),
        ])

        # 局部模糊强度门控：弥补 PolarRouter 是全局路由的问题
        self.use_local_gate = use_local_gate
        if use_local_gate:
            self.local_gate = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True),
                nn.Sigmoid()
            )
            nn.init.zeros_(self.local_gate[0].weight)
            nn.init.zeros_(self.local_gate[0].bias)
        else:
            self.local_gate = nn.Identity()

        # 小尺度注入，避免一开始破坏 NAFNet
        self.scale = nn.Parameter(torch.ones(1) * init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始 3x3 DWConv 分支
        base = self.base_dw(x)

        # [B, K]
        routing_weights = self.router(x)

        # 所有专家输出: [B, K, C, H, W]
        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts],
            dim=1
        )

        # [B, K, 1, 1, 1]
        routing_weights = routing_weights[:, :, None, None, None]

        # Polar-guided expert fusion
        moe_out = torch.sum(routing_weights * expert_outputs, dim=1)

        if self.use_local_gate:
            moe_out = self.local_gate(x) * moe_out

        out = base + self.scale * moe_out

        return out
    
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(
        self,
        c,
        DW_Expand=2,
        FFN_Expand=2,
        drop_out_rate=0.,
        use_block_bamm=False,
        block_bamm_kwargs=None,
        use_polar_moe=False,
        polar_moe_kwargs=None,
    ):
        super().__init__()
        dw_channel = c * DW_Expand
        mid_channels = dw_channel // 2
        self.conv1 = nn.Conv2d(in_channels=c, 
                               out_channels=dw_channel, 
                               kernel_size=1, 
                               padding=0, 
                               stride=1, 
                               groups=1, 
                               bias=True)
        self.conv2 = (
            PolarMoEEnhancedDWConv(dim=dw_channel, **(polar_moe_kwargs or {}))
            if use_polar_moe
            else nn.Conv2d(in_channels=dw_channel,
                           out_channels=dw_channel,
                           kernel_size=3,
                           padding=1,
                           stride=1,
                           groups=dw_channel,
                           bias=True)
        )
        self.conv3 = nn.Conv2d(in_channels=mid_channels, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=mid_channels, out_channels=mid_channels, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # SimpleGate
        self.sg = SimpleGate()
        self.block_bamm = (
            BlurAwareModulation(mid_channels, **(block_bamm_kwargs or {}))
            if use_block_bamm else nn.Identity()
        )

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.block_bamm(x)
        x = self.conv3(x)

        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)

        x = self.dropout2(x)

        return y + x * self.gamma


class NAFNet(nn.Module):

    def __init__(
        self,
        img_channel=3,
        width=64,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 28],
        dec_blk_nums=[1,1,1,1],
        use_dfpb_skip_fusion=False,
        dfpb_skip_fusion_kwargs=None,
        dfpb_skip_fusion_stages=None,
        use_mccm=False,
        mccm_stages=None,
        mccm_kwargs=None,
        use_sfda=False,
        sfda_stages=None,
        sfda_kwargs=None,
        use_block_bamm=False,
        block_bamm_stages=None,
        block_bamm_kwargs=None,
        use_polar_moe=False,
        polar_moe_stages=None,
        polar_moe_kwargs=None,
    ):
        super().__init__()

        self.intro = nn.Conv2d(in_channels=img_channel, out_channels=width, kernel_size=3, padding=1, stride=1, groups=1,
                              bias=True)
        self.ending = nn.Conv2d(in_channels=width, out_channels=img_channel, kernel_size=3, padding=1, stride=1, groups=1,
                              bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.dfpb_skip_fusion_modules = nn.ModuleDict()
        self.mccm_modules = nn.ModuleDict()
        self.sfda_modules = nn.ModuleDict()

        raw_dfpb_skip_fusion_stages = set(dfpb_skip_fusion_stages or [])
        raw_block_bamm_stages = set(block_bamm_stages or [])
        raw_polar_moe_stages = set(polar_moe_stages or [])
        raw_mccm_stages = set(mccm_stages or [])
        raw_sfda_stages = set(sfda_stages or [])

        def normalize_skip_fusion_stage(stage_name):
            if not isinstance(stage_name, str):
                raise ValueError(f"Skip fusion stage must be a string, got {stage_name}.")
            if stage_name.startswith('dec'):
                dec_idx = int(stage_name[3:])
                if dec_idx < 1 or dec_idx > len(dec_blk_nums):
                    raise ValueError(f"Decoder skip fusion stage out of range: {stage_name}.")
                return stage_name
            if stage_name.startswith('enc'):
                enc_idx = int(stage_name[3:])
                if enc_idx < 1 or enc_idx > len(enc_blk_nums):
                    raise ValueError(f"Encoder skip fusion stage out of range: {stage_name}.")
                dec_idx = len(enc_blk_nums) - enc_idx + 1
                if dec_idx < 1 or dec_idx > len(dec_blk_nums):
                    raise ValueError(f"Encoder stage {stage_name} has no matching decoder stage.")
                return f'dec{dec_idx}'
            raise ValueError(f"Unknown skip fusion stage: {stage_name}.")

        dfpb_skip_fusion_stages = {
            normalize_skip_fusion_stage(stage_name)
            for stage_name in raw_dfpb_skip_fusion_stages
        }
        dfpb_skip_fusion_kwargs = (
            {} if dfpb_skip_fusion_kwargs is None else dict(dfpb_skip_fusion_kwargs)
        )
        dfpb_skip_fusion_stage_kwargs = dfpb_skip_fusion_kwargs.pop('stage_kwargs', {})
        dfpb_skip_fusion_stage_kwargs = {
            normalize_skip_fusion_stage(stage_name): kwargs
            for stage_name, kwargs in dfpb_skip_fusion_stage_kwargs.items()
        }

        def normalize_block_bamm_stage(stage_name):
            if not isinstance(stage_name, str):
                raise ValueError(f"Block BAMM stage must be a string, got {stage_name}.")
            if stage_name.startswith('enc'):
                enc_idx = int(stage_name[3:])
                if enc_idx < 1 or enc_idx > len(enc_blk_nums):
                    raise ValueError(f"Encoder block BAMM stage out of range: {stage_name}.")
                return stage_name
            if stage_name.startswith('dec'):
                dec_idx = int(stage_name[3:])
                if dec_idx < 1 or dec_idx > len(dec_blk_nums):
                    raise ValueError(f"Decoder block BAMM stage out of range: {stage_name}.")
                return stage_name
            raise ValueError(f"Unknown block BAMM stage: {stage_name}.")

        block_bamm_stages = {
            normalize_block_bamm_stage(stage_name)
            for stage_name in raw_block_bamm_stages
        }
        block_bamm_kwargs = {} if block_bamm_kwargs is None else dict(block_bamm_kwargs)
        block_bamm_stage_kwargs = block_bamm_kwargs.pop('stage_kwargs', {})
        block_bamm_stage_kwargs = {
            normalize_block_bamm_stage(stage_name): kwargs
            for stage_name, kwargs in block_bamm_stage_kwargs.items()
        }

        def normalize_polar_moe_stage(stage_name):
            if not isinstance(stage_name, str):
                raise ValueError(f"Polar MoE stage must be a string, got {stage_name}.")
            if stage_name == 'middle':
                return stage_name
            if stage_name.startswith('enc'):
                enc_idx = int(stage_name[3:])
                if enc_idx < 1 or enc_idx > len(enc_blk_nums):
                    raise ValueError(f"Encoder Polar MoE stage out of range: {stage_name}.")
                return stage_name
            if stage_name.startswith('dec'):
                dec_idx = int(stage_name[3:])
                if dec_idx < 1 or dec_idx > len(dec_blk_nums):
                    raise ValueError(f"Decoder Polar MoE stage out of range: {stage_name}.")
                return stage_name
            raise ValueError(f"Unknown Polar MoE stage: {stage_name}.")

        polar_moe_stages = {
            normalize_polar_moe_stage(stage_name)
            for stage_name in raw_polar_moe_stages
        }
        polar_moe_kwargs = {} if polar_moe_kwargs is None else dict(polar_moe_kwargs)
        polar_moe_stage_kwargs = polar_moe_kwargs.pop('stage_kwargs', {})
        polar_moe_stage_kwargs = {
            normalize_polar_moe_stage(stage_name): kwargs
            for stage_name, kwargs in polar_moe_stage_kwargs.items()
        }
        polar_moe_block_indices = polar_moe_kwargs.pop('block_indices', {})
        polar_moe_block_indices = {
            normalize_polar_moe_stage(stage_name): indices
            for stage_name, indices in polar_moe_block_indices.items()
        }

        def should_use_polar_moe(stage_name, block_idx, num_blocks):
            if not (use_polar_moe and stage_name in polar_moe_stages):
                return False
            indices = polar_moe_block_indices.get(stage_name)
            if indices is None:
                return True
            if isinstance(indices, str):
                if indices == 'all':
                    return True
                if indices == 'last':
                    return block_idx == num_blocks - 1
                raise ValueError(f"Unknown Polar MoE block selector: {indices}.")

            selected = set()
            for idx in indices:
                idx = int(idx)
                if idx < 0:
                    idx = num_blocks + idx
                if idx < 0 or idx >= num_blocks:
                    raise ValueError(
                        f"Polar MoE block index {idx} out of range for {stage_name} "
                        f"with {num_blocks} blocks."
                    )
                selected.add(idx)
            return block_idx in selected

        def normalize_mccm_stage(stage_name):
            if not isinstance(stage_name, str):
                raise ValueError(f"MCCM stage must be a string, got {stage_name}.")
            if stage_name.startswith('enc'):
                enc_idx = int(stage_name[3:])
                if enc_idx < 1 or enc_idx > len(enc_blk_nums):
                    raise ValueError(f"Encoder MCCM stage out of range: {stage_name}.")
                return stage_name
            if stage_name.startswith('dec'):
                dec_idx = int(stage_name[3:])
                if dec_idx < 1 or dec_idx > len(dec_blk_nums):
                    raise ValueError(f"Decoder MCCM stage out of range: {stage_name}.")
                return stage_name
            raise ValueError(f"Unknown MCCM stage: {stage_name}.")

        mccm_stages = {
            normalize_mccm_stage(stage_name)
            for stage_name in raw_mccm_stages
        }
        mccm_kwargs = {} if mccm_kwargs is None else dict(mccm_kwargs)
        mccm_stage_kwargs = mccm_kwargs.pop('stage_kwargs', {})
        mccm_stage_kwargs = {
            normalize_mccm_stage(stage_name): kwargs
            for stage_name, kwargs in mccm_stage_kwargs.items()
        }

        def normalize_sfda_stage(stage_name):
            if not isinstance(stage_name, str):
                raise ValueError(f"SFDA stage must be a string, got {stage_name}.")
            if stage_name == 'middle':
                return stage_name
            if stage_name.startswith('enc'):
                enc_idx = int(stage_name[3:])
                if enc_idx < 1 or enc_idx > len(enc_blk_nums):
                    raise ValueError(f"Encoder SFDA stage out of range: {stage_name}.")
                return stage_name
            raise ValueError(f"Unknown SFDA stage: {stage_name}.")

        sfda_stages = {
            normalize_sfda_stage(stage_name)
            for stage_name in raw_sfda_stages
        }
        sfda_kwargs = {} if sfda_kwargs is None else dict(sfda_kwargs)
        sfda_stage_kwargs = sfda_kwargs.pop('stage_kwargs', {})
        sfda_stage_kwargs = {
            normalize_sfda_stage(stage_name): kwargs
            for stage_name, kwargs in sfda_stage_kwargs.items()
        }

        def register_dfpb_skip_fusion(channels, stage_name):
            if use_dfpb_skip_fusion and stage_name in dfpb_skip_fusion_stages:
                kwargs = dict(dfpb_skip_fusion_kwargs)
                kwargs.update(dfpb_skip_fusion_stage_kwargs.get(stage_name, {}))
                fusion_type = kwargs.pop('fusion_type', 'gated')
                fusion_cls = DFPB_SKIP_FUSION_REGISTRY.get(fusion_type)
                if fusion_cls is None:
                    raise ValueError(
                        f"Unknown fusion_type '{fusion_type}'. "
                        f"Available: {list(DFPB_SKIP_FUSION_REGISTRY.keys())}"
                    )
                self.dfpb_skip_fusion_modules[stage_name] = fusion_cls(
                    channels=channels,
                    **kwargs,
                )

        def register_mccm(channels, stage_name):
            if use_mccm and stage_name in mccm_stages:
                kwargs = dict(mccm_kwargs)
                kwargs.update(mccm_stage_kwargs.get(stage_name, {}))
                self.mccm_modules[stage_name] = MultiScaleContextCalibration(
                    channels=channels,
                    **kwargs,
                )

        def register_sfda(channels, stage_name):
            if use_sfda and stage_name in sfda_stages:
                kwargs = dict(sfda_kwargs)
                kwargs.update(sfda_stage_kwargs.get(stage_name, {}))
                self.sfda_modules[stage_name] = SpatialFrequencyDegradationAlignment(
                    channels=channels,
                    **kwargs,
                )

        def make_naf_blocks(channels, num_blocks, stage_name):
            kwargs = dict(block_bamm_kwargs)
            kwargs.update(block_bamm_stage_kwargs.get(stage_name, {}))
            enable_block_bamm = use_block_bamm and stage_name in block_bamm_stages
            polar_kwargs = dict(polar_moe_kwargs)
            polar_kwargs.update(polar_moe_stage_kwargs.get(stage_name, {}))
            blocks = []
            for block_idx in range(num_blocks):
                blocks.append(
                    NAFBlock(
                        channels,
                        use_block_bamm=enable_block_bamm,
                        block_bamm_kwargs=kwargs,
                        use_polar_moe=should_use_polar_moe(stage_name, block_idx, num_blocks),
                        polar_moe_kwargs=polar_kwargs,
                    )
                )
            return blocks

        chan = width
        for enc_idx, num in enumerate(enc_blk_nums, start=1):
            stage_name = f'enc{enc_idx}'
            self.encoders.append(
                nn.Sequential(
                    *make_naf_blocks(chan, num, stage_name)
                )
            )
            register_sfda(chan, stage_name)
            register_mccm(chan, stage_name)
            self.downs.append(
                nn.Conv2d(chan, 2*chan, 2, 2)
            )
            chan = chan * 2

        self.middle_blks = \
            nn.Sequential(
                *make_naf_blocks(chan, middle_blk_num, 'middle')
            )
        register_sfda(chan, 'middle')

        for dec_idx, num in enumerate(dec_blk_nums, start=1):
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            stage_name = f'dec{dec_idx}'
            register_dfpb_skip_fusion(chan, stage_name)
            register_mccm(chan, stage_name)
            self.decoders.append(
                nn.Sequential(
                    *make_naf_blocks(chan, num, stage_name)
                )
            )

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []

        for enc_idx, (encoder, down) in enumerate(zip(self.encoders, self.downs), start=1):
            x = encoder(x)
            x = self._apply_sfda(f'enc{enc_idx}', x)
            x = self._apply_mccm(f'enc{enc_idx}', x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)
        x = self._apply_sfda('middle', x)

        for dec_idx, (decoder, up, enc_skip) in enumerate(zip(self.decoders, self.ups, encs[::-1]), start=1):
            x = up(x)
            x = self._fuse_skip(f'dec{dec_idx}', x, enc_skip)
            x = decoder(x)
            x = self._apply_mccm(f'dec{dec_idx}', x)

        x = self.ending(x)
        x = x + inp

        return x[:, :, :H, :W]

    def _fuse_skip(self, stage_name, x_dec, x_skip):
        if stage_name in self.dfpb_skip_fusion_modules:
            return self.dfpb_skip_fusion_modules[stage_name](x_dec, x_skip)
        return x_dec + x_skip

    def _apply_mccm(self, stage_name, x):
        if stage_name in self.mccm_modules:
            return self.mccm_modules[stage_name](x)
        return x

    def _apply_sfda(self, stage_name, x):
        if stage_name in self.sfda_modules:
            return self.sfda_modules[stage_name](x)
        return x

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x

class NAFNetLocal(Local_Base, NAFNet):
    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)

        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))

        self.eval()
        with torch.no_grad():
            self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)


if __name__ == '__main__':
    img_channel = 3
    width = 32

    # enc_blks = [2, 2, 4, 8]
    # middle_blk_num = 12
    # dec_blks = [2, 2, 2, 2]

    enc_blks = [1, 1, 1, 28]
    middle_blk_num = 1
    dec_blks = [1, 1, 1, 1]
    
    net = NAFNet(img_channel=img_channel, width=width, middle_blk_num=middle_blk_num,
                      enc_blk_nums=enc_blks, dec_blk_nums=dec_blks)


    inp_shape = (3, 256, 256)

    from ptflops import get_model_complexity_info

    macs, params = get_model_complexity_info(net, inp_shape, verbose=False, print_per_layer_stat=False)

    params = float(params[:-3])
    macs = float(macs[:-4])

    print(macs, params)

# if __name__ == '__main__':
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#     net = NAFNet(img_channel=3, width=64).to(device)
#     net.eval()

#     total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
#     print(f"Total trainable parameters: {total_params / 1e6:.2f} M")

#     dummy = torch.randn(1, 3, 256, 256).to(device)

#     with torch.no_grad():
#         for _ in range(3):
#             _ = net(dummy)
#         if torch.cuda.is_available():
#             torch.cuda.synchronize()

#         iterations = 20
#         start_time = time.time()
#         for _ in range(iterations):
#             out = net(dummy)
#         if torch.cuda.is_available():
#             torch.cuda.synchronize()
#         end_time = time.time()
#         avg_time = (end_time - start_time) / iterations



#     print(f"Average Inference Time: {avg_time * 1000:.2f} ms (over {iterations} runs)")
#     print(device)
