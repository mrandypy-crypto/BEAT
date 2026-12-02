# Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
# Copyright (c) Facebook, Inc. and its affiliates
# SPDX-License-Identifier: AGPL-3.0-or-later
# SPDX-License-Identifier: Apache-2.0
#
# ResNet + FPN backbone ported from REXO (radar-bbox-diffusion, MERL), whose
# module_rexo/util/{resnet.py,fpn.py} derive from detectron2 (Facebook, Apache-2.0).
# Only the detectron2 glue (registry/cfg/distributed/logger, FrozenBN) was removed so
# that the module runs standalone; the architecture code is unchanged. Used in BEAT
# under AGPL-3.0-or-later (see LICENSE and NOTICE.md).
"""REXO ResNet + FPN backbone, ported self-contained from radar-bbox-diffusion (REXO,
AAAI 2026, MERL) module_rexo/util/{resnet.py,fpn.py,...}.

This REPLACES the RFcardi DCN-ResNet entirely with REXO's bottom-up ResNet (R18/R34,
BasicBlock + BasicStem) plus the detectron2-style FPN neck, trained FROM SCRATCH (no
RFcardi/SOTA weights). The architecture code (BasicStem/BasicBlock/ResNet/FPN) is copied
faithfully; only the detectron2 glue (registry/cfg/distributed/comm/logger, FrozenBN) is
dropped and replaced with a minimal get_norm + Conv2d so it runs standalone in this repo.

Exposes the SAME (B, embed_dim, cond_len) condition interface as RFcardiBackbone /
VGGTBackbone so the RDDM head plugs in unchanged.

forward: sst (B,10,71,120) -> ResNet {res2..res5} -> FPN {p2..p5} (all @ fpn_channels)
         -> mean over freq axis H per level -> linear-resample time to cond_len
         -> sum levels -> 1x1 adapter -> (B, embed_dim, cond_len).
"""
import math
from collections import namedtuple

import fvcore.nn.weight_init as weight_init
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- minimal detectron2 substitutes -------------------------------------------------
ShapeSpec = namedtuple("ShapeSpec", ["channels", "stride"])


def get_norm(norm, out_channels):
    if norm is None or norm == "":
        return None
    return {
        "BN": lambda c: nn.BatchNorm2d(c),
        "GN": lambda c: nn.GroupNorm(32, c),
    }[norm](out_channels)


class Conv2d(nn.Conv2d):
    """detectron2-style Conv2d that applies an optional norm + activation after the conv."""

    def __init__(self, *args, norm=None, activation=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = self._conv_forward(x, self.weight, self.bias)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class CNNBlockBase(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        return self


class Backbone(nn.Module):
    @property
    def size_divisibility(self):
        return 0


# ---- DeformConv2d (lever B): ported verbatim from the official SOTA DCNResNet ----------
# Source: radarODE_transfer/nets/backbone/dcnv2.py (pure-pytorch DCN v1/v2, no torchvision).
# This is the exact deformable-conv ingredient of the official DCNResNet backbone that
# reaches 69.5 PCC. Kept self-contained here (same philosophy as the ResNet/FPN ports) so
# lever B isolates the conv OPERATOR (plain 3x3 -> deformable) at fixed W=30 resolution.
class DeformConv2d(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        """modulation=True => Modulated Deformable Convolution (Deformable ConvNets v2)."""
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)

        self.p_conv = nn.Conv2d(inc, 2 * kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_backward_hook(self._set_lr)

        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))

    def forward(self, x):
        offset = self.p_conv(x)
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))

        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2

        if self.padding:
            x = self.zero_padding(x)

        # (b, 2N, h, w)
        p = self._get_p(offset, dtype)

        # (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2) - 1), torch.clamp(q_lt[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2) - 1), torch.clamp(q_rb[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        # clip p
        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2) - 1), torch.clamp(p[..., N:], 0, x.size(3) - 1)], dim=-1)

        # bilinear kernel (b, h, w, N)
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # (b, c, h, w, N)
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt

        # modulation
        if self.modulation:
            m = m.contiguous().permute(0, 2, 3, 1)
            m = m.unsqueeze(dim=1)
            m = torch.cat([m for _ in range(x_offset.size(1))], dim=1)
            x_offset *= m

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)
        return out

    def _get_p_n(self, N, dtype):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1))
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        p_n = p_n.view(1, 2 * N, 1, 1).type(dtype)
        return p_n

    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride),
            torch.arange(1, w * self.stride + 1, self.stride))
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)
        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        p_n = self._get_p_n(N, dtype)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]  # offset_x*w + offset_y
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s + ks].contiguous().view(b, c, h, w * ks) for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h * ks, w * ks)
        return x_offset


# ---- ResNet (ported verbatim from REXO resnet.py) -----------------------------------
class BasicBlock(CNNBlockBase):
    def __init__(self, in_channels, out_channels, *, stride=1, norm="BN", use_dcn=False):
        super().__init__(in_channels, out_channels, stride)
        if in_channels != out_channels:
            self.shortcut = Conv2d(in_channels, out_channels, kernel_size=1, stride=stride,
                                   bias=False, norm=get_norm(norm, out_channels))
        else:
            self.shortcut = None
        # lever B: replace conv1 (the first 3x3) with the official DeformConv2d, matching
        # the SOTA DCNResNet pattern (one DCN per block, on the first conv). conv2 stays
        # plain so the change isolates the operator. DeformConv2d carries no internal norm,
        # so we apply BN/GN separately via conv1_norm after the deformable conv.
        self.use_dcn = use_dcn
        if use_dcn:
            self.conv1 = DeformConv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
            self.conv1_norm = get_norm(norm, out_channels)
        else:
            self.conv1 = Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
                                bias=False, norm=get_norm(norm, out_channels))
            self.conv1_norm = None
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1,
                            bias=False, norm=get_norm(norm, out_channels))
        for layer in [self.conv1, self.conv2, self.shortcut]:
            # DeformConv2d does its own (zero) offset init; only fill the plain detectron2 convs.
            if layer is not None and isinstance(layer, Conv2d):
                weight_init.c2_msra_fill(layer)

    def forward(self, x):
        out = self.conv1(x)
        if self.conv1_norm is not None:
            out = self.conv1_norm(out)
        out = F.relu_(out)
        out = self.conv2(out)
        shortcut = self.shortcut(x) if self.shortcut is not None else x
        out += shortcut
        out = F.relu_(out)
        return out


class BasicStem(CNNBlockBase):
    def __init__(self, in_channels=4, out_channels=64, norm="BN", stride=4, time_stride=None,
                 time_out=None, freq_stride=None):
        # stride=4 (default, SOTA-equivalent): conv1 /2 + maxpool /2 (both axes -> /4).
        # stride=2 (lever A, isotropic): conv1 /2 + maxpool /1 -> BOTH axes /2. This doubles
        #   freq AND time resolution (4x area, a new finest FPN level, large capacity bloat),
        #   so it confounds "temporal resolution" with "capacity". CLOSED-NEG.
        # time_stride (CLEAN lever A): TOTAL time-axis (W) downsample factor for the stem,
        #   while the FREQUENCY axis (H) keeps following `stride`. The total W factor is split
        #   across conv1 and maxpool, each in {1,2}, so that no new FPN level / no frequency
        #   capacity is added -> temporal resolution is isolated as a single variable. The
        #   nominal self.stride stays = `stride` (H), so FPN topology/level-naming is unchanged.
        #     stride=4, time_stride=None/4 -> conv1 W/2 + pool W/2 = W/4 (baseline, W=30)
        #     stride=4, time_stride=2       -> conv1 W/2 + pool W/1 = W/2 (A-clean, W=60)
        #     stride=4, time_stride=1       -> conv1 W/1 + pool W/1 = W/1 (max temporal, W=120)
        # freq_stride (W↔H tradeoff ablation): TOTAL frequency-axis (H) downsample factor,
        #   split across conv1 and maxpool exactly like time_stride is for W. Default = `stride`
        #   (baseline H/4). Lets us hold stem output AREA fixed while shifting resolution
        #   between axes, to test WHICH axis carries morphology at equal capacity:
        #     A-clean (time-favoring): time_stride=2, freq_stride=4 -> (H/4, W/2)
        #     H-clean (freq-favoring): time_stride=4, freq_stride=2 -> (H/2, W/4), SAME area
        assert stride in (2, 4), stride
        super().__init__(in_channels, out_channels, stride)
        t = stride if time_stride is None else time_stride
        assert t in (1, 2, 4), t
        f = stride if freq_stride is None else freq_stride
        assert f in (1, 2, 4), f
        conv1_w_stride = 2 if t >= 2 else 1   # split total W factor t across conv1 ...
        pool_w = 2 if t >= 4 else 1           # ... and maxpool, each in {1,2}, product == t
        conv1_h_stride = 2 if f >= 2 else 1   # same split for the H (frequency) axis
        pool_h = 2 if f >= 4 else 1
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size=7,
                            stride=(conv1_h_stride, conv1_w_stride), padding=3,
                            bias=False, norm=get_norm(norm, out_channels))
        self._pool_stride = (pool_h, pool_w)
        # time_out: after pooling, area-resample the TIME axis (W) to this exact length.
        #   Lets us probe non-power-of-2 widths the stride grid {30,60,120} can't reach.
        #   Use with time_stride=1 (stem at max res W=120) so this only ever downsamples
        #   (area = anti-aliased), never invents resolution. H is left untouched.
        self._time_out = time_out
        weight_init.c2_msra_fill(self.conv1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu_(x)
        x = F.max_pool2d(x, kernel_size=3, stride=self._pool_stride, padding=1)
        if self._time_out is not None and x.shape[-1] != self._time_out:
            x = F.interpolate(x, size=(x.shape[-2], self._time_out), mode="area")
        return x


class ResNet(Backbone):
    def __init__(self, stem, stages, out_features=None, freeze_at=0):
        super().__init__()
        self.stem = stem
        current_stride = self.stem.stride
        self._out_feature_strides = {"stem": current_stride}
        self._out_feature_channels = {"stem": self.stem.out_channels}
        self.stage_names, self.stages = [], []
        if out_features is not None:
            num_stages = max([{"res2": 1, "res3": 2, "res4": 3, "res5": 4}.get(f, 0) for f in out_features])
            stages = stages[:num_stages]
        for i, blocks in enumerate(stages):
            assert len(blocks) > 0, len(blocks)
            name = "res" + str(i + 2)
            stage = nn.Sequential(*blocks)
            self.add_module(name, stage)
            self.stage_names.append(name)
            self.stages.append(stage)
            self._out_feature_strides[name] = current_stride = int(
                current_stride * np.prod([k.stride for k in blocks]))
            self._out_feature_channels[name] = blocks[-1].out_channels
        self.stage_names = tuple(self.stage_names)
        if out_features is None:
            out_features = [name]
        self._out_features = out_features
        self.freeze(freeze_at)

    def forward(self, x):
        assert x.dim() == 4, f"ResNet takes (N,C,H,W). Got {x.shape}"
        outputs = {}
        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x
        for name, stage in zip(self.stage_names, self.stages):
            x = stage(x)
            if name in self._out_features:
                outputs[name] = x
        return outputs

    def output_shape(self):
        return {name: ShapeSpec(channels=self._out_feature_channels[name],
                                stride=self._out_feature_strides[name])
                for name in self._out_features}

    def freeze(self, freeze_at=0):
        if freeze_at >= 1:
            self.stem.freeze()
        for idx, stage in enumerate(self.stages, start=2):
            if freeze_at >= idx:
                for block in stage.children():
                    block.freeze()
        return self

    @staticmethod
    def make_stage(block_class, num_blocks, *, in_channels, out_channels, **kwargs):
        blocks = []
        for i in range(num_blocks):
            curr_kwargs = {}
            for k, v in kwargs.items():
                if k.endswith("_per_block"):
                    newk = k[: -len("_per_block")]
                    curr_kwargs[newk] = v[i]
                else:
                    curr_kwargs[k] = v
            blocks.append(block_class(in_channels=in_channels, out_channels=out_channels, **curr_kwargs))
            in_channels = out_channels
        return blocks

    @staticmethod
    def make_default_stages(depth, norm="BN", dcn_stages=None):
        # dcn_stages: iterable of stage names ("res2".."res5") whose BasicBlocks use a
        # deformable conv1 (lever B). None/[] => plain backbone (baseline, unchanged).
        dcn_stages = set(dcn_stages or [])
        num_blocks_per_stage = {18: [2, 2, 2, 2], 34: [3, 4, 6, 3]}[depth]
        in_channels = [64, 64, 128, 256]
        out_channels = [64, 128, 256, 512]
        ret = []
        for idx, (n, s, i, o) in enumerate(zip(num_blocks_per_stage, [1, 2, 2, 2], in_channels, out_channels)):
            stage_name = "res" + str(idx + 2)
            ret.append(ResNet.make_stage(
                block_class=BasicBlock, num_blocks=n,
                stride_per_block=[s] + [1] * (n - 1),
                in_channels=i, out_channels=o, norm=norm,
                use_dcn=(stage_name in dcn_stages)))
        return ret


# ---- FPN (ported verbatim from REXO fpn.py, glue trimmed) ----------------------------
class FPN(Backbone):
    def __init__(self, bottom_up, in_features, out_channels, norm="", fuse_type="sum"):
        super().__init__()
        assert isinstance(bottom_up, Backbone)
        input_shapes = bottom_up.output_shape()
        strides = [input_shapes[f].stride for f in in_features]
        in_channels_per_feature = [input_shapes[f].channels for f in in_features]
        _assert_strides_are_log2_contiguous(strides)
        lateral_convs, output_convs = [], []
        use_bias = norm == ""
        for idx, in_channels in enumerate(in_channels_per_feature):
            lateral_conv = Conv2d(in_channels, out_channels, kernel_size=1, bias=use_bias,
                                  norm=get_norm(norm, out_channels))
            output_conv = Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1,
                                 bias=use_bias, norm=get_norm(norm, out_channels))
            weight_init.c2_xavier_fill(lateral_conv)
            weight_init.c2_xavier_fill(output_conv)
            stage = int(math.log2(strides[idx]))
            self.add_module("fpn_lateral{}".format(stage), lateral_conv)
            self.add_module("fpn_output{}".format(stage), output_conv)
            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)
        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]
        self.in_features = tuple(in_features)
        self.bottom_up = bottom_up
        self._out_feature_strides = {"p{}".format(int(math.log2(s))): s for s in strides}
        self._out_features = list(self._out_feature_strides.keys())
        self._out_feature_channels = {k: out_channels for k in self._out_features}
        assert fuse_type in {"avg", "sum"}
        self._fuse_type = fuse_type

    def forward(self, x):
        bottom_up_features = self.bottom_up(x)
        results = []
        prev_features = self.lateral_convs[0](bottom_up_features[self.in_features[-1]])
        results.append(self.output_convs[0](prev_features))
        for idx, (lateral_conv, output_conv) in enumerate(zip(self.lateral_convs, self.output_convs)):
            if idx > 0:
                features = bottom_up_features[self.in_features[-idx - 1]]
                top_down_features = F.interpolate(prev_features, size=features.shape[-2:], mode="nearest")
                lateral_features = lateral_conv(features)
                prev_features = lateral_features + top_down_features
                if self._fuse_type == "avg":
                    prev_features /= 2
                results.insert(0, output_conv(prev_features))
        return {f: res for f, res in zip(self._out_features, results)}

    def output_shape(self):
        return {name: ShapeSpec(channels=self._out_feature_channels[name],
                                stride=self._out_feature_strides[name])
                for name in self._out_features}


def _assert_strides_are_log2_contiguous(strides):
    for i, stride in enumerate(strides[1:], 1):
        assert stride == 2 * strides[i - 1], "Strides {} {} not log2 contiguous".format(stride, strides[i - 1])


# ---- condition-interface wrapper ----------------------------------------------------
class RexoFPNBackbone(nn.Module):
    def __init__(self, embed_dim: int = 256, cond_len: int = 120, in_chans: int = 10,
                 depth: int = 18, fpn_channels: int = 256, norm: str = "BN",
                 input_hw=(71, 120), fuse_mode: str = "sum", stem_stride: int = 4,
                 stem_time_stride=None, stem_time_out=None, stem_freq_stride=None,
                 dcn_stages=None, **_ignored):
        super().__init__()
        # fuse_mode: "sum" = sum all FPN levels (default); "finest" = use only p2 (W≈cond_len),
        # matching SOTA's single-scale (B,512,31) contract — tests the mean-collapse hypothesis
        # that summing coarse low-temporal-resolution levels (p4 W=8, p5 W=4) washes out beats.
        # A single level name ("p2".."p5") selects exactly that level (single-level ablation).
        # "multi" = do NOT sum: return every level as its OWN cond, stacked (B, n_levels, C, Lc),
        # for the per-beat-segment decoder (each level reconstructs a different intra-beat phase).
        assert fuse_mode in {"sum", "finest", "p2", "p3", "p4", "p5", "multi"}
        self.fuse_mode = fuse_mode
        stem = BasicStem(in_channels=in_chans, out_channels=64, norm=norm, stride=stem_stride,
                         time_stride=stem_time_stride, time_out=stem_time_out,
                         freq_stride=stem_freq_stride)
        stages = ResNet.make_default_stages(depth, norm=norm, dcn_stages=dcn_stages)
        out_features = ["res2", "res3", "res4", "res5"]
        resnet = ResNet(stem, stages, out_features=out_features, freeze_at=0)
        self.fpn = FPN(resnet, in_features=out_features, out_channels=fpn_channels, norm="")
        self.in_features = out_features
        self.embed_dim = embed_dim
        self.cond_channels = embed_dim   # parity with VGGTBackbone / RFcardiBackbone API
        self.cond_len = cond_len

        # Learned freq-axis (H) collapse, one Conv2d(C, C, kernel=(H_i, 1)) per FPN level,
        # mirroring SOTA SqueezeModule's Conv2d kernel (6,1) but per-level since each FPN
        # level has its own H_i. Replaces the old fixed mean(dim=2), which let supervised
        # MSE collapse the output to the dataset-mean ECG (X-j). H_i is deterministic for a
        # fixed input size, so we probe it once here to register all params before the
        # optimizer is built.
        h_per_level = self._probe_level_heights(in_chans, input_hw)
        self.freq_squeeze = nn.ModuleDict({
            name: nn.Conv2d(fpn_channels, fpn_channels, kernel_size=(h, 1))
            for name, h in h_per_level.items()
        })
        self.adapt = nn.Conv1d(fpn_channels, embed_dim, kernel_size=1)

    def _probe_level_heights(self, in_chans, input_hw):
        was_training = self.fpn.training
        self.fpn.eval()                              # eval BN so the probe doesn't pollute stats
        with torch.no_grad():
            pyr = self.fpn(torch.zeros(1, in_chans, *input_hw))
            heights = {name: pyr[name].shape[-2] for name in self.fpn._out_features}
        if was_training:
            self.fpn.train()
        return heights

    def forward(self, sst: torch.Tensor, return_presqueeze: bool = False):
        pyr = self.fpn(sst)                          # dict p2..p5, each (B, C, H_i, W_i)
        names = self.fpn._out_features
        if self.fuse_mode == "multi":
            # per-level conds, NO sum: each level squeezed+resampled+adapted independently,
            # stacked along a new level axis -> (B, n_levels, embed_dim, cond_len).
            levels = []
            for name in names:
                t = self.freq_squeeze[name](pyr[name]).squeeze(2)        # (B, C, W_i)
                t = F.interpolate(t, size=self.cond_len, mode="linear", align_corners=False)
                levels.append(self.adapt(t))                             # (B, embed_dim, cond_len)
            z = torch.stack(levels, dim=1)                               # (B, n_levels, E, Lc)
            if return_presqueeze:
                return z, z
            return z
        if self.fuse_mode == "finest":
            names = names[:1]                         # p2 only -> single-scale like SOTA
        elif self.fuse_mode in names:
            names = [self.fuse_mode]                  # single named level (p2..p5) ablation
        fused = None
        for name in names:
            p = pyr[name]
            t = self.freq_squeeze[name](p).squeeze(2)  # learned freq collapse -> (B, C, W_i)
            t = F.interpolate(t, size=self.cond_len, mode="linear", align_corners=False)
            fused = t if fused is None else fused + t
        z = self.adapt(fused)                         # (B, embed_dim, cond_len)
        if return_presqueeze:
            return z, z
        return z
