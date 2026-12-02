# SPDX-License-Identifier: AGPL-3.0-or-later
"""BEAT: radar SST map -> ECG via R-peak anchors and learnable beat kernels.

    c   = backbone(X)                                  shared feature (B, 256, 120)
    rho = sigmoid(z_a),  z_a = anchor_head(c)          soft R-peak train (B, 1, 800)
    y   = sum_k (rho * w_k(c)) (*) psi_k + lam_res * r(c)    (Eq. 2 of the paper)

Attribute names (backbone, anchor_head, reg_template, null_cond, ppi_head,
contrastive_head) match the training code used for the paper, so the released
checkpoints load with strict=True.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import RexoFPNBackbone


class AnchorHead(nn.Module):
    """Shared feature (B, C, 120) -> R-peak logits z_a (B, 1, 800)."""

    def __init__(self, cond_dim: int = 256, ecg_len: int = 800):
        super().__init__()
        self.ecg_len = ecg_len
        self.up1 = nn.ConvTranspose1d(cond_dim, 128, kernel_size=4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1)
        self.conv1 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.head = nn.Conv1d(32, 1, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        x = self.act(self.up1(cond))
        x = self.act(self.up2(x))
        x = F.interpolate(x, size=self.ecg_len, mode="linear", align_corners=False)
        x = self.act(self.conv1(x))
        return self.head(x)


class _ConvBlock(nn.Module):
    """Conv1d -> GroupNorm -> SiLU residual block (length-preserving)."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.gn1 = nn.GroupNorm(min(8, ch), ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.gn2 = nn.GroupNorm(min(8, ch), ch)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class BeatKernelDecoder(nn.Module):
    """Places K learnable beat kernels psi_k at the soft R-peak train rho (Eq. 2).

    w_k(c) are per-sample softmax weights from a morph head; r(c) is a residual head
    scaled by lam_res. The kernel convolution is zero-padded to keep the length.
    """

    def __init__(self, cond_dim: int = 256, ecg_len: int = 800, hidden: int = 128,
                 n_blocks_cond: int = 2, n_basis: int = 4, beat_len: int = 201,
                 residual: bool = True, lam_res: float = 0.3):
        super().__init__()
        if beat_len % 2 == 0:
            raise ValueError(f"beat_len must be odd, got {beat_len}")
        self.ecg_len = ecg_len
        self.n_basis = n_basis
        self.lam_res = lam_res
        self._pad = beat_len // 2
        self.in_proj = nn.Conv1d(cond_dim, hidden, kernel_size=1)
        self.cond_blocks = nn.Sequential(*[_ConvBlock(hidden) for _ in range(n_blocks_cond)])
        self.morph_head = nn.Conv1d(hidden, n_basis, kernel_size=1)
        self.beat_basis = nn.Parameter(torch.randn(n_basis, 1, beat_len) * 0.02)
        self.residual_head = nn.Conv1d(hidden, 1, kernel_size=1) if residual else None

    def forward(self, cond: torch.Tensor, rho: torch.Tensor, return_parts: bool = False):
        h = self.cond_blocks(self.in_proj(cond))
        h = F.interpolate(h, size=self.ecg_len, mode="linear", align_corners=False)
        w = torch.softmax(self.morph_head(h), dim=1)                     # (B, K, L)
        beats = F.conv1d(rho * w, self.beat_basis, padding=self._pad, groups=self.n_basis)
        kernel_path = beats.sum(dim=1, keepdim=True)                     # (B, 1, L)
        residual = (self.lam_res * self.residual_head(h)
                    if self.residual_head is not None else torch.zeros_like(kernel_path))
        ecg = kernel_path + residual
        if return_parts:
            return ecg, {"kernel_path": kernel_path, "residual": residual, "weights": w}
        return ecg


class HRPHead(nn.Module):
    """Heart-rate prediction head (train only): c -> logits over mean R-R classes."""

    def __init__(self, cond_dim: int = 256, n_bins: int = 260, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cond_dim, hidden, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2), nn.GELU(),
        )
        self.proj = nn.Linear(hidden, n_bins)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(cond).mean(dim=-1))


class XSAHead(nn.Module):
    """Cross-subject alignment projection head (train only): pooled c -> unit embedding."""

    def __init__(self, cond_dim: int = 256, hidden: int = 128, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, proj_dim))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(pooled), dim=-1)


class BEAT(nn.Module):
    def __init__(self, backbone_cfg: dict = None, decoder_cfg: dict = None,
                 cond_len: int = 120, ecg_len: int = 800, hrp_bins: int = 260,
                 train_heads: bool = True):
        super().__init__()
        bcfg = dict(backbone_cfg or {})
        emb = bcfg.pop("embed_dim", 256)
        self.backbone = RexoFPNBackbone(embed_dim=emb, cond_len=cond_len, **bcfg)
        cdim = self.backbone.embed_dim
        self.anchor_head = AnchorHead(cond_dim=cdim, ecg_len=ecg_len)
        self.reg_template = BeatKernelDecoder(cond_dim=cdim, ecg_len=ecg_len,
                                              **(decoder_cfg or {}))
        # learned placeholder that replaces c in a fraction of training windows
        self.null_cond = nn.Parameter(torch.zeros(1, cdim, cond_len))
        self.train_heads = bool(train_heads)
        if self.train_heads:
            self.ppi_head = HRPHead(cond_dim=cdim, n_bins=hrp_bins)
            self.contrastive_head = XSAHead(cond_dim=cdim)

    def encode(self, sst: torch.Tensor, cond_dropout_mask: torch.Tensor = None):
        cond = self.backbone(sst)
        if cond_dropout_mask is not None:
            m = cond_dropout_mask.to(cond.device).view(-1, 1, 1)
            cond = torch.where(m, self.null_cond.expand_as(cond), cond)
        return cond

    def forward(self, sst: torch.Tensor, cond_dropout_mask: torch.Tensor = None):
        """Returns (ecg (B,1,800), anchor_logits (B,1,800), cond (B,256,120))."""
        cond = self.encode(sst, cond_dropout_mask)
        anchor_logits = self.anchor_head(cond)
        ecg = self.reg_template(cond, torch.sigmoid(anchor_logits))
        return ecg, anchor_logits, cond


def build_model(cfg: dict, train_heads: bool = True) -> BEAT:
    m = cfg["model"]
    return BEAT(backbone_cfg=m.get("backbone"), decoder_cfg=m.get("decoder"),
                hrp_bins=int(m.get("hrp_bins", 260)), train_heads=train_heads)
