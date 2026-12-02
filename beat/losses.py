# SPDX-License-Identifier: AGPL-3.0-or-later
"""Training losses of BEAT (Sect. 3.3-3.4 of the paper).

L = lam_base * L_base + lam_anc * L_anc + lam_hrp * L_hrp + lam_xsa * L_xsa
  L_base = (1 - PCC) + MSE after per-window min-max normalization        (Eq. 4)
  L_anc  = weighted BCE between anchor logits and the binary R-peak map   (Eq. 6)
  L_hrp  = cross-entropy on the mean R-R interval class (5-ms steps)      (Eq. 8)
  L_xsa  = supervised contrastive loss, positives = same 20-ms R-R bin
"""
import torch
import torch.nn.functional as F


def shape_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """1 - Pearson correlation over time, averaged over the batch."""
    p = pred - pred.mean(dim=-1, keepdim=True)
    g = gt - gt.mean(dim=-1, keepdim=True)
    num = (p * g).sum(dim=-1)
    den = torch.sqrt((p * p).sum(dim=-1) * (g * g).sum(dim=-1)).clamp_min(1e-8)
    return (1.0 - num / den).mean()


def minmax01(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    flat = x.reshape(B, -1)
    lo = flat.min(dim=-1, keepdim=True).values
    hi = flat.max(dim=-1, keepdim=True).values
    return ((flat - lo) / (hi - lo).clamp_min(1e-8)).reshape_as(x)


def normalize_ecg_11(ecg: torch.Tensor) -> torch.Tensor:
    """Per-window min-max to [-1, 1] (training target scale)."""
    return minmax01(ecg) * 2 - 1


def nmse_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """MSE after per-window min-max normalization to [0, 1] (the evaluation scale)."""
    return F.mse_loss(minmax01(pred), minmax01(gt))


def base_loss(pred: torch.Tensor, gt: torch.Tensor, w_shape: float = 1.0,
              w_nmse: float = 1.0) -> torch.Tensor:
    return w_shape * shape_loss(pred, gt) + w_nmse * nmse_loss(pred, gt)


def anchor_loss(logits: torch.Tensor, gt_anchor: torch.Tensor,
                pos_weight: float = 50.0) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, gt_anchor, pos_weight=pw)


def mean_rr_from_anchor(gt_anchor: torch.Tensor, n_bins: int = 260, thr: float = 0.5):
    """Mean R-R interval (in samples, i.e. 5-ms steps at 200 Hz) of each window.

    Adjacent supra-threshold samples (an impulse smeared by time stretching) are merged
    into their centre. Returns (class LongTensor (B,), valid BoolTensor (B,)); windows
    with fewer than two beats are invalid.
    """
    if gt_anchor.dim() == 3:
        gt_anchor = gt_anchor[:, 0]
    B = gt_anchor.shape[0]
    tgt = torch.zeros(B, dtype=torch.long, device=gt_anchor.device)
    valid = torch.zeros(B, dtype=torch.bool, device=gt_anchor.device)
    above = gt_anchor > thr
    for b in range(B):
        idx = torch.nonzero(above[b], as_tuple=False).flatten().tolist()
        if len(idx) < 2:
            continue
        centers, run = [], [idx[0]]
        for j in idx[1:]:
            if j - run[-1] <= 1:
                run.append(j)
            else:
                centers.append(sum(run) / len(run))
                run = [j]
        centers.append(sum(run) / len(run))
        if len(centers) < 2:
            continue
        rr = sum(centers[i + 1] - centers[i] for i in range(len(centers) - 1)) / (len(centers) - 1)
        tgt[b] = max(0, min(n_bins - 1, int(round(rr))))
        valid[b] = True
    return tgt, valid


def hrp_loss(logits: torch.Tensor, gt_anchor: torch.Tensor, n_bins: int = 260) -> torch.Tensor:
    tgt, valid = mean_rr_from_anchor(gt_anchor, n_bins=n_bins)
    if int(valid.sum()) == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], tgt[valid])


def xsa_loss(cond: torch.Tensor, gt_anchor: torch.Tensor, proj_head, bin_width: int = 4,
             temperature: float = 0.1, n_bins: int = 260) -> torch.Tensor:
    """Supervised contrastive loss on the time-pooled shared feature.

    Positives are windows whose mean R-R interval falls in the same bin of `bin_width`
    samples (4 samples = 20 ms), whichever subject they come from.
    """
    z = proj_head(cond.mean(dim=-1))
    B = z.shape[0]
    rr, valid = mean_rr_from_anchor(gt_anchor, n_bins=n_bins)
    bins = torch.div(rr, bin_width, rounding_mode="floor").to(z.device)
    valid = valid.to(z.device)
    zero = z.sum() * 0.0
    if int(valid.sum()) < 2:
        return zero
    vmask = valid.view(B, 1) & valid.view(1, B)
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    pos_mask = (bins.view(B, 1) == bins.view(1, B)) & vmask & ~eye
    if int(pos_mask.sum()) == 0:
        return zero
    sim = (z @ z.t()) / temperature
    sim = sim.masked_fill(eye | ~vmask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_per_row = pos_mask.sum(dim=1)
    pos_log = log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1) / pos_per_row.clamp_min(1)
    return -(pos_log[pos_per_row > 0]).mean()
