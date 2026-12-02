# SPDX-License-Identifier: AGPL-3.0-or-later
"""Training of one BEAT fold (used by run_train.py).

train_fold writes <out>/<fold>.best.pt (EMA weights of the epoch with the lowest
validation loss) and <out>/<fold>.log. The test sessions are never loaded here.
"""
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_sessions
from .losses import (anchor_loss, base_loss, hrp_loss, nmse_loss, normalize_ecg_11,
                         shape_loss, xsa_loss)
from .model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def state_dict(self, model):
        out = {k: v.detach().clone() for k, v in model.state_dict().items()}
        out.update({k: v.clone() for k, v in self.shadow.items()})
        return out


def cosine_with_warmup(optim, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optim, f)


def training_loss(model, sst, gt_ecg, gt_anchor, t, drop):
    gt11 = normalize_ecg_11(gt_ecg)
    ecg, anchor_logits, cond = model(sst, cond_dropout_mask=drop)
    parts = {
        "base": base_loss(ecg, gt11, t["base_w_shape"], t["base_w_nmse"]),
        "anc": anchor_loss(anchor_logits, gt_anchor, t["anchor_pos_weight"]),
        "hrp": hrp_loss(model.ppi_head(cond), gt_anchor),
        "xsa": xsa_loss(cond, gt_anchor, model.contrastive_head,
                        bin_width=t["xsa_bin_width"], temperature=t["xsa_temperature"]),
    }
    total = (t["lambda_base"] * parts["base"] + t["lambda_anchor"] * parts["anc"]
             + t["lambda_hrp"] * parts["hrp"] + t["lambda_xsa"] * parts["xsa"])
    return total, parts


@torch.no_grad()
def validation_loss(model, loader, device):
    """(1 - PCC) + NMSE of the output on the validation sessions (live weights)."""
    model.eval()
    s_shape = s_nmse = n = 0.0
    for sst, lab in loader:
        sst = sst.to(device)
        gt11 = normalize_ecg_11(lab["ecg"].to(device))
        ecg, _, _ = model(sst)
        B = sst.size(0)
        s_shape += float(shape_loss(ecg, gt11)) * B
        s_nmse += float(nmse_loss(ecg, gt11)) * B
        n += B
    model.train()
    return (s_shape + s_nmse) / max(1, n)


def train_fold(cfg, fold, seed, out_dir, device):
    set_seed(seed)
    d, t = cfg["data"], cfg["training"]
    train_set = load_sessions(fold["train"], d["data_root"], aug_snr=d["aug_snr"],
                              hr_warp=d["hr_warp"], hr_warp_p=d["hr_warp_p"],
                              t_mask_cfg=d["t_mask"])
    val_set = load_sessions(fold["val"], d["data_root"])
    loader = DataLoader(train_set, batch_size=d["batch_size"], shuffle=True,
                        num_workers=d["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=d["batch_size"], shuffle=False,
                            num_workers=d["num_workers"], pin_memory=True)

    model = build_model(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = cosine_with_warmup(optim, t["epochs"] * len(loader), t["warmup_epochs"] * len(loader))
    ema = EMA(model, t["ema_decay"])

    best, bad = float("inf"), 0
    log = open(out_dir / f"{fold['name']}.log", "w")
    for epoch in range(t["epochs"]):
        model.train()
        t0, run = time.time(), 0.0
        for it, (sst, lab) in enumerate(loader):
            sst = sst.to(device, non_blocking=True)
            gt_ecg = lab["ecg"].to(device, non_blocking=True)
            gt_anchor = lab["anchor"].to(device, non_blocking=True)
            drop = torch.rand(sst.size(0), device=device) < t["cond_dropout_p"]
            total, parts = training_loss(model, sst, gt_ecg, gt_anchor, t, drop)
            optim.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            optim.step()
            sched.step()
            ema.update(model)
            run += float(total.detach())
            if it % t["log_every"] == 0:
                msg = " ".join(f"{k}={float(v.detach()):.4f}" for k, v in parts.items())
                print(f"[{fold['name']} ep{epoch:03d} it{it:04d}] total={float(total.detach()):.4f} {msg}",
                      file=log, flush=True)
        val = validation_loss(model, val_loader, device)
        improved = val < best - t["early_stop_min_delta"]
        patience = t["early_stop_patience"]
        status = "IMPROVED" if improved else f"no-improve {bad + 1}/{patience}"
        line = (f"[{fold['name']} epoch {epoch + 1}/{t['epochs']}] train={run / len(loader):.4f} "
                f"val={val:.4f} best={min(best, val):.4f} {status} ({time.time() - t0:.0f}s)")
        print(line, file=log, flush=True)
        print(line, flush=True)   # progress on the console as well
        if improved:
            best, bad = val, 0
            torch.save({"model": ema.state_dict(model), "epoch": epoch, "seed": seed,
                        "fold": fold, "config": cfg}, out_dir / f"{fold['name']}.best.pt")
        else:
            bad += 1
            if bad >= t["early_stop_patience"]:
                break
    log.close()
    return best
