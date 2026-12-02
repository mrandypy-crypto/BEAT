# SPDX-License-Identifier: AGPL-3.0-or-later
"""Data-free checks: model shapes, losses, and metrics. Run with `python -m pytest tests`."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.losses import anchor_loss, base_loss, hrp_loss, mean_rr_from_anchor, xsa_loss  # noqa: E402
from beat.metrics import session_metrics  # noqa: E402
from beat.model import build_model  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "beat.yaml"))


def _anchor(B=4, rr=160):
    a = torch.zeros(B, 1, 800)
    a[:, 0, 40::rr] = 1.0
    return a


def test_forward_shapes():
    model = build_model(CFG).eval()
    with torch.no_grad():
        ecg, logits, cond = model(torch.rand(2, 10, 71, 120))
    assert ecg.shape == (2, 1, 800) and logits.shape == (2, 1, 800) and cond.shape == (2, 256, 120)


def test_losses_finite_and_backprop():
    model = build_model(CFG)
    ecg, logits, cond = model(torch.rand(4, 10, 71, 120))
    gt = torch.sin(torch.linspace(0, 30, 800)).repeat(4, 1, 1)
    anc = _anchor()
    loss = (base_loss(ecg, gt) + anchor_loss(logits, anc) + hrp_loss(model.ppi_head(cond), anc)
            + xsa_loss(cond, anc, model.contrastive_head))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.anchor_head.head.weight.grad is not None


def test_mean_rr_target():
    tgt, valid = mean_rr_from_anchor(_anchor(rr=160))
    assert valid.all() and (tgt == 160).all()      # 160 samples = 800 ms


def test_metrics_perfect_prediction():
    t = np.arange(800)
    anc = np.zeros(800)
    anc[40::160] = 1.0
    ecg = np.exp(-0.5 * ((t[None, :] - np.arange(40, 800, 160)[:, None]) / 4.0) ** 2).sum(0)
    m = session_metrics(ecg[None], ecg[None], anc[None])
    assert abs(m["PCC_pct"] - 100) < 1e-6 and m["MDR_pct"] == 0 and m["F1_pct"] == 100
