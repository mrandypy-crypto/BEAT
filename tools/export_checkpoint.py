# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strip a training checkpoint to the weights needed for inference.

Keeps the EMA weights of the backbone, anchor head, beat-kernel decoder, and the
learned placeholder; drops the train-only HRP/XSA heads, the non-EMA copy, and any
modules of the original research code that BEAT does not use.

    python tools/export_checkpoint.py --src path/to/f0.best.pt --dst release/p2_s0/f0.best.pt
"""
import argparse
from pathlib import Path

import torch

KEEP = ("backbone.", "anchor_head.", "reg_template.", "null_cond")


def export(src, dst, meta=None):
    state = torch.load(src, map_location="cpu", weights_only=False)
    sd = {k: v.clone() for k, v in state["model"].items() if k.startswith(KEEP)}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd, "epoch": state.get("epoch"), "meta": meta or {}}, dst)
    return sum(v.numel() * v.element_size() for v in sd.values()) / 2 ** 20


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    print(f"{a.dst}: {export(a.src, a.dst):.1f} MB")
