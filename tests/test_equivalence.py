# SPDX-License-Identifier: AGPL-3.0-or-later
"""Equivalence check against predictions dumped from the original research code.

For every fold, runs this package on the test sessions with the original checkpoint
and compares, window by window, with the stored alpha=0 predictions (npz with keys
pred, gt). Not part of the public test suite: it needs the authors' dumps.

    python tests/test_equivalence.py --ckpt_dir <dir with f0..f4.best.pt> \
        --dump_glob '<dir>/e1_noptime_s0_{fold}.npz' --data_root <data>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beat.evaluation import load_inference_model, predict_session  # noqa: E402
from beat.splits import get_folds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/beat.yaml")
    ap.add_argument("--protocol", default="p2")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--dump_glob", required=True, help="path with {fold} placeholder")
    ap.add_argument("--data_root", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg["data"]["data_root"] = a.data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    worst = 0.0
    for fold in get_folds(a.protocol, a.data_root):
        ref = np.load(a.dump_glob.format(fold=fold["name"]))
        model = load_inference_model(Path(a.ckpt_dir) / f"{fold['name']}.best.pt", cfg, device)
        out = [predict_session(model, s, a.data_root, device) for s in fold["test"]]
        # the original evaluation stored (y + 1) / 2; metrics are invariant to this
        pred = ((torch.from_numpy(np.concatenate([o[0] for o in out])) + 1) / 2).numpy()
        gt = np.concatenate([o[1] for o in out])
        assert pred.shape == ref["pred"].shape, (pred.shape, ref["pred"].shape)
        assert np.array_equal(gt, ref["gt"]), "window order differs from the reference dump"
        d = float(np.max(np.abs(pred - ref["pred"])))
        scale = float(np.max(np.abs(ref["pred"])))
        worst = max(worst, d / scale)
        print(f"{fold['name']}: {pred.shape[0]} windows, max |diff| = {d:.3e} "
              f"(relative {d / scale:.2e}), bit-identical: {np.array_equal(pred, ref['pred'])}")
    print(f"worst relative difference: {worst:.2e}")


if __name__ == "__main__":
    main()
