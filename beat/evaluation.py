# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluation of trained BEAT models on the test sessions (used by the run_*.py scripts).

Aggregation (Sect. 4.1 of the paper): metrics are computed per window and per beat
within each test session; Protocol 1 averages the ten test sessions, Protocol 2
averages the sessions of each held-out subject and then the ten subjects. With several
seeds, the table value is the mean over seeds and +- is the SD (ddof=1) across seeds.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_sessions
from .metrics import METRIC_KEYS, mean_over, session_metrics
from .model import build_model
from .splits import get_folds, scan_subjects

INFERENCE_PREFIXES = ("backbone.", "anchor_head.", "reg_template.", "null_cond")


def load_inference_model(ckpt_path, cfg, device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in state["model"].items() if k.startswith(INFERENCE_PREFIXES)}
    model = build_model(cfg, train_heads=False)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict_session(model, session, data_root, device, batch_size=8):
    """batch_size=8 reproduces the paper's predictions bit for bit (cuDNN kernel choice
    depends on the batch size; other sizes differ at the 1e-3 level)."""
    loader = DataLoader(load_sessions([session], data_root), batch_size=batch_size,
                        shuffle=False, num_workers=2)
    preds, gts, ancs = [], [], []
    for sst, lab in loader:
        ecg, _, _ = model(sst.to(device))
        preds.append(ecg[:, 0].float().cpu().numpy())
        gts.append(lab["ecg"][:, 0].numpy())
        ancs.append(lab["anchor"][:, 0].numpy())
    return np.concatenate(preds), np.concatenate(gts), np.concatenate(ancs)


def evaluate_run(run_dir, protocol, cfg, device, dump_dir=None):
    data_root = cfg["data"]["data_root"]
    per_session = {}
    for fold in get_folds(protocol, data_root):
        ckpt = Path(run_dir) / f"{fold['name']}.best.pt"
        model = load_inference_model(ckpt, cfg, device)
        for s in fold["test"]:
            p, g, a = predict_session(model, s, data_root, device)
            per_session[s] = session_metrics(p, g, a)
            if dump_dir is not None:
                np.savez_compressed(Path(dump_dir) / f"{Path(run_dir).name}_session{s}.npz",
                                    pred=p, gt=g, anchor=a)
    if protocol == "p1":
        return mean_over(list(per_session.values())), {}, per_session
    s2subj = {s: subj for subj, ss in scan_subjects(data_root).items() for s in ss}
    by_subj = defaultdict(list)
    for s, m in per_session.items():
        by_subj[s2subj[s]].append(m)
    per_subject = {subj: mean_over(ms) for subj, ms in by_subj.items()}
    return mean_over(list(per_subject.values())), per_subject, per_session


def summarize(protocol, run_dirs, cfg, device, dump_dir=None):
    """Evaluate several seeds; returns (summary {metric: {mean, sd}}, per-run results)."""
    results = {}
    for run in run_dirs:
        overall, per_subject, per_session = evaluate_run(run, protocol, cfg, device, dump_dir)
        results[str(run)] = {"overall": overall, "per_subject": per_subject,
                             "per_session": {str(k): v for k, v in per_session.items()}}
        print(f"  {run}: PCC {overall['PCC_pct']:.2f}  MDR {overall['MDR_pct']:.2f}", flush=True)
    summary = {}
    for k in METRIC_KEYS:
        v = np.array([results[str(r)]["overall"][k] for r in run_dirs])
        summary[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return summary, results
