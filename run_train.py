# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train BEAT from scratch for every protocol, fold, and seed, then evaluate.

    python run_train.py

No arguments: all settings are fixed below and in configs/beat.yaml. Runs strictly one
fold at a time (about 3 h in total on one RTX 4090). Finished folds are skipped when the
script is restarted. At the end, the reproduced values are printed next to the values of
the paper. GPU training is not bit-for-bit deterministic, so the retrained models agree
with the paper within the seed-to-seed variation rather than exactly.
"""
import json
from pathlib import Path

import torch
import yaml

from beat.evaluation import summarize
from beat.paper_values import comparison_table
from beat.splits import get_folds
from beat.training import train_fold

# ------------------------------------------------------------------ settings
ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "beat.yaml"
DATA_ROOT = ROOT / "data" / "data_RFcardi"      # folders obj<k>_<session>_...
RUNS_DIR = ROOT / "runs"                        # runs/<protocol>_s<seed>/<fold>.best.pt
SEEDS = (0, 1, 2)
PROTOCOLS = ("p1", "p2")
OUT_JSON = ROOT / "results" / "reproduce_retrained.json"
# ---------------------------------------------------------------------------


def main():
    cfg = yaml.safe_load(open(CONFIG))
    cfg["data"]["data_root"] = str(DATA_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for protocol in PROTOCOLS:
        folds = get_folds(protocol, str(DATA_ROOT))
        for seed in SEEDS:
            out = RUNS_DIR / f"{protocol}_s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            for fold in folds:
                done = out / f"{fold['name']}.done"
                if done.exists():
                    print(f"[{protocol} seed {seed} {fold['name']}] already trained, skipped")
                    continue
                print(f"[{protocol} seed {seed} {fold['name']}] training", flush=True)
                best = train_fold(cfg, fold, seed, out, device)
                done.write_text(f"best validation loss {best:.6f}\n")
                print(f"[{protocol} seed {seed} {fold['name']}] best validation loss {best:.4f}",
                      flush=True)

    report, res = [], {}
    for protocol in PROTOCOLS:
        print(f"[{protocol}] evaluating", flush=True)
        summary, results = summarize(protocol, [RUNS_DIR / f"{protocol}_s{s}" for s in SEEDS],
                                     cfg, device)
        res[protocol] = {"summary": summary, "runs": results}
        report.append(comparison_table(protocol, summary))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    print("\n" + "\n\n".join(report))
    print(f"\nsaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
