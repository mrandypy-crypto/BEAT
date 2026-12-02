# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the BEAT results of the paper (Tables 2 and 5) from the released weights.

    python run_reproduce.py

No arguments: all settings are fixed below. Download beat_weights_p1.zip and
beat_weights_p2.zip from the GitHub release and unzip them into WEIGHTS_DIR, and place
the RFcardi data at DATA_ROOT (or edit the path). Prints the paper value next to the
reproduced value for every metric and writes all per-subject/per-session values to OUT_JSON.
"""
import json
from pathlib import Path

import torch
import yaml

from beat.evaluation import summarize
from beat.paper_values import comparison_table

# ------------------------------------------------------------------ settings
ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "beat.yaml"
DATA_ROOT = ROOT / "data" / "data_RFcardi"      # folders obj<k>_<session>_...
WEIGHTS_DIR = ROOT / "weights"                  # p1_s0..p1_s2, p2_s0..p2_s2
SEEDS = (0, 1, 2)
PROTOCOLS = ("p1", "p2")
OUT_JSON = ROOT / "results" / "reproduce_released_weights.json"
# ---------------------------------------------------------------------------


def main():
    cfg = yaml.safe_load(open(CONFIG))
    cfg["data"]["data_root"] = str(DATA_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report, out = [], {}
    for protocol in PROTOCOLS:
        runs = [WEIGHTS_DIR / f"{protocol}_s{s}" for s in SEEDS]
        missing = [str(r) for r in runs if not r.is_dir()]
        if missing:
            raise FileNotFoundError(f"missing weights: {missing}; unzip the release archives "
                                    f"into {WEIGHTS_DIR}")
        print(f"[{protocol}] evaluating {len(runs)} seeds", flush=True)
        summary, results = summarize(protocol, runs, cfg, device)
        out[protocol] = {"summary": summary, "runs": results}
        report.append(comparison_table(protocol, summary))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print("\n" + "\n\n".join(report))
    print(f"\nsaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
