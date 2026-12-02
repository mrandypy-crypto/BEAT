# SPDX-License-Identifier: AGPL-3.0-or-later
"""BEAT values reported in the paper (mean, SD over seeds 0-2), for comparison.

Table 2 (both protocols) and Table 5 (Protocol 1, beat level).
"""
PAPER = {
    "p1": {"PCC_pct": (73.49, 0.18), "MDR_pct": (3.45, 0.22), "F1_pct": (98.02, 0.17),
           "Peak_ms": (8.99, 0.13), "MSE_x100": (0.88, 0.01),
           "Se_pct": (96.55, 0.22), "PPV_pct": (99.56, 0.11), "FP_per_min": (0.33, 0.08),
           "HR_MAE_bpm": (0.68, 0.13), "HR_r": (0.83, 0.06), "IBI_MAE_ms": (8.50, 0.36),
           "IBI_incl_missed_MAE_ms": (15.24, 2.68)},
    "p2": {"PCC_pct": (59.00, 0.08), "MDR_pct": (4.40, 0.09), "F1_pct": (97.30, 0.06),
           "Peak_ms": (14.33, 0.08), "MSE_x100": (1.41, 0.00)},
}
LABELS = {"PCC_pct": "PCC (%)", "MDR_pct": "MDR (%)", "F1_pct": "F1 (%)", "Peak_ms": "Peak error (ms)",
          "MSE_x100": "MSE x100", "Se_pct": "Sensitivity (%)", "PPV_pct": "PPV (%)",
          "FP_per_min": "False positives / min", "HR_MAE_bpm": "HR MAE (bpm)",
          "HR_r": "HR r, within session", "IBI_MAE_ms": "IBI MAE, matched (ms)",
          "IBI_incl_missed_MAE_ms": "IBI MAE, incl. missed (ms)"}


def comparison_table(protocol, summary):
    """Text table: paper value vs this run, and the difference in units of the paper SD."""
    title = {"p1": "Protocol 1 (session split)", "p2": "Protocol 2 (subject split)"}[protocol]
    lines = [title, f"{'metric':<28}{'paper':>16}{'this run':>16}{'diff':>9}"]
    for k, (m, sd) in PAPER[protocol].items():
        r = summary[k]
        lines.append(f"{LABELS[k]:<28}{m:>9.2f} ± {sd:<4.2f}{r['mean']:>9.2f} ± {r['sd']:<4.2f}"
                     f"{r['mean'] - m:>+9.2f}")
    return "\n".join(lines)
