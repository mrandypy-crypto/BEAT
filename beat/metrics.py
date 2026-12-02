# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluation metrics (Sect. 4.2 and 4.6 of the paper), following the RFcardi evaluation.

Windows are 4 s at 200 Hz. Prediction and ground truth are min-max normalized to [0, 1]
within each window. R peaks: scipy.signal.find_peaks on the normalized signal (minimum
distance 40 samples = 200 ms, prominence 0.4); ground-truth peaks are detected on the
released R-peak map (falling back to the ECG if the map is empty).

* PCC, MSE, RMSE: per window, averaged over the windows of a session.
* Peak Error and MDR (RFcardi definition): each ground-truth peak is matched to the
  nearest predicted peak; it is missed if that peak is more than 150 ms away.
* Se, PPV, F1, FP/min: greedy one-to-one matching in ground-truth order, 150-ms window.
* HR: mean-R-R heart rate of each window; MAE and within-session correlation.
* IBI (matched beats): R-R intervals between consecutive matched beat pairs.
* IBI including missed beats: every reference R-R interval is compared with the
  predicted interval that spans its midpoint.
"""
import numpy as np
from scipy.signal import find_peaks

FS = 200
MS_PER_SAMPLE = 1000.0 / FS
MATCH_WINDOW = 30          # samples = 150 ms
PEAK_DISTANCE = 40         # samples = 200 ms
PEAK_PROMINENCE = 0.4
WINDOW_S = 4.0


def norm01(x):
    x = np.asarray(x, dtype=float)
    rng = x.max() - x.min()
    if rng < 1e-12:
        return np.zeros_like(x)
    return (x - x.min()) / rng


def r_peaks(sig, distance=PEAK_DISTANCE, prominence=PEAK_PROMINENCE):
    pk, _ = find_peaks(norm01(sig), distance=distance, prominence=prominence)
    return pk


def gt_peaks(gt, anchor):
    pk = r_peaks(anchor)
    return pk if len(pk) else r_peaks(gt)


def peak_error_and_mdr(gt_pk, pred_pk, window=MATCH_WINDOW):
    """RFcardi matching: (matched |errors| in samples, n_gt, n_missed)."""
    errors, missed = [], 0
    pred = np.asarray(pred_pk)
    for g in gt_pk:
        if len(pred) == 0:
            missed += 1
            continue
        d = np.abs(pred - g)
        j = int(np.argmin(d))
        if d[j] <= window:
            errors.append(int(d[j]))
        else:
            missed += 1
    return errors, len(gt_pk), missed


def match_beats(gt_pk, pred_pk, window=MATCH_WINDOW):
    """Greedy one-to-one matching in ground-truth order: (TP, FP, matched pairs)."""
    pred = np.asarray(pred_pk, dtype=int)
    used = np.zeros(len(pred), dtype=bool)
    tp, matched = 0, []
    for g in map(int, gt_pk):
        if len(pred) == 0:
            continue
        d = np.abs(pred - g)
        d[used] = window + 1
        j = int(np.argmin(d))
        if d[j] <= window and not used[j]:
            used[j] = True
            tp += 1
            matched.append((g, int(pred[j])))
    return tp, int((~used).sum()), matched


def hr_bpm(peaks):
    if len(peaks) < 2:
        return None
    rr = np.diff(np.sort(np.asarray(peaks, dtype=float)))
    rr = rr[rr > 0]
    if len(rr) == 0:
        return None
    return 60.0 / (float(np.mean(rr)) / FS)


def ibi_including_missed(g, p):
    g = np.sort(np.asarray(g, dtype=float))
    p = np.sort(np.asarray(p, dtype=float))
    errs, n_ref = [], 0
    for a, b in zip(g[:-1], g[1:]):
        n_ref += 1
        k = np.searchsorted(p, 0.5 * (a + b), side="right") - 1
        if 0 <= k < len(p) - 1:
            errs.append(abs((p[k + 1] - p[k]) - (b - a)) * MS_PER_SAMPLE)
    return errs, n_ref


def session_metrics(preds, gts, anchors):
    """Metrics of one session from arrays of shape (n_windows, 800)."""
    pcc, mse, rmse, peak_errs = [], [], [], []
    n_gt = n_missed = TP = FP = FN = 0
    hr_pairs, ibi_errs, ibi_all = [], [], []
    for pred, gt, anc in zip(preds, gts, anchors):
        p01, g01 = norm01(pred), norm01(gt)
        pcc.append(float(np.corrcoef(p01, g01)[0, 1])
                   if p01.std() > 1e-6 and g01.std() > 1e-6 else 0.0)
        mse.append(float(np.mean((p01 - g01) ** 2)))
        rmse.append(float(np.sqrt(np.mean((p01 - g01) ** 2))))
        g_pk, p_pk = gt_peaks(gt, anc), r_peaks(pred)
        errs, n, missed = peak_error_and_mdr(g_pk, p_pk)
        peak_errs += errs
        n_gt += n
        n_missed += missed
        tp, fp, matched = match_beats(g_pk, p_pk)
        TP, FP, FN = TP + tp, FP + fp, FN + len(g_pk) - tp
        hg, hp = hr_bpm(g_pk), hr_bpm(p_pk)
        if hg is not None and hp is not None:
            hr_pairs.append((hg, hp))
        if len(matched) >= 2:
            m = np.asarray(matched, dtype=float)
            ibi_errs += (np.abs(np.diff(m[:, 1]) - np.diff(m[:, 0])) * MS_PER_SAMPLE).tolist()
        ibi_all += ibi_including_missed(g_pk, p_pk)[0]
    se = TP / (TP + FN) if TP + FN else float("nan")
    ppv = TP / (TP + FP) if TP + FP else float("nan")
    hr = np.asarray(hr_pairs, dtype=float)
    return {
        "PCC_pct": 100 * float(np.mean(pcc)),
        "MSE_x100": 100 * float(np.mean(mse)),
        "RMSE_x100": 100 * float(np.mean(rmse)),
        "Peak_ms": float(np.mean(peak_errs)) * MS_PER_SAMPLE if peak_errs else float("nan"),
        "MDR_pct": 100 * n_missed / max(1, n_gt),
        "Se_pct": 100 * se,
        "PPV_pct": 100 * ppv,
        "F1_pct": 100 * 2 * se * ppv / (se + ppv) if se + ppv > 0 else float("nan"),
        "FP_per_min": FP / (len(preds) * WINDOW_S / 60.0),
        "HR_MAE_bpm": float(np.mean(np.abs(hr[:, 1] - hr[:, 0]))) if len(hr) else float("nan"),
        "HR_r": float(np.corrcoef(hr[:, 0], hr[:, 1])[0, 1]) if len(hr) > 1 else float("nan"),
        "IBI_MAE_ms": float(np.mean(ibi_errs)) if ibi_errs else float("nan"),
        "IBI_incl_missed_MAE_ms": float(np.mean(ibi_all)) if ibi_all else float("nan"),
        "n_windows": len(preds),
    }


METRIC_KEYS = ["PCC_pct", "MSE_x100", "RMSE_x100", "Peak_ms", "MDR_pct", "Se_pct",
               "PPV_pct", "F1_pct", "FP_per_min", "HR_MAE_bpm", "HR_r", "IBI_MAE_ms",
               "IBI_incl_missed_MAE_ms"]


def mean_over(groups):
    """Key-wise NaN-aware mean of metric dicts."""
    return {k: float(np.nanmean([g[k] for g in groups])) for k in METRIC_KEYS}
