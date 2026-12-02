# Portions Copyright (c) 2025 Yuanyuan (Elon) Zhang -- MIT License
#   (file listing, Gaussian input noise; from the CFT-RFcardi repository,
#    https://github.com/ZYY0844/CFT-RFcardi, see LICENSES/MIT-RFcardi.txt)
# Other parts: SPDX-License-Identifier: AGPL-3.0-or-later
"""RFcardi benchmark windows: SST map (10, 71, 120), ECG (800), R-peak map (800).

Training-only augmentations (Sect. 4.2 of the paper):
  * time stretching of SST, ECG and R-peak map by a shared factor f ~ U(0.8, 2.0)
    with probability 0.5 (for f > 1 the next non-overlapping window is appended);
  * Gaussian noise on the SST at 15 dB SNR;
  * T-Mask: with probability 0.6, zero `n_time` time bands of width U[1, time_mask_w],
    `n_freq` frequency bands of width U[1, freq_mask_w], and `n_chan` whole channels.
"""
import os
import re

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

NEIGHBOR_OFF = 4  # windows have a 1-s stride, so +4 is the next non-overlapping 4-s window


# ---------------------------------------------------------------- file listing (RFcardi)
def list_window_files(directory):
    """[(sst, ecg, anchor, ppi), ...] for every window of one session directory."""
    out = []
    for root, _dirs, files in os.walk(directory):
        for i in range(len(files) // 5):          # 5 files per window
            paths = [os.path.join(root, f) for f in files if re.search(f"_{i + 1}_start_", f)]
            pick = lambda key: [p for p in paths if re.search(key, os.path.basename(p))][0]
            out.append((pick("sst"), pick("ecg"), pick("anchor"), pick("ppi")))
    return out


def session_dir(index, data_root):
    for root, dirs, _files in os.walk(data_root):
        for d in dirs:
            if re.search(f"_{index}_", d):
                return os.path.join(root, d)
    raise FileNotFoundError(f"session {index} not found under {data_root}")


def add_gaussian_sst(sst, snr_db):
    for i in range(sst.shape[0]):
        power = np.mean(sst[i] ** 2)
        noise_power = power / (10 ** (snr_db / 10))
        sst[i] = sst[i] + np.sqrt(noise_power) * np.random.randn(*sst[i].shape)
    return sst


# ---------------------------------------------------------------- T-Mask
def _band_masks(arr, axis, max_w, n, rng=None):
    out = np.array(arr, dtype=np.float32, copy=True)
    if max_w < 1 or n < 1:
        return out
    r = np.random if rng is None else rng
    length = out.shape[axis]
    w_cap = min(int(max_w), length)
    sl = [slice(None)] * out.ndim
    for _ in range(int(n)):
        w = int(r.randint(1, w_cap + 1))
        start = int(r.randint(0, length - w + 1))
        sl[axis] = slice(start, start + w)
        out[tuple(sl)] = 0.0
        sl[axis] = slice(None)
    return out


def t_mask(sst, time_mask_w=0, n_time=0, freq_mask_w=0, n_freq=0, n_chan=0, rng=None):
    """Zero time bands, then frequency bands, then whole channels of an SST (C, F, T)."""
    out = _band_masks(sst, -1, time_mask_w, n_time, rng)
    out = _band_masks(out, -2, freq_mask_w, n_freq, rng)
    if n_chan >= 1:
        r = np.random if rng is None else rng
        idx = r.choice(out.shape[0], size=min(int(n_chan), out.shape[0]), replace=False)
        out[idx] = 0.0
    return out


# ---------------------------------------------------------------- time stretching
def _resample_last(arr, take_len, out_len):
    src = arr[..., :take_len]
    n = src.shape[-1]
    if n == out_len:
        return np.asarray(src, dtype=np.float32)
    pos = np.linspace(0.0, n - 1, out_len)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo).astype(np.float32)
    return (src[..., lo] * (1.0 - w) + src[..., hi] * w).astype(np.float32)


class RFcardiWindows(Dataset):
    def __init__(self, session_root, aug_snr=100, hr_warp=None, hr_warp_p=0.5, t_mask_cfg=None):
        super().__init__()
        self.files = list_window_files(session_root)
        self.aug_snr = aug_snr                      # 100 = no noise
        self.hr_warp = tuple(hr_warp) if hr_warp else None
        self.hr_warp_p = hr_warp_p
        self.t_mask_cfg = dict(t_mask_cfg) if t_mask_cfg else None
        self.t_mask_p = float(self.t_mask_cfg.get("p", 1.0)) if self.t_mask_cfg else 0.0
        # The original loader drew this unused index once per session; kept so that a
        # seeded run consumes the NumPy random stream in the same order.
        np.random.choice(np.arange(len(self.files)), size=int(0.4 * len(self.files)), replace=False)

    def __len__(self):
        return len(self.files)

    def _load(self, index):
        p = self.files[index]
        return np.load(p[0]), np.load(p[1]), np.load(p[2])

    def _stretch(self, index, sst, ecg, anc):
        f = float(np.random.uniform(*self.hr_warp))
        L_ecg, L_sst = ecg.shape[-1], sst.shape[-1]
        sst = np.asarray(sst, dtype=np.float32, copy=True)
        ecg = np.asarray(ecg, dtype=np.float32, copy=True)
        anc = np.asarray(anc, dtype=np.float32, copy=True)
        want = int(round(f * L_ecg))
        nb = index + NEIGHBOR_OFF
        if want > L_ecg and nb < len(self.files):
            s2, e2, a2 = self._load(nb)
            sst = np.concatenate([sst, np.asarray(s2, np.float32)], axis=-1)
            ecg = np.concatenate([ecg, np.asarray(e2, np.float32)], axis=-1)
            anc = np.concatenate([anc, np.asarray(a2, np.float32)], axis=-1)
        take_ecg = min(want, ecg.shape[-1])
        take_sst = min(max(1, int(round(take_ecg / L_ecg * L_sst))), sst.shape[-1])
        return (_resample_last(sst, take_sst, L_sst), _resample_last(ecg, take_ecg, L_ecg),
                _resample_last(anc, take_ecg, L_ecg))

    def __getitem__(self, index):
        index = index % len(self.files)
        sst, ecg, anc = self._load(index)
        if self.hr_warp is not None and np.random.rand() < self.hr_warp_p:
            sst, ecg, anc = self._stretch(index, sst, ecg, anc)
        if self.aug_snr != 100:
            sst = add_gaussian_sst(np.array(sst, dtype=np.float32, copy=True), self.aug_snr)
        if self.t_mask_cfg is not None and np.random.rand() < self.t_mask_p:
            c = self.t_mask_cfg
            sst = t_mask(sst, int(c.get("time_mask_w", 0)), int(c.get("n_time", 0)),
                         int(c.get("freq_mask_w", 0)), int(c.get("n_freq", 0)),
                         int(c.get("n_chan", 0)))
        sst = torch.from_numpy(np.array(sst)).float()
        ecg = torch.from_numpy(np.array(ecg)).float().unsqueeze(0)
        anc = torch.from_numpy(np.array(anc)).float().unsqueeze(0)
        return sst, {"ecg": ecg, "anchor": anc}


def load_sessions(session_ids, data_root, **kw):
    """ConcatDataset over sessions, in the given order."""
    parts = [RFcardiWindows(session_dir(i, data_root), **kw) for i in session_ids]
    return ConcatDataset(parts)
