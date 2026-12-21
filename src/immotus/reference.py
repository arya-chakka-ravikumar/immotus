# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Reference (pilot) implementation, kept so the pilot result can be reproduced.

This is the first, readable version of the method that produced the
Awake but Still pilot numbers (results/pilot/pilot_summary.json). The main
modules (ridge, baseline, movement) replaced it with a faster decoder that
chooses ridge strength by inner time-block CV; see the research change log.

Moved from awake/decode.py and awake/session.py; code unchanged except that
the two files are joined and session.py's index import points at io.ibl.
"""

# ---- from awake/decode.py ----
# Decoding with time-block cross-validation (Layers 1 and 2).
# 
# Why time blocks: neighbouring time bins are strongly correlated. Random
# train/test splits would leak information and inflate accuracy, so each test
# fold is one contiguous block of the session, with a buffer gap removed on
# either side of it.
# 
# Layer 1 (baseline): ridge regression from population activity -> pupil.
# Layer 2 (movement removed):
#   1. On the training blocks only, fit movement -> each neuron's activity and
#      movement -> pupil (ridge, with time lags of the movement signals).
#   2. Subtract both predictions, on train and test blocks, using the
#      training-fold fit. This leaves the part of each signal that movement
#      cannot explain (the "residual").
#   3. Decode residual pupil from residual neural activity.
#   The score for step 3 is the movement-independent arousal score.
# Null: circularly shift the target in time (keeps its autocorrelation, breaks
# its alignment with the neurons) and re-run, many times.

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

ALPHAS = np.logspace(-1, 5, 13)


def block_folds(T: int, n_folds: int = 5, gap: int = 25):
    """Yield (train_idx, test_idx) for contiguous blocks with a buffer gap."""
    bounds = np.linspace(0, T, n_folds + 1).astype(int)
    for k in range(n_folds):
        a, b = bounds[k], bounds[k + 1]
        test = np.arange(a, b)
        train = np.r_[np.arange(0, max(0, a - gap)), np.arange(min(T, b + gap), T)]
        yield train, test


def lagged(M: np.ndarray, lags=(-5, -2, 0, 2, 5)) -> np.ndarray:
    """Stack time-shifted copies of the columns of M (edges padded)."""
    out = []
    for L in lags:
        S = np.roll(M, L, axis=0)
        if L > 0:
            S[:L] = M[0]
        elif L < 0:
            S[L:] = M[-1]
        out.append(S)
    return np.concatenate(out, axis=1)


def _z(train, *others):
    mu, sd = train.mean(0), train.std(0) + 1e-8
    return [(a - mu) / sd for a in (train, *others)]


def decode_cv(X, y, M=None, n_folds=5, gap=25):
    """Cross-validated R^2 of decoding y from X.

    If M (movement regressors) is given, X and y are first residualised
    against M within each fold (fit on train only) -> Layer 2.
    Returns (r2_overall, y_true_concat, y_pred_concat).
    """
    yt_all, yp_all = [], []
    for tr, te in block_folds(len(y), n_folds, gap):
        Xtr, Xte = _z(X[tr], X[te])
        ytr, yte = y[tr], y[te]
        if M is not None:
            Mtr, Mte = _z(M[tr], M[te])
            enc = RidgeCV(alphas=ALPHAS).fit(Mtr, Xtr)
            Xtr, Xte = Xtr - enc.predict(Mtr), Xte - enc.predict(Mte)
            py = RidgeCV(alphas=ALPHAS).fit(Mtr, ytr)
            ytr, yte = ytr - py.predict(Mtr), yte - py.predict(Mte)
        dec = RidgeCV(alphas=ALPHAS).fit(Xtr, ytr)
        yt_all.append(yte); yp_all.append(dec.predict(Xte))
    yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
    return r2_score(yt, yp), yt, yp


def shift_null(X, y, M=None, n_shuffles=100, min_shift_frac=0.1, seed=0, **kw):
    """R^2 distribution under circular time shifts of y (and M with it)."""
    rng = np.random.default_rng(seed)
    T = len(y); lo = int(min_shift_frac * T)
    out = []
    for _ in range(n_shuffles):
        s = rng.integers(lo, T - lo)
        out.append(decode_cv(X, np.roll(y, s), None if M is None else np.roll(M, s, axis=0), **kw)[0])
    return np.array(out)


# ---- from awake/session.py ----
# Turn one session's raw files into aligned, binned arrays.
# 
# Output of `load_session`: a dict with
#   t        bin centres (s), shape (T,)
#   X        spike counts, shape (T, N) for good units only
#   regions  Beryl region acronym for each unit, shape (N,)
#   beh      DataFrame (T rows): pupil, wheel_speed, motion_energy, lick_rate

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .io.ibl import BWMIndex

PROBE_FILES = ["spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.pqt",
               "clusters.channels.npy", "channels.brainLocationIds_ccf_2017.npy"]
SESSION_FILES = ["_ibl_leftCamera.features.pqt", "_ibl_leftCamera.times.npy",
                 "leftCamera.ROIMotionEnergy.npy", "_ibl_wheel.position.npy",
                 "_ibl_wheel.timestamps.npy", "licks.times.npy"]


def probes(idx: BWMIndex, eid: str) -> list[str]:
    d = idx.datasets[(idx.datasets.eid == eid) & idx.datasets.rel_path.str.endswith("spikes.times.npy")]
    return sorted({p.split("/")[1] for p in d.rel_path})


def _interp(t_src, y, t_bins):
    good = np.isfinite(y)
    return np.interp(t_bins, t_src[good], y[good])


def load_session(idx: BWMIndex, eid: str, data_dir: str | Path, bin_s: float = 0.2,
                 min_units_region: int = 1) -> dict:
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    f = {n: idx.fetch(eid, n, data_dir) for n in SESSION_FILES}

    # behaviour
    cam_t = np.load(f["_ibl_leftCamera.times.npy"])
    feats = pd.read_parquet(f["_ibl_leftCamera.features.pqt"])
    pupil = feats["pupilDiameter_smooth"].to_numpy(float)
    me = np.load(f["leftCamera.ROIMotionEnergy.npy"]).astype(float)
    n = min(len(cam_t), len(pupil), len(me))
    cam_t, pupil, me = cam_t[:n], pupil[:n], me[:n]
    wt = np.load(f["_ibl_wheel.timestamps.npy"]); wp = np.load(f["_ibl_wheel.position.npy"])
    licks = np.load(f["licks.times.npy"])

    t0 = max(cam_t[np.isfinite(pupil)][0], wt[0]) + 1
    t1 = min(cam_t[np.isfinite(pupil)][-1], wt[-1]) - 1
    edges = np.arange(t0, t1, bin_s)
    t = edges[:-1] + bin_s / 2

    # wheel: resample position at 1 kHz-ish then differentiate -> speed per bin
    pos = np.interp(edges, wt, wp)
    wheel_speed = np.abs(np.diff(pos)) / bin_s
    lick_rate = np.histogram(licks, edges)[0] / bin_s
    beh = pd.DataFrame({
        "pupil": _interp(cam_t, pupil, t),
        "pupil_missing": np.interp(t, cam_t, (~np.isfinite(pupil)).astype(float)) > 0.5,
        "wheel_speed": wheel_speed,
        "motion_energy": _interp(cam_t, me, t),
        "lick_rate": lick_rate,
    })

    # neurons
    Xs, regs = [], []
    for pr in probes(idx, eid):
        pf = {n: idx.fetch(eid, n, data_dir, probe=pr) for n in PROBE_FILES}
        st = np.load(pf["spikes.times.npy"]); sc = np.load(pf["spikes.clusters.npy"])
        m = pd.read_parquet(pf["clusters.metrics.pqt"])
        ch = np.load(pf["clusters.channels.npy"])
        loc = np.load(pf["channels.brainLocationIds_ccf_2017.npy"])
        good = m.index[m.label == 1].to_numpy() if "cluster_id" not in m else m.cluster_id[m.label == 1].to_numpy()
        beryl = br.id2acronym(br.remap(loc[ch[good]], source_map="Allen", target_map="Beryl"))
        keep = np.isin(sc, good) & (st >= edges[0]) & (st < edges[-1])
        # 2-D histogram: time bin x unit
        col = np.searchsorted(good, sc[keep])
        X = np.zeros((len(t), len(good)), np.float32)
        np.add.at(X, (np.searchsorted(edges, st[keep], side="right") - 1, col), 1)
        Xs.append(X); regs.append(beryl)
    X = np.concatenate(Xs, axis=1); regions = np.concatenate(regs)
    return {"eid": eid, "t": t, "X": X, "regions": regions, "beh": beh, "bin_s": bin_s}


def smooth(x: np.ndarray, sigma_bins: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma_bins, axis=0) if sigma_bins > 0 else x


def highpass(x: np.ndarray, window_s: float, bin_s: float) -> np.ndarray:
    """Remove slow drift: subtract a running mean of `window_s` seconds.

    Pilot finding: without this, most of the decodable pupil signal was a
    slow trend across the hour-long session, which neurons can share for
    reasons unrelated to arousal (electrode drift, time on task, satiety).
    """
    from scipy.ndimage import uniform_filter1d
    return x - uniform_filter1d(x, max(1, int(window_s / bin_s)), axis=0, mode="nearest")
