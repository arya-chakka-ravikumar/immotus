# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""The binned-session format every loader produces and every analysis reads.

A session is a plain dict:
  eid      session id (str)
  t        (T,)   bin centres in seconds
  counts   (T, N) spike counts per bin (uint8, clipped at 255)
  bin_s    base bin width in seconds
  units    DataFrame, one row per unit. Needs `beryl` and `cosmos` region
           columns for per-region analyses (any labels work; see from_arrays).
  beh      DataFrame, T rows. Needs `pupil`, `pupil_missing`; movement columns
           are any of movement.MOVEMENT (wheel_vel, motion_energy, lick_rate, ...)
  trials   DataFrame with `intervals_0`, `intervals_1` (only for epoch="task")
  passive  dict (only for epoch="spontaneous")

On disk it is one compressed .npz (save_binned / load_binned), so any later
analysis (any bin size >= the base bin, any drift filter, any region set) can be
computed without re-reading the raw data.

Moved here from awake/preprocess.py (load_binned, _bin_mean, _fill, the saving
block) and awake/layer1.py (rebin, epoch_mask, still_mask), code unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _bin_mean(t_src, y, edges):
    """Mean of y within each bin (NaN where a bin has no finite sample)."""
    y = np.asarray(y, float)
    good = np.isfinite(y) & np.isfinite(t_src)
    i = np.searchsorted(edges, t_src[good], side="right") - 1
    ok = (i >= 0) & (i < len(edges) - 1)
    s = np.bincount(i[ok], y[good][ok], minlength=len(edges) - 1)
    n = np.bincount(i[ok], minlength=len(edges) - 1)
    out = np.full(len(edges) - 1, np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


def _fill(y):
    """Linear interpolation across NaN gaps (edges held)."""
    y = y.copy(); bad = ~np.isfinite(y)
    if bad.all():
        return y
    y[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), y[~bad])
    return y


def save_binned(out: str | Path, eid: str, t, counts, bin_s: float, units: pd.DataFrame,
                beh: dict, trials: pd.DataFrame | None = None, passive: pd.DataFrame | None = None) -> Path:
    """Write one session in the compact .npz format (the saving block of the
    original IBL preprocess(), unchanged)."""
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    save = {"t": np.asarray(t), "counts": np.asarray(counts), "bin_s": np.array(bin_s), "eid": np.array(eid)}
    for c in units.columns:
        col = units[c]
        save[f"unit_{c}"] = (col.to_numpy(dtype=float) if pd.api.types.is_numeric_dtype(col)
                             else np.array(col.astype(str).tolist(), dtype=str))
    for k, v in beh.items():
        save[f"beh_{k}"] = np.asarray(v)
    if trials is not None:
        for c in trials.columns:
            save[f"trials_{c}"] = trials[c].to_numpy(float)
    if passive is not None:
        for c in passive.columns:
            save[f"passive_{c}"] = passive[c].to_numpy(float)
    np.savez_compressed(out, **save)
    return out


def load_binned(path: str | Path) -> dict:
    """Load a preprocessed session into a dict with a units DataFrame and beh DataFrame."""
    z = np.load(path, allow_pickle=False)
    units = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("unit_")})
    beh = pd.DataFrame({k[4:]: z[k] for k in z.files if k.startswith("beh_")})
    trials = pd.DataFrame({k[7:]: z[k] for k in z.files if k.startswith("trials_")})
    passive = {k[8:]: z[k] for k in z.files if k.startswith("passive_")}
    return {"eid": str(z["eid"]), "t": z["t"], "counts": z["counts"], "bin_s": float(z["bin_s"]),
            "units": units, "beh": beh, "trials": trials, "passive": passive}


def from_arrays(counts, pupil, bin_s: float, regions=None, movement: dict | None = None,
                t=None, eid: str = "session", coarse_regions=None, trials=None) -> dict:
    """Build a session dict from arrays already binned on a common time base.

    counts   (T, N) spike counts
    pupil    (T,)   pupil size; NaN where tracking failed
    regions  (N,)   region label per unit (stored as `beryl`); default "unknown"
    coarse_regions (N,) optional coarser label (stored as `cosmos`); default = regions
    movement dict name -> (T,) array. Use the names in movement.MOVEMENT
             (e.g. wheel_vel, motion_energy, lick_rate) so Layer 2 picks them up.
    trials   optional DataFrame with intervals_0 / intervals_1 (start/end, s)
    """
    counts = np.asarray(counts)
    T, N = counts.shape
    pupil = np.asarray(pupil, float)
    if len(pupil) != T:
        raise ValueError(f"pupil has {len(pupil)} bins, counts has {T}")
    regions = np.asarray(["unknown"] * N if regions is None else regions).astype(str)
    coarse = regions if coarse_regions is None else np.asarray(coarse_regions).astype(str)
    beh = {"pupil": pupil, "pupil_raw": pupil.copy(), "pupil_missing": ~np.isfinite(pupil)}
    for k, v in (movement or {}).items():
        v = np.asarray(v, float)
        if len(v) != T:
            raise ValueError(f"movement '{k}' has {len(v)} bins, counts has {T}")
        beh[k] = _fill(v)
    t = np.arange(T) * bin_s + bin_s / 2 if t is None else np.asarray(t, float)
    units = pd.DataFrame({"beryl": regions, "cosmos": coarse})
    return {"eid": eid, "t": t, "counts": np.minimum(counts, 255).astype(np.uint8), "bin_s": float(bin_s),
            "units": units, "beh": pd.DataFrame(beh),
            "trials": pd.DataFrame(trials) if trials is not None else pd.DataFrame(),
            "passive": {}}


# --------------------------------------------------------------------------
# Time handling shared by the analyses (moved from awake/layer1.py, unchanged)


def rebin(S: dict, bin_s: float):
    """Sum counts / average behaviour over k base bins."""
    k = int(round(bin_s / S["bin_s"]))
    if k <= 1:
        return S["t"], S["counts"].astype(np.float32), S["beh"]
    T = (len(S["t"]) // k) * k
    C = S["counts"][:T].reshape(T // k, k, -1).sum(1, dtype=np.float32)
    t = S["t"][:T].reshape(T // k, k).mean(1)
    beh = pd.DataFrame({c: (S["beh"][c].to_numpy()[:T].reshape(T // k, k).mean(1)
                            if c != "pupil_missing" else
                            S["beh"][c].to_numpy()[:T].reshape(T // k, k).mean(1) > 0.5)
                        for c in S["beh"].columns})
    return t, C, beh


def epoch_mask(S: dict, t: np.ndarray, epoch: str) -> np.ndarray:
    if epoch == "all":
        return np.ones(len(t), bool)
    if epoch == "task":
        tr = S["trials"]
        return (t >= np.nanmin(tr["intervals_0"])) & (t <= np.nanmax(tr["intervals_1"]))
    if epoch == "spontaneous":
        sp = S["passive"].get("spontaneousActivity")
        if sp is None or not np.all(np.isfinite(sp)):
            return np.zeros(len(t), bool)
        return (t >= sp[0]) & (t <= sp[1])
    raise ValueError(epoch)


def still_mask(beh: pd.DataFrame, bin_s: float, window_s: float = 1.0, me_pct: float = 75.0):
    """Bins where the mouse is still: wheel not turning, face/body motion energy
    below its session percentile `me_pct`, and no licks, for the whole window
    of `window_s` seconds centred on the bin. A model-free complement to the
    regression-based movement removal of Layer 2."""
    from scipy.ndimage import maximum_filter1d
    w = max(1, int(round(window_s / bin_s)))
    wheel = np.abs(beh["wheel_vel"].to_numpy(float)) > 0.05          # rad/s, ~encoder noise
    me_cols = [c for c in beh.columns if c.startswith("motion_energy")]
    me = np.zeros(len(beh), bool)
    for c in me_cols:
        v = beh[c].to_numpy(float)
        me |= v > np.nanpercentile(v, me_pct)
    lick = beh["lick_rate"].to_numpy(float) > 0
    moving = wheel | me | lick
    return ~maximum_filter1d(moving.astype(np.uint8), w, mode="nearest").astype(bool)
