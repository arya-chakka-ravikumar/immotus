# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Layer 1 (baseline decoding): how well can population activity in each brain region decode pupil
(arousal), before anything is done about movement?

For one session and one set of analysis choices (`L1Config`) this returns one
row per neuron group:
  ALL            every good unit in the session
  beryl:<region> units in one Beryl region (if >= min_units of them)
  cosmos:<area>  units in one coarse Cosmos area (if >= min_units)
with
  r2, r              held-out decoding score (time-block CV)
  null_mean/sd/p95   the same score for n_shifts time-shifted pupil traces
  p                  fraction of shifted traces scoring >= the real one
  excess_r2          r2 - null_mean (what the mouse-level statistics use)
  r2_matched...      the same, from random subsets of exactly n_match units,
                     so regions with many and few neurons are comparable

Every number in L1Config is an analysis choice the user must justify. The
defaults are the Awake but Still pilot's settings (0.2 s bins, 120 s drift
filter, task epoch); the project's locked settings differ (see
LOCKED_CONFIG.json in the research repository).

Moved from awake/layer1.py; code unchanged except that rebin, epoch_mask and
still_mask now live in session.py. `BaselineConfig` is an alias of L1Config.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .ridge import decode_block_cv, shift_matrix
from .session import epoch_mask, rebin, still_mask  # noqa: F401  (moved there, unchanged)

EXCLUDE = {"root", "void", "nan", ""}


@dataclass(frozen=True)
class L1Config:
    bin_s: float = 0.2          # must be a multiple of the 0.2 s base bin
    highpass_s: float = 120.0   # running-mean drift filter on pupil and neurons; 0 = off
    smooth_bins: float = 1.0    # Gaussian smoothing of spike counts (sigma, in bins)
    epoch: str = "task"         # task | all | spontaneous
    target: str = "pupil"       # pupil (DLC smoothed) | pupil_raw
    pupil_lag_s: float = 0.0    # decode pupil at t + lag from neurons at t
    n_folds: int = 5
    gap_s: float = 10.0         # buffer removed either side of each test block
    n_shifts: int = 200         # time-shift null traces
    min_units: int = 10         # units a region needs in a session to be decoded
    n_match: int = 10           # unit-matched subsample size (0 = skip)
    n_draws: int = 20           # random subsets per region for the matched score
    match_shifts: int = 20      # null traces per subset
    do_regions: bool = True
    seed: int = 0
    still_only: bool = False    # train and test only on bins where the mouse is still (see still_mask)
    still_window_s: float = 1.0 # stillness must hold for this long around the bin (centred)
    still_me_pct: float = 75.0  # motion energy must stay below this session percentile
    min_valid_min: float = 3.0  # skip a session with less usable time than this (minutes)

    def tag(self) -> str:
        t = (f"bin{self.bin_s:g}_hp{self.highpass_s:g}_{self.epoch}_{self.target}"
             f"_lag{self.pupil_lag_s:g}")
        return t + (f"_still{self.still_window_s:g}s{self.still_me_pct:g}" if self.still_only else "")





def _hp(x, window_bins):
    if window_bins <= 1:
        return x
    return x - uniform_filter1d(x, int(window_bins), axis=0, mode="nearest")


def prepare(S: dict, cfg: L1Config):
    """Return X (T,N), y (T,), valid (T,), units DataFrame for the chosen epoch."""
    t, C, beh = rebin(S, cfg.bin_s)
    m = epoch_mask(S, t, cfg.epoch)
    t, C, beh = t[m], C[m], beh[m].reset_index(drop=True)
    y = beh[cfg.target].to_numpy(float)
    valid = np.isfinite(y) & ~beh["pupil_missing"].to_numpy(bool)
    if cfg.still_only:
        valid &= still_mask(beh, cfg.bin_s, cfg.still_window_s, cfg.still_me_pct)
    if valid.sum() * cfg.bin_s < cfg.min_valid_min * 60:
        return None
    y = np.interp(np.arange(len(y)), np.flatnonzero(valid), y[valid])
    X = np.sqrt(C)                                         # variance-stabilise counts
    if cfg.smooth_bins > 0:
        X = gaussian_filter1d(X, cfg.smooth_bins, axis=0)
    w = cfg.highpass_s / cfg.bin_s
    X, y = _hp(X, w), _hp(y, w)
    L = int(round(cfg.pupil_lag_s / cfg.bin_s))
    if L > 0:
        X, y, valid = X[:-L], y[L:], valid[L:]
    elif L < 0:
        X, y, valid = X[-L:], y[:L], valid[:L]
    return X, y, valid, S["units"]


def _score(X, y, valid, cfg, n_shifts, seed):
    Y, _ = shift_matrix(y, n_shifts, seed=seed)
    gap = int(round(cfg.gap_s / cfg.bin_s))
    o = decode_block_cv(X, Y, valid, n_folds=cfg.n_folds, gap=gap)
    return o["r2"][0], o["r"][0], o["r2"][1:]


def groups(units: pd.DataFrame, min_units: int, do_regions=True):
    g = {"ALL": np.ones(len(units), bool)}
    if not do_regions:
        return g
    for level in ("cosmos", "beryl"):
        for reg, n in units[level].value_counts().items():
            if str(reg) not in EXCLUDE and n >= min_units:
                g[f"{level}:{reg}"] = (units[level] == reg).to_numpy()
    return g


def run_session(S: dict, cfg: L1Config) -> pd.DataFrame:
    P = prepare(S, cfg)
    if P is None:
        return pd.DataFrame()
    X, y, valid, units = P
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for name, g in groups(units, cfg.min_units, cfg.do_regions).items():
        r2, r, null = _score(X[:, g], y, valid, cfg, cfg.n_shifts, cfg.seed)
        row = {"eid": S["eid"], "group": name, "level": name.split(":")[0] if ":" in name else "all",
               "n_units": int(g.sum()), "n_bins": int(valid.sum()), "minutes": valid.sum() * cfg.bin_s / 60,
               "r2": r2, "r": r, "null_mean": null.mean(), "null_sd": null.std(),
               "null_p95": np.percentile(null, 95), "null_median": np.median(null), "p": (1 + (null >= r2).sum()) / (1 + len(null)),
               "excess_r2": r2 - null.mean()}
        if cfg.n_match and g.sum() >= cfg.n_match:
            idx = np.flatnonzero(g); r2s, nulls = [], []
            for d in range(cfg.n_draws):
                sub = rng.choice(idx, cfg.n_match, replace=False)
                a, _, nl = _score(X[:, sub], y, valid, cfg, cfg.match_shifts, cfg.seed + 1 + d)
                r2s.append(a); nulls.append(nl)
            nulls = np.concatenate(nulls)
            row.update(r2_matched=float(np.mean(r2s)), r2_matched_null=float(nulls.mean()),
                       excess_r2_matched=float(np.mean(r2s) - nulls.mean()))
        rows.append(row)
    df = pd.DataFrame(rows)
    for k, v in asdict(cfg).items():
        df[f"cfg_{k}"] = v
    return df


def lag_scan(S: dict, cfg: L1Config, lags_s=np.arange(-4, 6.01, 0.4)) -> pd.DataFrame:
    """Decoding score of the ALL group as a function of pupil lag (no null).
    A peak at a positive lag means neural activity leads pupil."""
    rows = []
    for L in lags_s:
        c = L1Config(**{**asdict(cfg), "pupil_lag_s": float(L)})
        P = prepare(S, c)
        if P is None:
            continue
        X, y, valid, _ = P
        gap = int(round(c.gap_s / c.bin_s))
        o = decode_block_cv(X, y, valid, n_folds=c.n_folds, gap=gap)
        rows.append({"eid": S["eid"], "lag_s": float(L), "r2": o["r2"][0], "r": o["r"][0]})
    return pd.DataFrame(rows)


BaselineConfig = L1Config
