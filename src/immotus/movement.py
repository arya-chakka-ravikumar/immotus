# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Layer 2 (movement removal): decode the part of pupil that movement cannot explain, from the
part of neural activity that movement cannot explain.

For each outer cross-validation fold k (same time blocks as Layer 1):
  1. On fold k's TRAINING rows only, fit ridge regressions
        movement (with time lags) -> each neuron
        movement (with time lags) -> pupil
     Ridge strength is picked per output by an inner block CV (training rows only).
  2. Subtract those predictions from the whole session ("residuals"). The test
     block never influences the fit.
  3. Decode residual pupil from residual neurons exactly as in Layer 1.
Null: the residual pupil trace is circularly shifted (200 times) and decoded
the same way, so the null keeps the residual's own autocorrelation.

Movement signals (all binned like the neurons, then drift-filtered and smoothed
the same way): wheel speed, left/right/body-camera motion energy, lick rate,
DLC speeds of both paws, nose tip and tongue. Each enters at several time lags
because pupil follows movement by ~1 s.

Moved from awake/layer2.py; code unchanged. `MovementConfig` is an alias of L2Config.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .baseline import L1Config, _hp, epoch_mask, groups, prepare, rebin
from .ridge import ALPHAS, _inner_sse, _predict, _svd_fit, block_folds, decode_block_cv, shift_matrix

MOVEMENT = ["wheel_speed", "motion_energy", "motion_energy_right", "motion_energy_body", "lick_rate",
            "speed_paw_l", "speed_paw_r", "speed_nose_tip", "speed_tongue_end_l", "speed_tongue_end_r"]


@dataclass(frozen=True)
class L2Config(L1Config):
    move_lags_s: tuple = (-1.0, -0.4, 0.0, 0.4, 1.0, 2.0, 3.0)  # + = movement leads
    move_set: str = "full"      # full | wheel_me (wheel + motion energy) | wheel_lick | none
    remove_from: str = "both"   # both | pupil | neurons  (where movement is removed)

    def tag(self) -> str:
        return super().tag() + f"_L2{self.move_set}_{self.remove_from}"


def movement_matrix(S: dict, cfg: L2Config):
    """Movement design matrix aligned with `prepare(S, cfg)` output (before lags trimmed)."""
    t, C, beh = rebin(S, cfg.bin_s)
    m = epoch_mask(S, t, cfg.epoch)
    beh = beh[m].reset_index(drop=True)
    beh["wheel_speed"] = np.abs(beh["wheel_vel"])
    names = [c for c in MOVEMENT if c in beh]
    if cfg.move_set == "wheel_me":
        names = [c for c in names if c.startswith(("wheel", "motion_energy"))]
    elif cfg.move_set == "wheel_lick":
        # the only movement signals the Allen Visual Behavior data carries; use it on the
        # IBL data too, so the Layer 5 replication is compared with a matched IBL number
        names = [c for c in names if c.startswith("wheel") or c == "lick_rate"]
    M = beh[names].to_numpy(float)
    if cfg.smooth_bins > 0:
        M = gaussian_filter1d(M, cfg.smooth_bins, axis=0)
    M = _hp(M, cfg.highpass_s / cfg.bin_s)
    cols, labels = [], []
    for L in cfg.move_lags_s:
        k = int(round(L / cfg.bin_s))
        Sft = np.roll(M, k, axis=0)
        if k > 0:
            Sft[:k] = M[0]
        elif k < 0:
            Sft[k:] = M[-1]
        cols.append(Sft); labels += [f"{n}@{L:g}s" for n in names]
    Mlag = np.concatenate(cols, axis=1)
    # apply the same pupil-lag trimming as prepare()
    Lp = int(round(cfg.pupil_lag_s / cfg.bin_s))
    if Lp > 0:
        Mlag = Mlag[:-Lp]
    elif Lp < 0:
        Mlag = Mlag[-Lp:]
    return Mlag, names, labels


def residualize(M, Z, tr, gap, alphas=ALPHAS, inner_folds=3):
    """Z minus its ridge prediction from M, fit on rows `tr` only (per-column alpha)."""
    Mtr, Ztr = M[tr], Z[tr]
    sse = np.zeros((len(alphas), Z.shape[1]))
    for itr, ite in block_folds(len(tr), inner_folds, gap):
        sse += _inner_sse(_svd_fit(Mtr[itr]), Ztr[itr], Mtr[ite], Ztr[ite], alphas)
    best = alphas[sse.argmin(0)]
    pred = _predict(_svd_fit(Mtr), Ztr, M, best)
    return Z - pred, pred


def run_session(S: dict, cfg: L2Config) -> pd.DataFrame:
    P = prepare(S, cfg)
    if P is None:
        return pd.DataFrame()
    X, y, valid, units = P
    M, names, _ = movement_matrix(S, cfg)
    assert len(M) == len(y), (len(M), len(y))
    gap = int(round(cfg.gap_s / cfg.bin_s))
    folds = block_folds(len(y), cfg.n_folds, gap)

    # movement -> pupil, held out (how much of pupil is movement?)
    mv = decode_block_cv(M, y, valid, n_folds=cfg.n_folds, gap=gap)
    # per-fold residuals of every neuron and of pupil
    Xr, yr, var_expl = [], [], []
    for k, (tr, te) in enumerate(folds):
        trv = tr[valid[tr]]
        if cfg.remove_from in ("both", "neurons"):
            xr, xp = residualize(M, X, trv, gap)
            tev = te[valid[te]]
            den = ((X[tev] - X[tev].mean(0)) ** 2).sum(0)
            v = np.where(den > 0, 1 - ((X[tev] - xp[tev]) ** 2).sum(0) / np.where(den > 0, den, 1), np.nan)
            var_expl.append(v)
        else:
            xr = X
        if cfg.remove_from in ("both", "pupil"):
            r, _ = residualize(M, y[:, None], trv, gap); r = r[:, 0]
        else:
            r = y
        Xr.append(xr.astype(np.float32)); yr.append(r)
    neuron_move_r2 = np.nanmean(np.vstack(var_expl), 0) if var_expl else np.full(X.shape[1], np.nan)
    Ys = [shift_matrix(r, cfg.n_shifts, seed=cfg.seed)[0] for r in yr]

    rng = np.random.default_rng(cfg.seed)
    rows = []
    for name, g in groups(units, cfg.min_units, cfg.do_regions).items():
        o = decode_block_cv(None, Ys[0], valid, n_folds=cfg.n_folds, gap=gap,
                            fold_data=lambda k, tr, te, g=g: (Xr[k][:, g], Ys[k]))
        r2, null = o["r2"][0], o["r2"][1:]
        l1 = decode_block_cv(X[:, g], y, valid, n_folds=cfg.n_folds, gap=gap)["r2"][0]
        row = {"eid": S["eid"], "group": name, "level": name.split(":")[0] if ":" in name else "all",
               "n_units": int(g.sum()), "n_bins": int(valid.sum()), "minutes": valid.sum() * cfg.bin_s / 60,
               "r2_L1": l1, "r2": r2, "r": o["r"][0], "null_mean": null.mean(), "null_sd": null.std(),
               "null_p95": np.percentile(null, 95), "null_median": np.median(null), "p": (1 + (null >= r2).sum()) / (1 + len(null)),
               "excess_r2": r2 - null.mean(), "retained_frac": r2 / l1 if l1 > 0 else np.nan,
               "move_to_pupil_r2": mv["r2"][0], "move_to_neurons_r2_mean": float(np.nanmedian(neuron_move_r2[g])),  # median: robust to near-silent units
               "n_move_signals": len(names)}
        if cfg.n_match and g.sum() >= cfg.n_match:
            idx = np.flatnonzero(g); r2s, nulls = [], []
            Ysm = [Yk[:, :cfg.match_shifts + 1] for Yk in Ys]
            for d in range(cfg.n_draws):
                sub = rng.choice(idx, cfg.n_match, replace=False)
                om = decode_block_cv(None, Ysm[0], valid, n_folds=cfg.n_folds, gap=gap,
                                     fold_data=lambda k, tr, te, sub=sub: (Xr[k][:, sub], Ysm[k]))
                r2s.append(om["r2"][0]); nulls.append(om["r2"][1:])
            nulls = np.concatenate(nulls)
            row.update(r2_matched=float(np.mean(r2s)), r2_matched_null=float(nulls.mean()),
                       excess_r2_matched=float(np.mean(r2s) - nulls.mean()))
        rows.append(row)
    df = pd.DataFrame(rows)
    for k, v in asdict(cfg).items():
        df[f"cfg_{k}"] = str(v) if isinstance(v, tuple) else v
    return df


MovementConfig = L2Config
