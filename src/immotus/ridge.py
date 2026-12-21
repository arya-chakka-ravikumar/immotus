# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
# Moved from awake/ridge.py; code unchanged.
"""Ridge decoding with time-block cross-validation, written for speed.

Same idea as decode.py (which stays as the readable reference version), with
two changes that matter for a brain-wide run:

1. Ridge strength (alpha) is chosen INSIDE each training set by a second,
   inner block cross-validation. sklearn's RidgeCV picks alpha by
   leave-one-out, which on autocorrelated time series favours too-weak
   regularisation; inner blocks avoid that.
2. The expensive part (an SVD of each training set) does not depend on the
   target. So the real pupil trace and hundreds of time-shifted null traces
   are decoded together, as columns of one matrix, from the same SVDs. A
   200-shift null costs about as much as 3-4 ordinary fits.

Notation: X is (T, N) neural features, Y is (T, K) targets (column 0 = real
pupil, other columns = shifted copies). `valid` marks bins with good pupil.
"""
from __future__ import annotations

import numpy as np

# Smallest alpha 1: with thousands of rows and standardised columns this is
# essentially unregularised, and it stops near-zero singular directions from
# being inverted (alpha 0.01 was picked in the Layer 2 failure case).
ALPHAS = np.logspace(0, 6, 13)
Z_CLIP = 10.0


def _zte(X, mu, sd):
    """Standardise held-out rows with training mean/SD, clipped to +/- Z_CLIP."""
    return np.clip((X - mu) / sd, -Z_CLIP, Z_CLIP)


def block_folds(T: int, n_folds: int = 5, gap: int = 50):
    """(train_idx, test_idx) for contiguous test blocks with `gap` bins dropped each side."""
    bounds = np.linspace(0, T, n_folds + 1).astype(int)
    out = []
    for k in range(n_folds):
        a, b = bounds[k], bounds[k + 1]
        test = np.arange(a, b)
        train = np.r_[np.arange(0, max(0, a - gap)), np.arange(min(T, b + gap), T)]
        out.append((train, test))
    return out


def _svd_fit(Xtr):
    """Standardise Xtr and get its singular values / right vectors.

    Uses the eigen-decomposition of Z'Z (N x N), which gives the same s and V
    as an SVD of Z but is much faster when T >> N.
    """
    mu = Xtr.mean(0); sd = Xtr.std(0)
    # Guard against non-stationary units. A neuron that is (nearly) silent in
    # the training rows cannot have learned a weight, but standardising it
    # would turn any activity in the test rows into a huge z-score, and with
    # weak ridge the prediction explodes (seen twice on the exploration set:
    # R^2 down to -165 in Layer 1, null R^2 down to -1700 in Layer 2).
    # Columns with training SD below 5% of the median SD are dropped for this
    # fit (their z-score is 0 in train and test). Held-out z-scores are also
    # clipped to +/- Z_CLIP in _zte().
    pos = sd[sd > 0]
    floor = 0.05 * np.median(pos) if len(pos) else np.inf
    sd = np.where(sd >= floor, sd, np.inf)
    Z = (Xtr - mu) / sd
    ev, V = np.linalg.eigh(Z.T @ Z)
    keep = ev > max(ev.max(), 1e-12) * 1e-10
    s = np.sqrt(ev[keep]); V = V[:, keep]
    return mu, sd, Z, s, V


def _coefs(fit, Ytr):
    """A = U'(Y - mean) in the reduced space, plus the target mean."""
    mu, sd, Z, s, V = fit
    ym = Ytr.mean(0)
    A = (V.T @ (Z.T @ (Ytr - ym))) / s[:, None]       # (r, K)
    return A, ym


def _inner_sse(fit, Ytr, Xte, Yte, alphas):
    """Held-out sum of squared errors for every alpha and target column,
    computed in the reduced space without forming the predictions."""
    mu, sd, Z, s, V = fit
    A, ym = _coefs(fit, Ytr)
    XV = _zte(Xte, mu, sd) @ V                        # (n_te, r)
    G = XV.T @ XV                                     # (r, r)
    R = Yte - ym
    B = XV.T @ R                                      # (r, K)
    base = (R ** 2).sum(0)
    out = np.empty((len(alphas), Ytr.shape[1]))
    for i, a in enumerate(alphas):
        C = (s / (s ** 2 + a))[:, None] * A
        out[i] = base - 2 * (B * C).sum(0) + (C * (G @ C)).sum(0)
    return out


def _predict(fit, Ytr, Xte, alpha_per_col):
    mu, sd, Z, s, V = fit
    A, ym = _coefs(fit, Ytr)
    XV = _zte(Xte, mu, sd) @ V
    C = (s[:, None] / (s[:, None] ** 2 + alpha_per_col[None, :])) * A
    return XV @ C + ym


def _predict_all_alphas(fit, Ytr, Xte, alphas):
    """Predictions for every alpha (n_alpha, n_test, K); used in tests."""
    return np.stack([_predict(fit, Ytr, Xte, np.full(Ytr.shape[1], a)) for a in alphas])


def decode_block_cv(X, Y, valid=None, n_folds=5, gap=50, inner_folds=3, alphas=ALPHAS,
                    return_pred=False, fold_data=None):
    """Cross-validated decoding of every column of Y from X.

    Returns dict with
      r2      (K,) R^2 of concatenated held-out predictions
      r       (K,) Pearson r of the same
      r2_fold (n_folds, K)
      alpha   (n_folds, K) chosen ridge strength
      pred    (T, K) held-out predictions (NaN where invalid), if return_pred
      truth   (T, K) the held-out targets they are scored against, if return_pred

    fold_data: optional callable (k, train_idx, test_idx) -> (X_k, Y_k) giving
    fold-specific full-length arrays (Layer 2 uses it to remove movement with a
    fit made on that fold's training rows only).
    """
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T, K = Y.shape
    valid = np.ones(T, bool) if valid is None else np.asarray(valid, bool)
    pred = np.full((T, K), np.nan); truth = np.full((T, K), np.nan)
    r2_fold = np.full((n_folds, K), np.nan); alpha_fold = np.full((n_folds, K), np.nan)
    for k, (tr, te) in enumerate(block_folds(T, n_folds, gap)):
        tr = tr[valid[tr]]; te = te[valid[te]]
        if len(te) < 10 or len(tr) < 50:
            continue
        Xk, Yk = (X, Y) if fold_data is None else fold_data(k, tr, te)
        Xtr, Ytr = Xk[tr], Yk[tr]
        # inner block CV on the training rows to choose alpha (per target column)
        sse = np.zeros((len(alphas), K))
        for itr, ite in block_folds(len(tr), inner_folds, gap):
            sse += _inner_sse(_svd_fit(Xtr[itr]), Ytr[itr], Xtr[ite], Ytr[ite], alphas)
        best = sse.argmin(0)                    # (K,)
        Pk = _predict(_svd_fit(Xtr), Ytr, Xk[te], alphas[best])   # (n_te, K)
        pred[te] = Pk
        alpha_fold[k] = alphas[best]
        Yte = Yk[te]; truth[te] = Yte
        r2_fold[k] = 1 - ((Yte - Pk) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    m = np.isfinite(pred[:, 0])
    Yt, Pt = truth[m], pred[m]
    r2 = 1 - ((Yt - Pt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
    Yc, Pc = Yt - Yt.mean(0), Pt - Pt.mean(0)
    r = (Yc * Pc).sum(0) / np.sqrt((Yc ** 2).sum(0) * (Pc ** 2).sum(0) + 1e-300)
    out = {"r2": r2, "r": r, "r2_fold": r2_fold, "alpha": alpha_fold}
    if return_pred:
        out["pred"] = pred; out["truth"] = truth
    return out


def shift_matrix(y, n_shifts=200, min_frac=0.1, seed=0):
    """Column 0 = y; columns 1.. = y circularly shifted by random amounts.

    Shifting keeps the pupil trace's own slow structure (autocorrelation) but
    breaks its alignment with the neurons, so it is the right null for
    "could this R^2 arise from two unrelated autocorrelated signals?".
    Returns (Y, shifts).
    """
    T = len(y); rng = np.random.default_rng(seed)
    lo = int(min_frac * T)
    shifts = rng.integers(lo, T - lo, n_shifts)
    Y = np.empty((T, n_shifts + 1)); Y[:, 0] = y
    for i, s in enumerate(shifts, 1):
        Y[:, i] = np.roll(y, s)
    return Y, shifts
