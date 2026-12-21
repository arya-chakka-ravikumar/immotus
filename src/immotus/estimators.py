# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""scikit-learn style wrappers around the same decoder, for array users.

New in the package. Nothing here is used by the session-level analyses
(baseline.run_session, movement.run_session); these classes reuse their
building blocks (ridge._svd_fit, _inner_sse, _predict) so a fit here is the
same model as one fold there. Tests check that.

    dec = BlockRidgeDecoder(gap=50).fit(X_train, y_train)
    dec.predict(X_test)

    mid = MovementIndependentDecoder(gap=50).fit(X_train, y_train, movement=M_train)
    mid.score(X_test, y_test, movement=M_test)     # R^2 on movement-removed pupil

    cross_validated_scores(X, y, movement=M)       # L1 / L2 scores with time-block CV + shift null

Note: like the research code, these do no smoothing, drift filtering or lag
expansion of the movement signals; prepare the arrays first (see
baseline.prepare and movement.movement_matrix for how the project does it).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .movement import residualize
from .ridge import ALPHAS, _inner_sse, _predict, _svd_fit, block_folds, decode_block_cv, shift_matrix


def _choose_alpha(X, Y, alphas, inner_folds, gap):
    sse = np.zeros((len(alphas), Y.shape[1]))
    for itr, ite in block_folds(len(X), inner_folds, gap):
        sse += _inner_sse(_svd_fit(X[itr]), Y[itr], X[ite], Y[ite], alphas)
    return np.asarray(alphas)[sse.argmin(0)]


class _RidgeMap:
    """Ridge from A to every column of B, alpha per column by inner block CV."""

    def __init__(self, A, B, alphas, inner_folds, gap):
        self.alpha_ = _choose_alpha(A, B, alphas, inner_folds, gap)
        self._fit, self._B = _svd_fit(A), B

    def predict(self, A):
        return _predict(self._fit, self._B, A, self.alpha_)


class BlockRidgeDecoder(BaseEstimator, RegressorMixin):
    """Ridge regression whose strength is chosen by inner time-block CV.

    Rows must be in time order: the inner folds are contiguous blocks with
    `gap` rows dropped either side, so neighbouring bins cannot leak.
    """

    def __init__(self, alphas=ALPHAS, inner_folds: int = 3, gap: int = 50):
        self.alphas = alphas
        self.inner_folds = inner_folds
        self.gap = gap

    def fit(self, X, y):
        X = np.asarray(X, float); Y = np.asarray(y, float)
        self._1d = Y.ndim == 1
        Y = Y[:, None] if self._1d else Y
        self.map_ = _RidgeMap(X, Y, np.asarray(self.alphas), self.inner_folds, self.gap)
        self.alpha_ = self.map_.alpha_
        return self

    def predict(self, X):
        P = self.map_.predict(np.asarray(X, float))
        return P[:, 0] if self._1d else P


class MovementIndependentDecoder(BaseEstimator, RegressorMixin):
    """Decode the part of y that movement cannot explain from the part of X
    that movement cannot explain (Layer 2 on arrays).

    fit: ridge movement -> each column of X and movement -> y on the training
    rows; subtract; fit BlockRidgeDecoder on the residuals.
    predict / score: residualise with the training-row fits, then decode.
    `remove_from`: both | pupil | neurons, as in movement.L2Config.
    """

    def __init__(self, alphas=ALPHAS, inner_folds: int = 3, gap: int = 50, remove_from: str = "both"):
        self.alphas = alphas
        self.inner_folds = inner_folds
        self.gap = gap
        self.remove_from = remove_from

    def _resid(self, X, y, M):
        X = np.asarray(X, float); M = np.asarray(M, float)
        if self.remove_from in ("both", "neurons"):
            X = X - self.x_map_.predict(M)
        if y is not None:
            y = np.asarray(y, float)
            if self.remove_from in ("both", "pupil"):
                y = y - self.y_map_.predict(M)[:, 0]
        return X, y

    def fit(self, X, y, movement):
        X = np.asarray(X, float); y = np.asarray(y, float); M = np.asarray(movement, float)
        a = np.asarray(self.alphas)
        self.x_map_ = _RidgeMap(M, X, a, self.inner_folds, self.gap) if self.remove_from in ("both", "neurons") else None
        self.y_map_ = _RidgeMap(M, y[:, None], a, self.inner_folds, self.gap) if self.remove_from in ("both", "pupil") else None
        Xr, yr = self._resid(X, y, M)
        self.decoder_ = BlockRidgeDecoder(self.alphas, self.inner_folds, self.gap).fit(Xr, yr)
        return self

    def predict(self, X, movement):
        Xr, _ = self._resid(X, None, movement)
        return self.decoder_.predict(Xr)

    def residual_target(self, y, movement):
        """y with the training-row movement prediction removed (what predict() estimates)."""
        if self.remove_from not in ("both", "pupil"):
            return np.asarray(y, float)
        return np.asarray(y, float) - self.y_map_.predict(np.asarray(movement, float))[:, 0]

    def score(self, X, y, movement):
        yt = self.residual_target(y, movement)
        p = self.predict(X, movement)
        return 1 - ((yt - p) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()


def cross_validated_scores(X, y, movement=None, valid=None, n_folds: int = 5, gap: int = 50,
                           n_shifts: int = 200, seed: int = 0, remove_from: str = "both") -> dict:
    """Layer 1 (and, with `movement`, Layer 2) scores for one recording, as arrays.

    Same computation as the session-level analyses for the ALL group:
    time-block CV, inner-CV ridge strength, circular-shift null on the
    (residual) target. Returns r2, null mean / p95, p and excess_r2 for each
    layer, plus retained_frac = L2 r2 / L1 r2 when both are computed.
    """
    X = np.asarray(X); y = np.asarray(y, float)       # X keeps its dtype, as in movement.run_session
    valid = np.ones(len(y), bool) if valid is None else np.asarray(valid, bool)

    def summarise(o):
        r2, null = o["r2"][0], o["r2"][1:]
        return {"r2": r2, "null_mean": null.mean(), "null_p95": np.percentile(null, 95),
                "p": (1 + (null >= r2).sum()) / (1 + len(null)), "excess_r2": r2 - null.mean()}

    Y, _ = shift_matrix(y, n_shifts, seed=seed)
    out = {"L1": summarise(decode_block_cv(X, Y, valid, n_folds=n_folds, gap=gap))}
    if movement is None:
        return out
    M = np.asarray(movement, float)
    Xr, Ys = [], []
    for tr, te in block_folds(len(y), n_folds, gap):
        trv = tr[valid[tr]]
        xr = residualize(M, X, trv, gap)[0] if remove_from in ("both", "neurons") else X
        Xr.append(xr.astype(np.float32))          # as movement.run_session stores them
        r = residualize(M, y[:, None], trv, gap)[0][:, 0] if remove_from in ("both", "pupil") else y
        Ys.append(shift_matrix(r, n_shifts, seed=seed)[0])
    o = decode_block_cv(None, Ys[0], valid, n_folds=n_folds, gap=gap, fold_data=lambda k, tr, te: (Xr[k], Ys[k]))
    out["L2"] = summarise(o)
    out["retained_frac"] = out["L2"]["r2"] / out["L1"]["r2"] if out["L1"]["r2"] > 0 else np.nan
    return out
