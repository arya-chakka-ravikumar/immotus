# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Checks that the decoding machinery does what the notes claim.

Moved from code/tests/test_core.py (the decoding, movement-removal and
statistics tests; the Layer 3/4/6 tests stay in the research repository).

Each test builds synthetic data where the right answer is known.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge

from immotus.movement import residualize
from immotus.ridge import _predict, _svd_fit, block_folds, decode_block_cv, shift_matrix
from immotus.stats import bh_fdr

rng = np.random.default_rng(1)


def slow(T, sigma=25):
    x = gaussian_filter1d(rng.normal(size=T), sigma)
    return x / x.std()


def test_ridge_matches_sklearn():
    X = rng.normal(size=(400, 20)) * 3 + 1; y = X @ rng.normal(size=20) + rng.normal(size=400)
    Xte = rng.normal(size=(50, 20))
    f = _svd_fit(X)
    mine = _predict(f, y[:, None], Xte, np.array([5.0]))[:, 0]
    mu, sd = X.mean(0), X.std(0)
    ref = Ridge(alpha=5.0).fit((X - mu) / sd, y).predict((Xte - mu) / sd)
    assert np.allclose(mine, ref, atol=1e-8)


def test_block_folds_gap_and_cover():
    T, gap = 1000, 30
    seen = np.zeros(T, int)
    for tr, te in block_folds(T, 5, gap):
        seen[te] += 1
        assert np.intersect1d(tr, te).size == 0
        # no training bin within `gap` of the test block
        assert np.min(np.abs(tr[:, None] - te[None, [0, -1]])) > gap - 1
    assert np.all(seen == 1)


def test_signal_is_found():
    T, N = 6000, 40
    lat = slow(T)
    X = rng.normal(size=(T, N)) + np.outer(lat, rng.uniform(0.2, 0.6, N))
    y = lat + 0.5 * rng.normal(size=T)
    Y, _ = shift_matrix(y, 50)
    o = decode_block_cv(X, Y)
    assert o["r2"][0] > 0.5
    assert o["r2"][0] > o["r2"][1:].max()


def test_null_is_calibrated_on_unrelated_slow_signals():
    """Two independent slow signals: the real R2 should look like a null draw.
    Random splits would call this significant; time blocks + shift null do not."""
    ps = []
    for i in range(12):
        T, N = 3000, 20
        X = np.column_stack([slow(T) for _ in range(N)])
        y = slow(T)
        Y, _ = shift_matrix(y, 60, seed=i)
        o = decode_block_cv(X, Y)
        ps.append((1 + (o["r2"][1:] >= o["r2"][0]).sum()) / 61)
    ps = np.array(ps)
    assert (ps < 0.05).mean() <= 0.25      # ~5% expected; generous bound for 12 draws
    assert np.median(ps) > 0.15


def test_movement_removal_kills_movement_only_signal():
    """Neurons and pupil both driven ONLY by movement -> Layer 2 R2 ~ 0."""
    T, N = 6000, 30
    mv = np.abs(slow(T, 10))
    M = np.column_stack([np.roll(mv, k) for k in (0, 5, 10, 15)])
    X = np.outer(mv, rng.uniform(0.5, 1, N)) + rng.normal(size=(T, N))
    y = np.roll(mv, 10) + 0.3 * rng.normal(size=T)
    l1 = decode_block_cv(X, y)["r2"][0]
    gap = 50
    folds = block_folds(T, 5, gap)
    Xr = [residualize(M, X, tr, gap)[0] for tr, _ in folds]
    yr = [residualize(M, y[:, None], tr, gap)[0] for tr, _ in folds]
    l2 = decode_block_cv(None, yr[0], fold_data=lambda k, tr, te: (Xr[k], yr[k]))["r2"][0]
    assert l1 > 0.1
    assert abs(l2) < 0.05


def test_movement_removal_keeps_independent_arousal():
    """Pupil = movement + an independent arousal signal that neurons also carry:
    Layer 2 should keep a clearly positive score."""
    T, N = 6000, 30
    mv = np.abs(slow(T, 10)); ar = slow(T, 30)
    M = np.column_stack([np.roll(mv, k) for k in (0, 5, 10)])
    X = np.outer(mv, rng.uniform(0.5, 1, N)) + np.outer(ar, rng.uniform(0.2, 0.5, N)) + rng.normal(size=(T, N))
    y = mv + ar + 0.3 * rng.normal(size=T)
    gap = 50
    folds = block_folds(T, 5, gap)
    Xr = [residualize(M, X, tr, gap)[0] for tr, _ in folds]
    yr = [residualize(M, y[:, None], tr, gap)[0] for tr, _ in folds]
    l2 = decode_block_cv(None, yr[0], fold_data=lambda k, tr, te: (Xr[k], yr[k]))["r2"][0]
    assert l2 > 0.3


def test_bh_fdr():
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.5, np.nan]))
    assert np.allclose(q[:4], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    assert np.isnan(q[4])


def test_unit_silent_in_training_does_not_explode():
    """A neuron silent in the training blocks and active in one test block must
    not blow the prediction up (seen in the first exploration run)."""
    T, N = 5000, 30
    lat = slow(T)
    X = rng.normal(size=(T, N)) + np.outer(lat, rng.uniform(0.2, 0.6, N))
    X[:, 0] = 1e-9 * rng.normal(size=T)          # essentially constant...
    X[:900, 0] = 50 * rng.normal(size=900)      # ...except inside test block 1
    y = lat + 0.5 * rng.normal(size=T)
    o = decode_block_cv(X, y)
    assert o["r2_fold"][0, 0] > 0.3
    assert o["r2"][0] > 0.3
