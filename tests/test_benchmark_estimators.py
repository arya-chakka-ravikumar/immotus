# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Benchmark table arithmetic, the synthetic known-answer benchmark, and the
scikit-learn style classes."""
import numpy as np
import pandas as pd
import pytest

from immotus.benchmark import region_table, synthetic_sessions
from immotus.estimators import BlockRidgeDecoder, MovementIndependentDecoder
from immotus.movement import L2Config, residualize, run_session
from immotus.ridge import block_folds, decode_block_cv


def test_region_table_arithmetic():
    rows = pd.DataFrame({
        "eid": ["s1", "s2", "s3", "s1", "s2", "s3"],
        "group": ["beryl:A"] * 3 + ["beryl:B"] * 3,
        "n_units": 10, "r2_L1": [0.4, 0.2, 0.3, 0.2, 0.2, -0.1], "r2": [0.2, 0.1, 0.0, 0.0, 0.1, 0.05]})
    subj = {"s1": "m1", "s2": "m1", "s3": "m2"}
    T = region_table(rows, subj).set_index("region")
    # region A: mouse means L1 = (0.3, 0.3), L2 = (0.15, 0.0)
    assert T.loc["A", "n_mice"] == 2 and T.loc["A", "n_sessions"] == 3
    assert T.loc["A", "L1_r2"] == pytest.approx(0.3) and T.loc["A", "L2_r2"] == pytest.approx(0.075)
    assert T.loc["A", "retained_share"] == pytest.approx(0.25)
    assert T.loc["A", "disappeared_share"] == pytest.approx(0.75)
    assert T.loc["A", "retained_share_median"] == pytest.approx(0.25)
    # region B: mouse m2 has L1 <= 0 and is left out of the per-mouse ratio
    assert T.loc["B", "n_mice_L1_pos"] == 1
    assert T.loc["B", "retained_share_median"] == pytest.approx(0.25)


@pytest.fixture(scope="module")
def synthetic_rows():
    cfg = L2Config(epoch="all", n_match=0, n_shifts=40)
    return pd.concat([run_session(S, cfg) for S in synthetic_sessions(n_sessions=3, minutes=30)])


def test_synthetic_movement_only_region_disappears(synthetic_rows):
    T = region_table(synthetic_rows).set_index("region")
    assert T.loc["MOVE", "L1_r2"] > 0.1
    assert abs(T.loc["MOVE", "L2_r2"]) < 0.05


def test_synthetic_ordering(synthetic_rows):
    T = region_table(synthetic_rows).set_index("region")
    assert T.loc["AROUSAL", "retained_share"] > T.loc["MIXED", "retained_share"] > T.loc["MOVE", "retained_share"]


def _data(T=3000, N=25, seed=0):
    rng = np.random.default_rng(seed)
    lat = np.convolve(rng.normal(size=T), np.ones(40) / 40, "same"); lat /= lat.std()
    mv = np.abs(np.convolve(rng.normal(size=T), np.ones(10) / 10, "same"))
    M = np.column_stack([np.roll(mv, k) for k in (0, 5, 10)])
    X = rng.normal(size=(T, N)) + np.outer(lat, rng.uniform(0.2, 0.6, N)) + np.outer(mv, rng.uniform(0.5, 1, N))
    y = lat + mv + 0.3 * rng.normal(size=T)
    return X, y, M


def test_block_ridge_matches_one_fold_of_decode_block_cv():
    X, y, _ = _data()
    o = decode_block_cv(X, y, n_folds=5, gap=50, return_pred=True)
    tr, te = block_folds(len(y), 5, 50)[2]
    d = BlockRidgeDecoder(gap=50).fit(X[tr], y[tr])
    assert d.alpha_[0] == o["alpha"][2, 0]
    np.testing.assert_allclose(d.predict(X[te]), o["pred"][te, 0], atol=1e-10)


def test_movement_independent_decoder_matches_residualize():
    """The fitted movement models give the same residuals as movement.residualize
    fitted on the same rows (what Layer 2 does inside each fold)."""
    X, y, M = _data()
    tr, te = block_folds(len(y), 5, 50)[1]
    m = MovementIndependentDecoder(gap=50).fit(X[tr], y[tr], movement=M[tr])
    rows = np.arange(len(tr))
    xr, _ = residualize(M[tr], X[tr], rows, 50)
    yr, _ = residualize(M[tr], y[tr][:, None], rows, 50)
    np.testing.assert_allclose(X[tr] - m.x_map_.predict(M[tr]), xr, atol=1e-10)
    np.testing.assert_allclose(m.residual_target(y[tr], M[tr]), yr[:, 0], atol=1e-10)
    assert np.isfinite(m.score(X[te], y[te], movement=M[te]))
