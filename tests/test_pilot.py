# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""The package reproduces the Awake but Still pilot numbers.

data/pilot_inputs.npz holds the pilot session's model inputs exactly as the
pilot script built them (IBL session c23b4118, 79 good units, 0.2 s bins,
sqrt + 1-bin smoothing, 120 s drift filter, lagged wheel / motion energy /
licks). It was rebuilt with reference.load_session from the IBL index the
project downloaded on 2026-12-15 (cache_info date_created 2025-02-20). The
IBL re-released the camera files since (index of 2026-12-18), so rebuilding
from today's index gives different pupil traces and different numbers.

data/pilot_summary.json is the pilot's saved output, unchanged.
"""
import json

import numpy as np
import pytest

from immotus.reference import decode_cv, shift_null

TOL = 1e-6


@pytest.fixture(scope="module")
def pilot(data_dir):
    z = np.load(data_dir / "pilot_inputs.npz")
    return z["X"], z["y"], z["M"], z["regions"], json.load(open(data_dir / "pilot_summary.json"))


def test_inputs_match_pilot_shape(pilot):
    X, y, M, regions, ref = pilot
    assert X.shape[1] == ref["groups"][0]["n_units"] == 79
    for g in ref["groups"][1:]:
        assert (regions == g["group"]).sum() == g["n_units"]


def test_movement_to_pupil(pilot):
    X, y, M, regions, ref = pilot
    assert decode_cv(M, y)[0] == pytest.approx(ref["r2_movement_to_pupil"], abs=TOL)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_layer1_and_layer2_per_group(pilot, i):
    X, y, M, regions, ref = pilot
    g = ref["groups"][i]
    m = np.ones(X.shape[1], bool) if g["group"] == "ALL" else regions == g["group"]
    assert decode_cv(X[:, m], y)[0] == pytest.approx(g["L1_r2"], abs=TOL)
    assert decode_cv(X[:, m], y, M=M)[0] == pytest.approx(g["L2_r2"], abs=TOL)


def test_layer2_shift_null(pilot):
    X, y, M, regions, ref = pilot
    null = shift_null(X, y, M=M, n_shuffles=50)
    L2 = ref["groups"][0]["L2_r2"]
    assert null.mean() == pytest.approx(ref["L2_null_mean"], abs=TOL)
    assert np.percentile(null, 95) == pytest.approx(ref["L2_null_95"], abs=TOL)
    assert (1 + (null >= L2).sum()) / (1 + len(null)) == pytest.approx(ref["L2_p"])
