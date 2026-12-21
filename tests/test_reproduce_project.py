# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""The packaged Layer 2 gives the same numbers as the research pipeline, and
the array interface gives the same numbers as the session interface.

The research-pipeline check needs the Awake but Still data, which is not
shipped with the package. Set IMMOTUS_DATA to a folder holding
  binned/<eid>.npz           preprocessed sessions
  reference/<eid>.csv        what the research code (awake/layer2.py) wrote for them
  LOCKED_CONFIG_L2.json      the settings those CSVs were made with
and every number must match (differences up to ~1e-8 come from floating-point
summation order on another machine and from the CSVs' rounding).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from immotus.baseline import prepare
from immotus.benchmark import synthetic_sessions
from immotus.estimators import cross_validated_scores
from immotus.movement import L2Config, movement_matrix, run_session
from immotus.session import load_binned

TOL = 1e-6


def locked(path):
    c = json.load(open(path))
    return L2Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()
                       if not k.startswith("_") and k != "variants"})


def compare(new, ref):
    assert list(new.group) == list(ref.group)
    num = [c for c in ref.columns if not c.startswith("cfg_") and pd.api.types.is_numeric_dtype(ref[c])]
    for c in num:
        np.testing.assert_allclose(new[c].to_numpy(float), ref[c].to_numpy(float), atol=TOL, rtol=1e-6, err_msg=c)  # rtol: retained_frac divides by small R^2


def test_array_interface_matches_session_interface():
    """estimators.cross_validated_scores on the same arrays gives the ALL row."""
    S = synthetic_sessions(n_sessions=1, minutes=20)[0]
    cfg = L2Config(epoch="all", n_match=0, n_shifts=30, do_regions=False)
    row = run_session(S, cfg).iloc[0]
    X, y, valid, _ = prepare(S, cfg)
    M, _, _ = movement_matrix(S, cfg)
    gap = int(round(cfg.gap_s / cfg.bin_s))
    o = cross_validated_scores(X, y, movement=M, valid=valid, n_folds=cfg.n_folds, gap=gap,
                               n_shifts=cfg.n_shifts, seed=cfg.seed)
    assert o["L1"]["r2"] == pytest.approx(row.r2_L1, abs=1e-12)
    assert o["L2"]["r2"] == pytest.approx(row.r2, abs=1e-12)
    assert o["L2"]["null_mean"] == pytest.approx(row.null_mean, abs=1e-12)
    assert o["L2"]["p"] == pytest.approx(row.p)


@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("IMMOTUS_DATA"), reason="IMMOTUS_DATA not set")
def test_research_pipeline_sessions():
    root = Path(os.environ["IMMOTUS_DATA"])
    cfg = locked(root / "LOCKED_CONFIG_L2.json")
    refs = sorted((root / "reference").glob("*.csv"))
    assert refs, "no reference CSVs"
    for f in refs:
        compare(run_session(load_binned(root / "binned" / f"{f.stem}.npz"), cfg), pd.read_csv(f))
