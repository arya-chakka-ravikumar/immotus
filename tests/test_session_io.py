# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Session format, array input, and the generic NWB loader."""
import numpy as np
import pandas as pd
import pytest

from immotus.session import from_arrays, load_binned, rebin, save_binned


def toy(T=600, N=7, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, (T, N))
    pupil = rng.normal(size=T); pupil[50:60] = np.nan
    return from_arrays(counts, pupil, 0.2, regions=list("AAABBBC"),
                       movement={"wheel_vel": rng.normal(size=T), "lick_rate": rng.random(T)})


def test_from_arrays_fields():
    S = toy()
    assert S["counts"].dtype == np.uint8 and S["counts"].shape == (600, 7)
    assert S["beh"].pupil_missing.sum() == 10
    assert list(S["units"].beryl) == list("AAABBBC")
    assert np.allclose(np.diff(S["t"]), 0.2)


def test_from_arrays_checks_lengths():
    with pytest.raises(ValueError):
        from_arrays(np.zeros((10, 2)), np.zeros(9), 0.2)


def test_save_load_roundtrip(tmp_path):
    S = toy()
    trials = pd.DataFrame({"intervals_0": [1.0, 5.0], "intervals_1": [4.0, 9.0]})
    p = save_binned(tmp_path / "s.npz", "s", S["t"], S["counts"], 0.2, S["units"], dict(S["beh"]), trials)
    L = load_binned(p)
    assert L["eid"] == "s" and np.array_equal(L["counts"], S["counts"])
    assert np.allclose(L["beh"].pupil.to_numpy(), S["beh"].pupil.to_numpy(), equal_nan=True)
    assert list(L["units"].beryl) == list("AAABBBC")
    assert L["trials"].intervals_1.tolist() == [4.0, 9.0]


def test_rebin_sums_counts_and_averages_behaviour():
    S = toy()
    t, C, beh = rebin(S, 0.6)
    assert C.shape == (200, 7)
    assert np.array_equal(C[0], S["counts"][:3].sum(0))
    assert beh.wheel_vel.iloc[0] == pytest.approx(S["beh"].wheel_vel.iloc[:3].mean())


def test_nwb_loader(tmp_path):
    pynwb = pytest.importorskip("pynwb")
    from datetime import datetime, timezone

    from pynwb import NWBHDF5IO, NWBFile, TimeSeries
    from pynwb.behavior import PupilTracking

    from immotus.io.nwb import load_nwb

    rng = np.random.default_rng(3)
    nwb = NWBFile("test", "nwb-test", datetime(2026, 1, 1, tzinfo=timezone.utc))
    cam_t = np.arange(0, 100, 1 / 30)
    pupil = np.sin(cam_t / 5)
    pupil[300:330] = np.nan                                     # tracking dropout, 10-11 s
    beh = nwb.create_processing_module("behavior", "behaviour")
    beh.add(PupilTracking(TimeSeries(name="pupil_diameter", data=pupil, timestamps=cam_t, unit="px")))
    beh.add(TimeSeries(name="wheel_velocity", data=np.cos(cam_t), timestamps=cam_t, unit="rad/s"))
    beh.add(TimeSeries(name="licks", data=np.ones(50), timestamps=np.sort(rng.uniform(0, 100, 50)), unit="n"))
    nwb.add_unit_column("location", "brain region")
    spikes = [np.sort(rng.uniform(0, 100, n)) for n in (200, 400, 50)]
    for s, loc in zip(spikes, ["MOs", "MOs", "CA1"]):
        nwb.add_unit(spike_times=s, location=loc)
    nwb.add_trial(start_time=5.0, stop_time=20.0)
    nwb.add_trial(start_time=30.0, stop_time=80.0)
    with NWBHDF5IO(tmp_path / "t.nwb", "w") as io:
        io.write(nwb)

    S = load_nwb(tmp_path / "t.nwb", pupil="processing/behavior/PupilTracking/pupil_diameter",
                 movement={"wheel_vel": "processing/behavior/wheel_velocity"},
                 events={"lick_rate": "processing/behavior/licks"}, bin_s=0.2, out=tmp_path / "t.npz")
    edges0, edges1 = 1.0, 99.0 - 1 / 30          # +-1 s inside the shared data range
    assert S["t"][0] == pytest.approx(edges0 + 0.1)
    for j, s in enumerate(spikes):
        n = ((s >= edges0) & (s < edges0 + 0.2 * len(S["t"]))).sum()
        assert S["counts"][:, j].sum() == n
    assert list(S["units"].beryl) == ["MOs", "MOs", "CA1"]
    i = np.searchsorted(S["t"], 10.5)
    assert S["beh"].pupil_missing.iloc[i]
    k = np.searchsorted(S["t"], 50.1)
    assert S["beh"].pupil.iloc[k] == pytest.approx(np.sin(cam_t[(cam_t >= S["t"][k] - 0.1) & (cam_t < S["t"][k] + 0.1)] / 5).mean())
    assert S["trials"].intervals_0.tolist() == [5.0, 30.0]
