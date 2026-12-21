# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Allen Visual Behavior Neuropixels (VBN) sessions converted to the same compact
binned format as the IBL sessions (see session.py), so the baseline and movement
analyses run on them unchanged.

Files are read remotely (HTTP range requests via remfile + h5py); only spike times
of the selected units, pupil, running, licks and trial times are transferred, and
nothing large is written to disk.

Differences from IBL that matter for interpretation:
- pupil = sqrt(pupil ellipse area) (proportional to diameter), blinks removed;
- movement signals are only running speed (as "wheel_vel") and lick rate: VBN NWB
  files have no face motion energy or pose tracking, so Layer 2 removal is weaker;
- the "task" epoch = the active change-detection block (trials table).
Unit QC (Allen's recommended defaults): quality == good, isi_violations < 0.5,
amplitude_cutoff < 0.1, presence_ratio > 0.9.

Moved from awake/vbn.py; code unchanged except that the .npz is written by
session.save_binned. `units` is the Allen units table (e.g. the project's
data/vbn_units.parquet, from the VBN project cache).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..session import _bin_mean, _fill, save_binned

BUCKET = "https://visual-behavior-neuropixels-data.s3.us-west-2.amazonaws.com/visual-behavior-neuropixels/"
NWB = BUCKET + "behavior_ecephys_sessions/{sid}/ecephys_session_{sid}.nwb"


def good_units(units: pd.DataFrame) -> pd.DataFrame:
    return units[(units.quality == "good") & (units.isi_violations < 0.5)
                 & (units.amplitude_cutoff < 0.1) & (units.presence_ratio > 0.9)]


def preprocess_vbn(sid: int, units: pd.DataFrame, out_dir: str | Path, bin_s: float = 0.2) -> Path:
    import h5py
    import remfile
    from iblatlas.regions import BrainRegions

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"vbn_{sid}.npz"
    if out.exists():
        return out
    t_start = time.time()
    f = h5py.File(remfile.File(NWB.format(sid=sid)), "r")

    # --- behaviour ---
    et = f["acquisition/EyeTracking"]
    cam_t = et["eye_tracking/timestamps"][:]
    area = et["pupil_tracking/area"][:].astype(float)
    blink = et["likely_blink/data"][:].astype(bool)
    area[blink | ~np.isfinite(area) | (area <= 0)] = np.nan
    pupil = np.sqrt(area)
    run = f["processing/running/speed"]
    run_t, run_v = run["timestamps"][:], run["data"][:]
    licks = f["processing/licking/licks/timestamps"][:]
    tr = f["intervals/trials"]
    trials = pd.DataFrame({"intervals_0": tr["start_time"][:], "intervals_1": tr["stop_time"][:]})

    fin = np.isfinite(pupil) & np.isfinite(cam_t)
    t0 = max(cam_t[fin][0], run_t[0]) + 1
    t1 = min(cam_t[fin][-1], run_t[-1]) - 1
    edges = np.arange(t0, t1, bin_s)
    t = edges[:-1] + bin_s / 2
    T = len(t)
    beh = {"pupil": _bin_mean(cam_t, pupil, edges),
           "pupil_raw": _bin_mean(cam_t, pupil, edges),
           "wheel_vel": _bin_mean(run_t, run_v, edges),      # running speed, cm/s
           "lick_rate": np.histogram(licks, edges)[0] / bin_s}
    beh["pupil_missing"] = ~np.isfinite(beh["pupil"])
    for k in ("wheel_vel", "lick_rate"):
        beh[k] = _fill(np.asarray(beh[k], float))

    # --- neurons ---
    u = good_units(units[units.ecephys_session_id == sid])
    ids = f["units/id"][:]
    pos = {v: i for i, v in enumerate(ids)}
    u = u[u.unit_id.isin(pos)].copy()
    u["row"] = u.unit_id.map(pos)
    u = u.sort_values("row")
    idx_end = f["units/spike_times_index"][:]
    st_ds = f["units/spike_times"]
    C = np.zeros((T, len(u)), np.int32)
    # read contiguous runs of selected units in one request each
    rows = u.row.to_numpy()
    starts = np.r_[0, idx_end][rows]; ends = idx_end[rows]
    blocks, cur = [], [0]
    for j in range(1, len(rows)):
        if rows[j] == rows[j - 1] + 1:
            cur.append(j)
        else:
            blocks.append(cur); cur = [j]
    blocks.append(cur)
    for b in blocks:
        s0, s1 = starts[b[0]], ends[b[-1]]
        st = st_ds[s0:s1]
        for j in b:
            x = st[starts[j] - s0: ends[j] - s0]
            x = x[(x >= edges[0]) & (x < edges[-1])]
            C[:, j] = np.bincount(np.searchsorted(edges, x, side="right") - 1, minlength=T)[:T]
    br = BrainRegions()
    a2i = dict(zip(br.acronym, np.abs(br.id)))
    allen = np.array([a2i.get(a, 0) for a in u.structure_acronym.astype(str)])
    U = pd.DataFrame({
        "probe": u.ecephys_probe_id.astype(str).to_numpy(), "cluster_id": u.unit_id.to_numpy(float),
        "allen_id": allen.astype(float), "acronym": u.structure_acronym.astype(str).to_numpy(),
        "beryl": br.id2acronym(br.remap(allen, source_map="Allen", target_map="Beryl")),
        "cosmos": br.id2acronym(br.remap(allen, source_map="Allen", target_map="Cosmos")),
        "firing_rate": u.firing_rate.to_numpy(float),
        "depth": u.probe_vertical_position.to_numpy(float)})
    save_binned(out, f"vbn_{sid}", t, np.minimum(C, 255).astype(np.uint8), bin_s, U, beh, trials)
    print(f"vbn {sid}: {len(U)} units, {T*bin_s/60:.0f} min, {time.time()-t_start:.0f}s", flush=True)
    return out
