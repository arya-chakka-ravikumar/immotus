# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Any NWB file with sorted units and a pupil trace -> the binned session format.

New in the package (no counterpart in the Awake but Still research code).
Binning follows the IBL and Allen loaders exactly: the session runs from 1 s
after the later of (first finite pupil sample, first movement sample) to 1 s
before the earlier of the last ones; behaviour is averaged within bins,
movement gaps are filled by linear interpolation, pupil gaps stay NaN and are
flagged in `pupil_missing`.

NWB files differ in where they keep things, so the caller says where with
slash paths from the file root, for example
    pupil    = "processing/behavior/PupilTracking/pupil_diameter"
    movement = {"wheel_vel": "processing/behavior/wheel_velocity",
                "motion_energy": "processing/behavior/face_motion_energy"}
    events   = {"lick_rate": "processing/behavior/licks"}   # event times -> rate
Movement names should come from movement.MOVEMENT (wheel_vel feeds wheel_speed)
so that Layer 2 uses them. A path may point to a TimeSeries; for `events` it may
also point to a TimeSeries whose timestamps are the events.

Regions: by default the units table's `location` column, else the electrode
`location` of each unit's first electrode. With `allen_regions=True` the
acronyms are mapped to Beryl / Cosmos groupings with iblatlas (as for IBL and
Allen data); otherwise `beryl` and `cosmos` both hold the raw label.

Remote files: pass an https:// URL; it is read lazily with remfile + h5py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..session import _bin_mean, _fill, save_binned


def _get(root, path: str):
    obj = root
    """Follow a slash path: attributes first (acquisition, processing), then names."""
    for seg in [p for p in path.strip("/").split("/") if p]:
        nxt = getattr(obj, seg, None)
        obj = nxt if nxt is not None else obj[seg]
    return obj


def _series(ts):
    """(timestamps, data) of a TimeSeries, data reduced to 1-D."""
    t = np.asarray(ts.get_timestamps(), float)
    d = np.asarray(ts.data[:], float)
    if d.ndim > 1:
        d = d.reshape(len(d), -1)[:, 0]
    n = min(len(t), len(d))
    return t[:n], d[:n]


def _event_times(obj):
    if hasattr(obj, "get_timestamps"):
        return np.asarray(obj.get_timestamps(), float)
    return np.asarray(obj[:], float)


def _open(path_or_url: str | Path):
    from pynwb import NWBHDF5IO
    s = str(path_or_url)
    if s.startswith(("http://", "https://")):
        import h5py
        import remfile
        f = h5py.File(remfile.File(s), "r")
        return NWBHDF5IO(file=f, mode="r", load_namespaces=True)
    return NWBHDF5IO(s, mode="r", load_namespaces=True)


def _unit_regions(nwb, units: pd.DataFrame, region_column: str | None):
    if region_column is not None:
        return units[region_column].astype(str).to_numpy()
    if "location" in units:
        return units["location"].astype(str).to_numpy()
    if "electrodes" in units and nwb.electrodes is not None and "location" in nwb.electrodes.colnames:
        out = []
        for e in units["electrodes"]:
            loc = e["location"].iloc[0] if isinstance(e, pd.DataFrame) and len(e) else "unknown"
            out.append(str(loc))
        return np.array(out)
    return np.array(["unknown"] * len(units))


def load_nwb(path_or_url: str | Path, pupil: str, movement: dict[str, str] | None = None,
             events: dict[str, str] | None = None, bin_s: float = 0.2,
             region_column: str | None = None, unit_filter: Callable[[pd.DataFrame], pd.Series] | None = None,
             allen_regions: bool = False, session_id: str | None = None, out: str | Path | None = None) -> dict:
    """Read one NWB file into the session dict of session.py.

    pupil        path of the pupil-size TimeSeries
    movement     name -> path of continuous movement TimeSeries (bin-averaged)
    events       name -> path of event times (binned into a rate, events/s)
    unit_filter  function units_df -> boolean mask (e.g. a quality rule)
    out          if given, also save the session as a .npz there
    """
    from ..session import load_binned
    movement, events = movement or {}, events or {}
    io = _open(path_or_url)
    try:
        nwb = io.read()
        cam_t, p = _series(_get(nwb, pupil))
        mov = {k: _series(_get(nwb, v)) for k, v in movement.items()}
        ev = {k: _event_times(_get(nwb, v)) for k, v in events.items()}

        fin = np.isfinite(p) & np.isfinite(cam_t)
        if not fin.any():
            raise ValueError("pupil trace has no finite samples")
        starts = [cam_t[fin][0]] + [t[0] for t, _ in mov.values()]
        ends = [cam_t[fin][-1]] + [t[-1] for t, _ in mov.values()]
        edges = np.arange(max(starts) + 1, min(ends) - 1, bin_s)
        t = edges[:-1] + bin_s / 2
        T = len(t)
        if T < 10:
            raise ValueError("fewer than 10 bins of overlapping pupil and movement data")
        beh = {"pupil": _bin_mean(cam_t, p, edges), "pupil_raw": _bin_mean(cam_t, p, edges)}
        for k, (mt, md) in mov.items():
            beh[k] = _bin_mean(mt, md, edges)
        for k, et in ev.items():
            beh[k] = np.histogram(et, edges)[0] / bin_s
        beh["pupil_missing"] = ~np.isfinite(beh["pupil"])
        for k in list(beh):
            if k not in ("pupil", "pupil_raw", "pupil_missing"):
                beh[k] = _fill(np.asarray(beh[k], float))

        units_tab = nwb.units
        if units_tab is None:
            raise ValueError("NWB file has no units table")
        cols = [c for c in units_tab.colnames if c not in ("spike_times", "waveform_mean", "waveform_sd", "waveforms")]
        U = units_tab.to_dataframe(index=True)[cols] if cols else pd.DataFrame(index=range(len(units_tab)))
        keep = np.ones(len(U), bool) if unit_filter is None else np.asarray(unit_filter(U), bool)
        rows = np.flatnonzero(keep)
        C = np.zeros((T, len(rows)), np.int32)
        st_col = units_tab["spike_times"]
        for j, r in enumerate(rows):
            x = np.asarray(st_col[r], float)
            x = x[(x >= edges[0]) & (x < edges[-1])]
            C[:, j] = np.bincount(np.searchsorted(edges, x, side="right") - 1, minlength=T)[:T]
        reg = _unit_regions(nwb, U.iloc[rows], region_column)
        if allen_regions:
            from iblatlas.regions import BrainRegions
            br = BrainRegions()
            a2i = dict(zip(br.acronym, np.abs(br.id)))
            allen = np.array([a2i.get(a, 0) for a in reg])
            beryl = br.id2acronym(br.remap(allen, source_map="Allen", target_map="Beryl"))
            cosmos = br.id2acronym(br.remap(allen, source_map="Allen", target_map="Cosmos"))
        else:
            allen, beryl, cosmos = np.zeros(len(reg)), reg, reg
        units = pd.DataFrame({"unit_index": rows.astype(float), "acronym": reg, "allen_id": np.asarray(allen, float),
                              "beryl": beryl, "cosmos": cosmos})
        trials = None
        if nwb.trials is not None:
            trials = pd.DataFrame({"intervals_0": np.asarray(nwb.trials["start_time"][:], float),
                                   "intervals_1": np.asarray(nwb.trials["stop_time"][:], float)})
        sid = session_id or str(nwb.identifier)
    finally:
        io.close()

    counts = np.minimum(C, 255).astype(np.uint8)
    if out is not None:
        return load_binned(save_binned(out, sid, t, counts, bin_s, units, beh, trials))
    return {"eid": sid, "t": t, "counts": counts, "bin_s": float(bin_s), "units": units,
            "beh": pd.DataFrame(beh), "trials": trials if trials is not None else pd.DataFrame(),
            "passive": {}}
