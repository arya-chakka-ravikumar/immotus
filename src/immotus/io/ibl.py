# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Load IBL Brain-Wide Map files straight from the public AWS bucket.

No account or ONE login is needed. The bucket is s3://ibl-brain-wide-map-public
(us-east-1). We use two small index tables from the bucket:

* caches/openalyx/Brainwidemap/cache.zip -> sessions.pqt, datasets.pqt, QC.json
  (which sessions exist, which files each session has, and video/pupil QC)
* aggregates/2026_Q2_IBL_et_al_BWM/clusters.pqt
  (one row per sorted unit: brain region, quality label, session id)

Moved from awake/data.py (index, download, QC) and awake/preprocess.py
(preprocess: one session -> compact binned .npz, raw files deleted). Code
unchanged except that the .npz is written by session.save_binned.

A file on the bucket lives at
  data/<lab>/Subjects/<subject>/<date>/<number:03d>/<rel_path with dataset id before the extension>
for example .../alf/spikes.times.<uuid>.npy
"""
from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..session import _bin_mean, _fill, save_binned

BUCKET = "https://ibl-brain-wide-map-public.s3.amazonaws.com"
CACHE_ZIP = "caches/openalyx/Brainwidemap/cache.zip"
CLUSTERS = "aggregates/2026_Q2_IBL_et_al_BWM/clusters.pqt"


def _download(key: str, out: Path, expected_size: int | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0 and (expected_size is None or out.stat().st_size == expected_size):
        return out
    url = f"{BUCKET}/{urllib.parse.quote(key)}"
    tmp = out.with_name(out.name + ".part")
    for attempt in range(6):  # retry network errors and short reads with backoff
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                want = int(r.headers.get("Content-Length") or -1)
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            got = tmp.stat().st_size
            # trust the server's Content-Length when present (the catalogue size can be out of date
            # for files the IBL re-released); fall back to the catalogue size only without it
            if (want >= 0 and got != want) or (want < 0 and expected_size and got != expected_size):
                raise OSError(f"short download {got} of {want} bytes")
            tmp.replace(out)  # only a complete file gets the final name
            return out
        except (OSError, urllib.error.URLError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt * 3)
    return out


class BWMIndex:
    """Session, dataset and QC tables for the Brain-Wide Map release."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        z = _download(CACHE_ZIP, self.dir / "cache.zip")
        if not (self.dir / "datasets.pqt").exists():
            zipfile.ZipFile(z).extractall(self.dir)
        self.sessions = pd.read_parquet(self.dir / "sessions.pqt")
        self.datasets = pd.read_parquet(self.dir / "datasets.pqt").reset_index()
        self.qc = {r["eid"]: (r.get("extended_qc") or {}) for r in json.load(open(self.dir / "QC.json"))}

    def clusters(self, columns=None) -> pd.DataFrame:
        p = _download(CLUSTERS, self.dir / "clusters.pqt")
        return pd.read_parquet(p, columns=columns)

    def session_path(self, eid: str) -> str:
        s = self.sessions.loc[eid]
        return f"data/{s['lab']}/Subjects/{s['subject']}/{s['date']}/{int(s['number']):03d}"

    def find(self, eid: str, name: str, probe: str | None = None) -> pd.Series:
        """Return the default-revision dataset row whose file name ends with `name`."""
        d = self.datasets[(self.datasets.eid == eid) & self.datasets.rel_path.str.endswith("/" + name)]
        if "default_revision" in d and d.default_revision.any():
            d = d[d.default_revision.astype(bool)]
        if probe is not None:
            d = d[d.rel_path.str.contains(f"/{probe}/")]
        if len(d) == 0:
            raise FileNotFoundError(f"{name} not found for session {eid}")
        # Several revisions of a file can be flagged default. Take the newest
        # revision folder (#YYYY-MM-DD#) so all spike-sorting files match.
        rev = d.rel_path.str.extract(r"#([^#]+)#", expand=False).fillna("")
        return d.loc[rev.sort_values().index[-1]]

    def fetch(self, eid: str, name: str, out_dir: str | Path, probe: str | None = None) -> Path:
        row = self.find(eid, name, probe)
        rel = row.rel_path
        stem, ext = rel.rsplit(".", 1)
        key = f"{self.session_path(eid)}/{stem}.{row.id}.{ext}"
        size = int(row.file_size) if pd.notna(row.get("file_size")) else None
        return _download(key, Path(out_dir) / eid / rel.replace("#", ""), size)


def pupil_qc(qc: dict) -> dict:
    """Summarise the left-camera pupil QC for one session.

    `usable` = DLC left-camera tracking passed (or only warned) and the pupil was
    not blocked. `strict` additionally requires the pupil-diameter SNR check.
    """
    def ok(v):
        v = v[0] if isinstance(v, list) else v
        return v in (True, "PASS")

    dlc = qc.get("dlcLeft")
    usable = dlc in ("PASS", "WARNING") and ok(qc.get("_dlcLeft_pupil_blocked"))
    return {"dlcLeft": dlc, "usable": usable,
            "strict": usable and ok(qc.get("_dlcLeft_pupil_diameter_snr"))}


# --------------------------------------------------------------------------
# One session -> binned file (from awake/preprocess.py)

PROBE_FILES = ["spikes.times.npy", "spikes.clusters.npy", "clusters.metrics.pqt",
               "clusters.channels.npy", "clusters.depths.npy", "channels.brainLocationIds_ccf_2017.npy"]
SESSION_FILES = ["_ibl_leftCamera.features.pqt", "_ibl_leftCamera.times.npy",
                 "leftCamera.ROIMotionEnergy.npy", "_ibl_wheel.position.npy",
                 "_ibl_wheel.timestamps.npy", "licks.times.npy", "_ibl_trials.table.pqt"]
OPTIONAL_FILES = ["_ibl_leftCamera.dlc.pqt", "_ibl_bodyCamera.times.npy", "bodyCamera.ROIMotionEnergy.npy",
                  "_ibl_rightCamera.times.npy", "rightCamera.ROIMotionEnergy.npy",
                  "_ibl_passivePeriods.intervalsTable.csv", "_ibl_trials.stimOff_times.npy"]
DLC_POINTS = ["paw_l", "paw_r", "nose_tip", "tongue_end_l", "tongue_end_r"]


def probes(idx: "BWMIndex", eid: str) -> list[str]:
    d = idx.datasets[(idx.datasets.eid == eid) & idx.datasets.rel_path.str.endswith("spikes.times.npy")]
    return sorted({p.split("/")[1] for p in d.rel_path})




def _speed(t_src, x, y, lik, edges, thr=0.9):
    x = np.where(lik > thr, x, np.nan); y = np.where(lik > thr, y, np.nan)
    v = np.hypot(np.diff(x), np.diff(y)) / np.diff(t_src)
    return _bin_mean(t_src[1:], v, edges)


def preprocess(idx: "BWMIndex", eid: str, out_dir: str | Path, raw_dir: str | Path,
               bin_s: float = 0.2, keep_raw: bool = False) -> Path:
    from iblatlas.regions import BrainRegions
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{eid}.npz"
    if out.exists():
        return out
    br = BrainRegions()
    raw = Path(raw_dir)
    try:
        f = {n: idx.fetch(eid, n, raw) for n in SESSION_FILES}
        for n in OPTIONAL_FILES:
            try:
                f[n] = idx.fetch(eid, n, raw)
            except FileNotFoundError:
                pass

        cam_t = np.load(f["_ibl_leftCamera.times.npy"])
        feats = pd.read_parquet(f["_ibl_leftCamera.features.pqt"])
        n = min(len(cam_t), len(feats))
        cam_t = cam_t[:n]
        pupil_s = feats["pupilDiameter_smooth"].to_numpy(float)[:n]
        pupil_r = feats["pupilDiameter_raw"].to_numpy(float)[:n] if "pupilDiameter_raw" in feats else pupil_s
        me = np.load(f["leftCamera.ROIMotionEnergy.npy"]).astype(float)
        me_t = cam_t[:min(len(cam_t), len(me))]; me = me[:len(me_t)]
        wt = np.load(f["_ibl_wheel.timestamps.npy"]); wp = np.load(f["_ibl_wheel.position.npy"])
        licks = np.load(f["licks.times.npy"])

        fin = np.isfinite(pupil_s) & np.isfinite(cam_t)
        t0 = max(cam_t[fin][0], wt[0]) + 1
        t1 = min(cam_t[fin][-1], wt[-1]) - 1
        edges = np.arange(t0, t1, bin_s)
        t = edges[:-1] + bin_s / 2
        T = len(t)

        pos = np.interp(edges, wt, wp)
        beh = {
            "pupil": _bin_mean(cam_t, pupil_s, edges),
            "pupil_raw": _bin_mean(cam_t, pupil_r, edges),
            "wheel_vel": np.diff(pos) / bin_s,
            "motion_energy": _bin_mean(me_t, me, edges),
            "lick_rate": np.histogram(licks, edges)[0] / bin_s,
        }
        for cam in ("body", "right"):
            kt, km = f"_ibl_{cam}Camera.times.npy", f"{cam}Camera.ROIMotionEnergy.npy"
            if kt in f and km in f:
                ct = np.load(f[kt]); cm = np.load(f[km]).astype(float); m = min(len(ct), len(cm))
                beh[f"motion_energy_{cam}"] = _bin_mean(ct[:m], cm[:m], edges)
        if "_ibl_leftCamera.dlc.pqt" in f:
            dlc = pd.read_parquet(f["_ibl_leftCamera.dlc.pqt"]); m = min(len(dlc), len(cam_t))
            for p in DLC_POINTS:
                if f"{p}_x" in dlc:
                    beh[f"speed_{p}"] = _speed(cam_t[:m], dlc[f"{p}_x"].to_numpy(float)[:m],
                                               dlc[f"{p}_y"].to_numpy(float)[:m],
                                               dlc[f"{p}_likelihood"].to_numpy(float)[:m], edges)
        beh["pupil_missing"] = ~np.isfinite(beh["pupil"])
        for k, v in beh.items():
            if k not in ("pupil", "pupil_raw", "pupil_missing"):
                beh[k] = _fill(np.asarray(v, float))

        # neurons
        counts, meta = [], []
        for pr in probes(idx, eid):
            try:
                pf = {nm: idx.fetch(eid, nm, raw, probe=pr) for nm in PROBE_FILES}
            except FileNotFoundError as e:
                print(f"  {eid[:8]} {pr}: skipped ({e})")
                continue
            st = np.load(pf["spikes.times.npy"]); sc = np.load(pf["spikes.clusters.npy"])
            m = pd.read_parquet(pf["clusters.metrics.pqt"])
            cid = m["cluster_id"].to_numpy() if "cluster_id" in m else m.index.to_numpy()
            ch = np.load(pf["clusters.channels.npy"]); dep = np.load(pf["clusters.depths.npy"])
            loc = np.load(pf["channels.brainLocationIds_ccf_2017.npy"])
            good = np.sort(cid[m["label"].to_numpy() == 1])
            if len(good) == 0:
                continue
            allen = loc[ch[good]]
            keep = np.isin(sc, good) & (st >= edges[0]) & (st < edges[-1])
            col = np.searchsorted(good, sc[keep])
            row = np.searchsorted(edges, st[keep], side="right") - 1
            C = np.zeros((T, len(good)), np.int32)
            np.add.at(C, (row, col), 1)
            counts.append(np.minimum(C, 255).astype(np.uint8))
            fr = m.set_index(m["cluster_id"] if "cluster_id" in m else m.index)["firing_rate"].reindex(good).to_numpy()
            meta.append(pd.DataFrame({
                "probe": pr, "cluster_id": good, "allen_id": allen,
                "acronym": br.id2acronym(allen),
                "beryl": br.id2acronym(br.remap(allen, source_map="Allen", target_map="Beryl")),
                "cosmos": br.id2acronym(br.remap(allen, source_map="Allen", target_map="Cosmos")),
                "firing_rate": fr, "depth": dep[good]}))
        if not counts:
            raise RuntimeError("no good units")
        X = np.concatenate(counts, axis=1); U = pd.concat(meta, ignore_index=True)

        trials = pd.read_parquet(f["_ibl_trials.table.pqt"])
        pp = (pd.read_csv(f["_ibl_passivePeriods.intervalsTable.csv"], index_col=0)
              if "_ibl_passivePeriods.intervalsTable.csv" in f else None)
        return save_binned(out, eid, t, X, bin_s, U, beh, trials, pp)
    finally:
        if not keep_raw:
            shutil.rmtree(raw / eid, ignore_errors=True)

