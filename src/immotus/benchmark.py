# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Benchmark: for each brain region, how much apparent pupil coding disappears
once movement is removed.

New in the package. For every session the movement analysis
(movement.run_session) already reports, per region,
  r2_L1  decoding score from raw activity (pupil coding as it first appears)
  r2     decoding score after movement is removed from neurons and pupil (Layer 2)
This module turns those session rows into one row per region, with the mouse
as the unit:
  1. average r2_L1 and r2 over each mouse's sessions
  2. per region: mean over mice of each, and the retained share
       retained_share          = mean L2 / mean L1        (ratio of means)
       retained_share_median   = median over mice of (mouse L2 / mouse L1),
                                 mice with L1 <= 0 left out
       disappeared_share       = 1 - retained_share
     plus a bootstrap 95% CI of the median retained share (resampling mice).
It reports numbers only. It does not test or rank regions.

`synthetic_sessions` builds sessions where the answer is known (regions whose
pupil coding is all movement, all arousal, or a mix) so the benchmark can be
checked end to end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .movement import L2Config, run_session
from .session import from_arrays, load_binned
from .stats import boot_ci


def run_sessions(paths, cfg: L2Config, out_dir: str | Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """movement.run_session on every binned session file; one CSV per session
    in out_dir (re-used if already there). Returns the concatenated rows."""
    rows = []
    for i, p in enumerate(paths, 1):
        p = Path(p)
        f = Path(out_dir) / f"{p.stem}.csv" if out_dir is not None else None
        if f is not None and f.exists():
            df = pd.read_csv(f)
        else:
            df = run_session(load_binned(p), cfg)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(f, index=False)
        if verbose:
            print(f"[{i}/{len(paths)}] {p.stem}: {len(df)} groups", flush=True)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def region_table(session_rows: pd.DataFrame, subjects: pd.DataFrame | dict | None = None,
                 min_mice: int = 1, min_units: int = 0, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """One row per group (ALL, cosmos:<area>, beryl:<region>).

    subjects: table with eid and subject columns (or dict eid -> subject);
    without it every session counts as its own mouse.
    """
    d = session_rows.copy()
    if subjects is None:
        d["subject"] = d["eid"]
    else:
        m = subjects if isinstance(subjects, dict) else dict(zip(subjects["eid"], subjects["subject"]))
        d["subject"] = d["eid"].map(m)
        if d["subject"].isna().any():
            raise ValueError("some sessions have no subject: " + ", ".join(d.loc[d.subject.isna(), "eid"].unique()[:5]))
    d = d[(d.n_units >= min_units) & d.r2_L1.notna() & d.r2.notna()]
    pm = d.groupby(["group", "subject"]).agg(L1=("r2_L1", "mean"), L2=("r2", "mean"),
                                             n_sessions=("eid", "nunique")).reset_index()
    out = []
    for g, x in pm.groupby("group"):
        if len(x) < min_mice:
            continue
        L1, L2 = x.L1.mean(), x.L2.mean()
        pos = x[x.L1 > 0]
        ratio = (pos.L2 / pos.L1).to_numpy()
        lo, hi = boot_ci(ratio, n=n_boot, seed=seed) if len(ratio) >= 2 else (np.nan, np.nan)
        out.append({"group": g, "level": g.split(":")[0] if ":" in g else "all", "region": g.split(":")[-1],
                    "n_mice": len(x), "n_sessions": int(x.n_sessions.sum()),
                    "L1_r2": L1, "L2_r2": L2,
                    "retained_share": L2 / L1 if L1 > 0 else np.nan,
                    "disappeared_share": 1 - L2 / L1 if L1 > 0 else np.nan,
                    "retained_share_median": np.median(ratio) if len(ratio) else np.nan,
                    "retained_median_ci_lo": lo, "retained_median_ci_hi": hi,
                    "n_mice_L1_pos": len(ratio)})
    cols = ["group", "level", "region", "n_mice", "n_sessions", "L1_r2", "L2_r2", "retained_share",
            "disappeared_share", "retained_share_median", "retained_median_ci_lo", "retained_median_ci_hi",
            "n_mice_L1_pos"]
    T = pd.DataFrame(out, columns=cols)
    order = {"all": 0, "cosmos": 1, "beryl": 2}
    return T.sort_values(["level", "L1_r2"], key=lambda s: s.map(order) if s.name == "level" else -s).reset_index(drop=True)


# --------------------------------------------------------------------------
# Synthetic data with a known answer

SYNTH_REGIONS = {"MOVE": (1.0, 0.0), "AROUSAL": (0.0, 1.0), "MIXED": (0.6, 0.6)}  # (movement, arousal) weight


def _slow(rng, T, sigma):
    x = gaussian_filter1d(rng.normal(size=T), sigma)
    return x / x.std()


def synthetic_sessions(n_sessions: int = 6, minutes: float = 40, bin_s: float = 0.2, units_per_region: int = 20,
                       regions: dict | None = None, seed: int = 0, pupil_noise: float = 0.5) -> list[dict]:
    """Sessions in which pupil = movement drive + independent arousal + noise.

    Units in each region fire as Poisson(exp(b + w_move * movement + w_arousal * arousal)),
    with the weights from `regions` (default SYNTH_REGIONS). So, by construction:
      MOVE     carries pupil information only through movement (should mostly disappear)
      AROUSAL  carries only the movement-independent part   (should mostly stay)
      MIXED    carries both
    Movement = running bouts (wheel_vel), face motion energy that follows them,
    and licks; pupil follows movement with a 1 s lag, as in mouse data.
    Each session is its own mouse (eid = subject).
    """
    regions = regions or SYNTH_REGIONS
    out = []
    for s in range(n_sessions):
        rng = np.random.default_rng(seed + s)
        T = int(minutes * 60 / bin_s)
        bouts = gaussian_filter1d((rng.random(T) < 0.004).astype(float), 15 / (bin_s / 0.2)) * 40
        wheel = bouts * (1 + 0.3 * rng.normal(size=T))
        me = gaussian_filter1d(bouts, 2) + 0.2 * np.abs(_slow(rng, T, 5))
        licks = rng.poisson(0.3 * bin_s * (1 + bouts), T) / bin_s
        move = (me - me.mean()) / me.std()
        arousal = _slow(rng, T, 10 / bin_s)                         # ~10 s timescale
        lag = int(round(1.0 / bin_s))
        pupil = np.roll(move, lag) + arousal + pupil_noise * rng.normal(size=T)
        counts, labels = [], []
        for name, (wm, wa) in regions.items():
            for _ in range(units_per_region):
                b = np.log(rng.uniform(2, 10) * bin_s)
                g = rng.uniform(0.15, 0.35)
                counts.append(rng.poisson(np.exp(b + g * (wm * move + wa * arousal))))
                labels.append(name)
        S = from_arrays(np.column_stack(counts), pupil, bin_s, regions=labels, coarse_regions=["SYNTH"] * len(labels),
                        movement={"wheel_vel": wheel, "motion_energy": me, "lick_rate": licks},
                        eid=f"synthetic_{s:02d}")
        out.append(S)
    return out
