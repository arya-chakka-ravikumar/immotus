# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
"""Movement-removal benchmark: per region, how much apparent pupil coding
disappears after movement is removed.

Two parts:
  exploration  IBL Brain-Wide Map exploration sessions only (refuses any other set)
  synthetic    simulated sessions with a known answer

Usage (from the package folder):
  python benchmarks/run_benchmark.py exploration <session_split.csv> <binned_dir> <LOCKED_CONFIG_L2.json> <out_dir> [reference_dir]
  python benchmarks/run_benchmark.py synthetic <out_dir>

reference_dir: optional folder of per-session CSVs from the research pipeline
(same settings); every number is compared and the largest difference saved.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from immotus.benchmark import region_table, run_sessions, synthetic_sessions
from immotus.movement import L2Config

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def locked_config(path):
    c = {k: (tuple(v) if isinstance(v, list) else v) for k, v in json.load(open(path)).items()
         if not k.startswith("_") and k != "variants"}
    return L2Config(**c)


def plot_regions(T, out, title, min_mice=3):
    R = T[(T.level == "beryl") & (T.n_mice >= min_mice)].sort_values("L1_r2", ascending=True)
    if R.empty:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 0.22 * len(R) + 1.2), sharey=True, constrained_layout=True)
    y = np.arange(len(R))
    ax[0].hlines(y, R.L2_r2, R.L1_r2, color="0.75", lw=1)
    ax[0].scatter(R.L1_r2, y, s=14, color="#4C72B0", label="before movement removal (L1)", zorder=3)
    ax[0].scatter(R.L2_r2, y, s=14, color="#DD8452", label="after movement removal (L2)", zorder=3)
    ax[0].set_yticks(y); ax[0].set_yticklabels(R.region); ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set_xlabel("held-out R² (mean over mice)"); ax[0].legend(frameon=False, loc="lower right", fontsize=7)
    ax[1].errorbar(R.retained_share_median, y,
                   xerr=[R.retained_share_median - R.retained_median_ci_lo, R.retained_median_ci_hi - R.retained_share_median],
                   fmt="o", ms=3, color="0.3", elinewidth=0.8)
    ax[1].axvline(0, color="k", lw=0.5); ax[1].axvline(1, color="k", lw=0.5, ls=":")
    ax[1].set_xlabel("retained share, median over mice (95% CI)")
    fig.suptitle(title, fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def compare(rows, ref_dir, out):
    ref = pd.concat([pd.read_csv(f) for f in Path(ref_dir).glob("*.csv")], ignore_index=True)
    key = ["eid", "group"]
    m = rows.merge(ref, on=key, suffixes=("", "_ref"))
    num = [c for c in rows.columns if c not in key and not c.startswith("cfg_") and c + "_ref" in m
           and pd.api.types.is_numeric_dtype(rows[c])]
    diff = {c: float(np.nanmax(np.abs(m[c].to_numpy(float) - m[c + "_ref"].to_numpy(float)))) for c in num}
    res = {"rows_package": len(rows), "rows_reference": len(ref), "rows_matched": len(m), "max_abs_diff": diff}
    json.dump(res, open(out, "w"), indent=1)
    return res


def exploration(split_csv, binned, cfg_json, out, ref_dir=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(split_csv)
    eids = split.loc[split["set"] == "exploration", "eid"].tolist()
    paths = [Path(binned) / f"{e}.npz" for e in eids]
    # hard guard: never touch a confirmation session before the preregistration
    conf = set(split.loc[split["set"] != "exploration", "eid"])
    assert not conf & {p.stem for p in paths}, "confirmation session in the benchmark"
    missing = [p for p in paths if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} exploration sessions not found in {binned}")
    cfg = locked_config(cfg_json)
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
              open(out / "config_used.json", "w"), indent=1)
    rows = run_sessions(paths, cfg, out / "sessions")
    rows.to_csv(out / "session_rows.csv", index=False)
    T = region_table(rows, split)
    T.to_csv(out / "region_benchmark.csv", index=False)
    plot_regions(T, out / "fig_benchmark_exploration",
                 f"Exploration set: {rows.eid.nunique()} sessions, {split.set_index('eid').loc[rows.eid.unique(), 'subject'].nunique()} mice; Beryl regions with >= 3 mice")
    if ref_dir:
        print(json.dumps(compare(rows, ref_dir, out / "reproduction_check.json"), indent=1))
    print(T.round(3).to_string())


def synthetic(out, n_sessions=8):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg = L2Config(epoch="all", n_match=0, n_shifts=100)
    import immotus.movement as mv
    rows = pd.concat([mv.run_session(S, cfg) for S in synthetic_sessions(n_sessions)], ignore_index=True)
    rows.to_csv(out / "synthetic_session_rows.csv", index=False)
    T = region_table(rows)
    T.to_csv(out / "synthetic_region_benchmark.csv", index=False)
    plot_regions(T, out / "fig_benchmark_synthetic", f"Synthetic: {n_sessions} sessions, regions built as movement-only / arousal-only / mixed")
    print(T.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "exploration":
        exploration(*sys.argv[2:7])
    elif sys.argv[1] == "synthetic":
        synthetic(sys.argv[2])
    else:
        sys.exit(__doc__)
