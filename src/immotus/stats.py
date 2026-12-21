# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
# Moved from awake/stats.py; code unchanged.
"""Mouse-level statistics for decoding scores.

Rule: the mouse is the unit. Sessions from one mouse are not independent, and
neither are regions within one session. So for each group (region) we:
  1. average the session scores within each mouse  -> one number per mouse
  2. test across mice whether that number is above 0
       - one-sample t-test (main) and Wilcoxon signed-rank (check)
       - effect size: Cohen's d = mean / SD across mice
       - 95% bootstrap CI of the mean, resampling mice
  3. correct the p-values across regions with Benjamini-Hochberg FDR
Region-eligibility rule (Arya's choice, default from the plan): at least
`min_sessions` sessions with at least `min_units` units in the region.

The quantity tested is `excess_r2` = R^2 minus the mean R^2 of the
time-shifted null, so 0 means "no better than chance alignment".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bh_fdr(p):
    p = np.asarray(p, float); n = np.isfinite(p).sum()
    q = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    ranked = p[order] * n / np.arange(1, n + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return q


def boot_ci(x, n=5000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, 100 * alpha / 2), np.percentile(m, 100 * (1 - alpha / 2))


def mouse_level(df: pd.DataFrame, split: pd.DataFrame, value="excess_r2",
                min_sessions=5, min_units=10, strict_only=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_mouse table, per_group summary table)."""
    d = df.merge(split[["eid", "subject", "strict"]], on="eid", how="left")
    if strict_only:
        d = d[d["strict"].astype(bool)]
    d = d[(d.n_units >= min_units) & d[value].notna()]
    n_sess = d.groupby("group").eid.nunique()
    keep = n_sess[(n_sess >= min_sessions) | (n_sess.index == "ALL")].index
    d = d[d.group.isin(keep)]
    pm = d.groupby(["group", "subject"]).agg(value=(value, "mean"), r2=("r2", "mean"),
                                             n_sessions=("eid", "nunique"),
                                             n_units=("n_units", "mean")).reset_index()
    rows = []
    for g, x in pm.groupby("group"):
        v = x["value"].to_numpy()
        t = stats.ttest_1samp(v, 0.0) if len(v) > 1 else None
        w = stats.wilcoxon(v) if len(v) > 5 and np.any(v != 0) else None
        lo, hi = boot_ci(v)
        rows.append({"group": g, "level": g.split(":")[0] if ":" in g else "all",
                     "region": g.split(":")[-1], "n_mice": len(v),
                     "n_sessions": int(n_sess.get(g, 0)), "mean": v.mean(),
                     "median": np.median(v), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "ci_lo": lo, "ci_hi": hi,
                     "cohen_d": v.mean() / v.std(ddof=1) if len(v) > 1 and v.std() > 0 else np.nan,
                     "t": t.statistic if t else np.nan, "df": len(v) - 1,
                     "p_t": t.pvalue if t else np.nan,
                     "p_wilcoxon": w.pvalue if w else np.nan,
                     "frac_mice_pos": (v > 0).mean(),
                     "mean_raw_r2": x["r2"].mean()})
    S = pd.DataFrame(rows)
    for lvl in S.level.unique():
        m = S.level == lvl
        S.loc[m, "q_t"] = bh_fdr(S.loc[m, "p_t"].to_numpy())
    return pm, S.sort_values(["level", "mean"], ascending=[True, False])
