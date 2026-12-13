"""Segment the 5-min series into phase runs and build anoxic-centred cycle records.

A "cycle" (Chen 2019 definition) = an aerated run followed by a non-aerated run.
For Angle A each record describes: the preceding aeration end state, the non-aerated (anoxic) run,
and the start of the next aeration (where carried-over N2O is stripped).
"""
import numpy as np
import pandas as pd

from . import config as C

MAX_GAP_MIN = 15  # a data gap longer than this breaks a run


def phase_runs(df: pd.DataFrame, phase_col: str) -> pd.DataFrame:
    """One row per contiguous run of the same phase within a unit."""
    rows = []
    for (period, unit), g in df.sort_values("time").groupby(["period", "unit"], sort=False):
        g = g.dropna(subset=[phase_col])
        gap = g["time"].diff().dt.total_seconds().div(60).fillna(0) > MAX_GAP_MIN
        new = (g[phase_col].diff().fillna(0) != 0) | gap
        for rid, r in g.groupby(new.cumsum()):
            rows.append(_summarise(r, period, unit, phase_col))
    runs = pd.DataFrame(rows)
    runs["gap_before"] = _gap_before(runs)
    return runs


def _summarise(r: pd.DataFrame, period: str, unit: str, phase_col: str) -> dict:
    n_edge = max(1, C.EDGE_WIN_MIN // 5)
    head, tail = r.iloc[:n_edge], r.iloc[-n_edge:]
    dur = (r["time"].iloc[-1] - r["time"].iloc[0]).total_seconds() / 60 + 5
    return {
        "period": period, "unit": unit, "aerated": int(r[phase_col].iloc[0]),
        "start": r["time"].iloc[0], "end": r["time"].iloc[-1], "duration_min": dur, "n": len(r),
        "abnormal": bool(r["abnormal"].any()), "TEMP": r["TEMP"].mean(),
        "DO_start": head["DO"].mean(), "DO_mean": r["DO"].mean(),
        # DO 5-15 min after the switch: robust to +/-1 sample error in an inferred phase edge.
        "DO_early": r["DO"].iloc[1:4].mean() if len(r) > 3 else np.nan,
        "NO3_start": head["NO3"].mean(), "NO3_end": tail["NO3"].mean(),
        "NH4_start": head["NH4"].mean(), "NH4_end": tail["NH4"].mean(), "NH4_max": r["NH4"].max(),
        "N2O_start": head["N2O"].mean(), "N2O_end": tail["N2O"].mean(),
        "N2O_max": r["N2O"].max(), "N2O_mean": r["N2O"].mean(),
        "N2O_auc": r["N2O"].sum() * 5,  # mg-N/L * min
    }


def _gap_before(runs: pd.DataFrame) -> np.ndarray:
    prev_end = runs.groupby(["period", "unit"])["end"].shift(1)
    gap = (runs["start"] - prev_end).dt.total_seconds().div(60)
    return (gap.isna() | (gap > MAX_GAP_MIN)).to_numpy()


def anoxic_cycles(runs: pd.DataFrame) -> pd.DataFrame:
    """Records: preceding aeration (pre_*) -> anoxic run (ax_*) -> next aeration (nx_*)."""
    out = []
    for _, g in runs.groupby(["period", "unit"], sort=False):
        g = g.reset_index(drop=True)
        for i in range(1, len(g) - 1):
            pre, ax, nx = g.loc[i - 1], g.loc[i], g.loc[i + 1]
            if ax["aerated"] != 0 or pre["aerated"] != 1 or nx["aerated"] != 1:
                continue
            if ax["gap_before"] or nx["gap_before"]:
                continue
            rec = {"period": ax["period"], "unit": ax["unit"], "start": ax["start"],
                   "date": ax["start"].tz_convert("UTC").date(),
                   "abnormal": bool(pre["abnormal"] or ax["abnormal"] or nx["abnormal"])}
            rec.update({f"pre_{k}": pre[k] for k in ("duration_min", "NH4_max", "NO3_end", "N2O_mean", "DO_mean")})
            rec.update({f"ax_{k}": ax[k] for k in ("duration_min", "TEMP", "DO_start", "DO_early", "NO3_start",
                                                   "NO3_end", "NH4_start", "N2O_start", "N2O_end", "N2O_max",
                                                   "N2O_auc")})
            rec.update({f"nx_{k}": nx[k] for k in ("N2O_start", "N2O_max", "N2O_mean", "duration_min")})
            out.append(rec)
    cyc = pd.DataFrame(out)
    cyc["month"] = pd.to_datetime(cyc["start"]).dt.month
    # RQ2 outcome: share of the anoxic-phase N2O peak still present at the end of the phase
    # (1 = nothing reduced, 0 = fully reduced). Defined only when N2O was actually present.
    present = cyc["ax_N2O_max"] >= N2O_PRESENT
    cyc["n2o_present"] = present
    cyc["unreduced_frac"] = np.where(present, (cyc["ax_N2O_end"] / cyc["ax_N2O_max"]).clip(0, 1), np.nan)
    return cyc


N2O_PRESENT = 0.05  # mg N2O-N/L: anoxic phases with a peak below this have nothing meaningful to reduce
