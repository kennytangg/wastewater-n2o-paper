"""RQ2 sensitivity: refit the fractional logit without phases whose outcome is near 1 almost by construction.

Two groups are removed, alone and together:
  * episodes   - the anoxic phase overlaps a sustained high-N2O episode (> 0.3 mg N/L for >= 3 h);
  * late peaks - N2O peaks in the final 10 min of the phase (still rising when the phase ends).

Two further checks: refitting under other N2O detection floors, and describing the very long phases.
"""
import numpy as np
import pandas as pd

from . import cycles as CY
from . import harmonize as H
from . import rq2_cycles as R
from .rq1_hmm import MAX_GAP_MIN

EPISODE_THRESHOLD = 0.3  # mg N2O-N/L
EPISODE_MIN_HOURS = 3.0
LATE_PEAK_MIN = 10
STEP_MIN = 5
FLOORS = (0.0, 0.005, H.DETECTION_FLOOR, 0.02)  # mg N2O-N/L
LONG_PHASE_MIN = 90

UNITS = [("2022-24", "L3T1", "best"), ("2018-19", "L3C1", "inferred"), ("2018-19", "L3C2", "inferred")]


def episode_flags(df_unit: pd.DataFrame) -> pd.Series:
    """True for every 5-min step inside a sustained high-N2O episode, indexed by time."""
    g = df_unit.sort_values("time").reset_index(drop=True)
    high = g["N2O"] > EPISODE_THRESHOLD
    gap = g["time"].diff().dt.total_seconds().div(60).fillna(0) > MAX_GAP_MIN
    run_id = ((high != high.shift(1)) | gap).cumsum()
    run_steps = high.groupby(run_id).transform("size")
    in_episode = high & (run_steps * STEP_MIN >= EPISODE_MIN_HOURS * 60)
    return pd.Series(in_episode.to_numpy(), index=pd.DatetimeIndex(g["time"]))


def flag_phases(cycles: pd.DataFrame, df_unit: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the anoxic-phase records with `in_episode` and `late_peak` columns."""
    flags = episode_flags(df_unit)
    n2o = df_unit.set_index("time")["N2O"].sort_index()
    in_episode, late_peak = [], []
    for start, duration in zip(cycles["start"], cycles["ax_duration_min"]):
        last = start + pd.Timedelta(minutes=duration - STEP_MIN)
        in_episode.append(bool(flags.loc[start:last].any()))
        late_peak.append(n2o.loc[start:last].idxmax() > last - pd.Timedelta(minutes=LATE_PEAK_MIN))
    return cycles.assign(in_episode=in_episode, late_peak=late_peak)


def run(cycles: pd.DataFrame, data: pd.DataFrame):
    """Return (odds ratios per SD for each removal, size and median outcome of each removed group)."""
    odds, groups = [], []
    for period, unit, label in UNITS:
        c = flag_phases(R.analysis_set(cycles, period, unit, label), data[data["unit"] == unit])
        removals = {
            "none": np.zeros(len(c), dtype=bool),
            "episodes": c["in_episode"].to_numpy(),
            "late peaks": c["late_peak"].to_numpy(),
            "both": (c["in_episode"] | c["late_peak"]).to_numpy(),
        }
        for name, drop in removals.items():
            kept = c[~drop]
            res = R.fit(kept)
            tab = R.odds_table(res, len(kept), kept["date"].nunique(), f"{period} {unit}")
            odds.append(tab.assign(unit=unit, removed=name,
                                   predictor=tab["predictor"].map(R.PREDICTORS)))
            if name != "none":
                groups.append({"unit": unit, "group": name, "n_removed": int(drop.sum()),
                               "share_removed": float(drop.mean()),
                               "median_unreduced_removed": float(c.loc[drop, "unreduced_frac"].median()),
                               "median_unreduced_kept": float(c.loc[~drop, "unreduced_frac"].median())})
    return pd.concat(odds, ignore_index=True), pd.DataFrame(groups)


def _with_floor(df_unit: pd.DataFrame, floor: float) -> pd.DataFrame:
    """Copy of one unit's series with N2O re-derived from the uncorrected signal under another floor."""
    g = df_unit.sort_values("time")
    raw = pd.Series(g["N2O_uncorrected"].to_numpy(), index=pd.DatetimeIndex(g["time"]))
    corrected = H.baseline_correct(raw).to_numpy()
    return g.assign(N2O=np.where(corrected < floor, 0.0, corrected))


def floor_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    """Odds ratios per SD when the cycle records are rebuilt under each detection floor."""
    tabs = []
    for period, unit, label in UNITS:
        for floor in FLOORS:
            series = _with_floor(data[data["unit"] == unit], floor)
            col = "aerated_best" if label == "best" else "aerated_inferred"
            cyc = CY.anoxic_cycles(CY.phase_runs(series, col)).assign(label=label)
            c = R.analysis_set(cyc, period, unit, label)
            tab = R.odds_table(R.fit(c), len(c), c["date"].nunique(), f"{period} {unit}")
            tabs.append(tab.assign(unit=unit, floor=floor, predictor=tab["predictor"].map(R.PREDICTORS)))
    return pd.concat(tabs, ignore_index=True)


def long_phases(cycles: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Compare phases longer than LONG_PHASE_MIN with the rest: overlap with removed groups, peak, outcome."""
    rows = []
    for period, unit, label in UNITS:
        c = flag_phases(R.analysis_set(cycles, period, unit, label), data[data["unit"] == unit])
        is_long = c["ax_duration_min"] > LONG_PHASE_MIN
        for name, g in (("long", c[is_long]), ("rest", c[~is_long])):
            rows.append({"unit": unit, "group": name, "n": len(g), "days": g["date"].nunique(),
                         "share_episode_or_late_peak": float((g["in_episode"] | g["late_peak"]).mean()),
                         "median_peak": float(g["ax_N2O_max"].median()),
                         "median_unreduced": float(g["unreduced_frac"].median())})
    return pd.DataFrame(rows)
