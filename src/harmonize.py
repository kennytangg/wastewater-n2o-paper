"""One N2O rule for both periods: baseline (drift) correction, then a common detection floor.

Rationale (adapting Hansen et al. 2024, Water Pract. Technol., §2.3, which subtracts the median of the
n smallest values): dissolved N2O in an alternating process returns to ~0 every cycle, so the sensor
baseline can be estimated as the mean of the n smallest values in each batch (n = 3, batch = 4 days)
and subtracted. Applied to raw N2O (negatives kept) rather than clipping at 0, which would hide drift
(40% negative quality-masked 5-min readings; never-zero baseline from March 2024).
"""
import numpy as np
import pandas as pd

from . import config as C

BATCH = "4D"
N_SMALLEST = 3
DETECTION_FLOOR = 0.01  # mg N2O-N/L; sensor resolution is 0.005 (Hansen 2024 arXiv)


def baseline_correct(s: pd.Series) -> pd.Series:
    """Subtract the per-batch baseline (mean of the 3 smallest values in each 4-day batch)."""
    base = s.groupby(pd.Grouper(freq=BATCH)).transform(lambda b: b.nsmallest(N_SMALLEST).mean())
    return s - base


STUCK_MIN_STEPS = 6  # >= 30 min of an exactly constant reading
STUCK_LEVEL = 0.05  # only flag constant runs where N2O is "present" (flat zeros are physically normal)


def stuck_mask(raw: pd.Series, corrected: pd.Series) -> np.ndarray:
    """Exactly constant for >= 30 min while N2O is present: a stuck or saturated sensor.

    Mirrors the dataset paper's quality rule ("the value remains constant over a fixed period ->
    corrupted"), which Chen's 2018-19 file lacks. In 2018-19 these runs sit at the sensor ceiling
    (~2.19 mg/L) and would otherwise be read as a 'high-N2O' biological state.
    """
    same = raw.diff().eq(0)
    run_id = (~same).cumsum()
    run_len = raw.groupby(run_id).transform("size")
    exact = (run_len >= STUCK_MIN_STEPS) & (corrected > STUCK_LEVEL)
    # Ceiling saturation: near-constant (30-min range < 0.01) above the sensor's default 0-1.5 mg/L range.
    # Low-level plateaus are NOT flagged: slow, flat N2O is physically plausible during carry-over.
    rng = raw.rolling(STUCK_MIN_STEPS).max() - raw.rolling(STUCK_MIN_STEPS).min()
    flat = rng < 2 * 0.005
    in_flat = flat.copy()
    for k in range(1, STUCK_MIN_STEPS):
        in_flat |= flat.shift(-k, fill_value=False)
    ceiling = in_flat & (corrected >= SENSOR_DEFAULT_MAX)
    return (exact | ceiling).to_numpy()


SENSOR_DEFAULT_MAX = 1.5  # mg N2O-N/L, default Unisense range (Hansen et al. 2024 arXiv, §2.2.1)


def harmonise_n2o(df: pd.DataFrame) -> pd.DataFrame:
    """Per unit: baseline correction, common floor (values < floor -> 0), stuck-sensor runs -> NaN."""
    out = []
    for _, g in df.groupby(["period", "unit"], sort=False):
        g = g.sort_values("time").copy()
        s = pd.Series(g["N2O"].to_numpy(), index=pd.DatetimeIndex(g["time"]))
        corr = baseline_correct(s)
        g["N2O_uncorrected"] = g["N2O"]
        g["N2O"] = np.where(corr.to_numpy() < DETECTION_FLOOR, 0.0, corr.to_numpy())
        g["n2o_stuck"] = stuck_mask(g["N2O_uncorrected"].reset_index(drop=True),
                                    pd.Series(g["N2O"].to_numpy()))
        g.loc[g["n2o_stuck"], "N2O"] = np.nan
        out.append(g)
    return pd.concat(out).sort_index()
