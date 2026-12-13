"""Load the two Avedøre periods into one harmonised long format (5-min, same variable names).

Output columns: time (UTC), period, unit, DO, NH4, NO3, N2O, TEMP, aerated_true (0/1/NaN), abnormal (bool).
"""
import numpy as np
import pandas as pd

from . import config as C


RAW_PREFIX = "BIOLOGY.LINE 3 TANK 1."
RAW_SIGNALS = {"O2": "DO", "NH4": "NH4", "NO3": "NO3", "N2O": "N2O", "TEMPERATURE": "TEMP",
               "PROCESSPHASE": "processphase"}
WINDOW_START_2022 = "2022-09-12 10:14:00"  # first time all Tank 1 chemical sensors report (commissioning)
CLIP_AT_ZERO = ["DO", "NH4", "NO3"]  # small negatives are sensor offset; N2O is baseline-corrected instead


def load_2022() -> pd.DataFrame:
    """Avedøre Line 3 Tank 1 from the Mendeley v4 file (data/aved_raw.csv), 2022-09 .. 2024-06, on the 5-min grid.

    The file is 1-min: chemical sensors log on odd minutes, SCADA/phase signals on even minutes. Readings flagged
    bad (quality == 1) are removed; each signal is then averaged straight into 5-min bins (phase: the mode).
    N2O is kept raw, negatives included; it is baseline-corrected later (harmonize.harmonise_n2o).
    """
    cols = ["time"] + [f"{RAW_PREFIX}{s} {k}" for s in RAW_SIGNALS for k in ("value", "quality")]
    raw = pd.read_csv(C.AVED_RAW, usecols=cols)
    for s in RAW_SIGNALS:
        v, q = f"{RAW_PREFIX}{s} value", f"{RAW_PREFIX}{s} quality"
        raw.loc[raw[q] == 1, v] = np.nan
    raw = raw.rename(columns={f"{RAW_PREFIX}{s} value": n for s, n in RAW_SIGNALS.items()})
    raw = raw.set_index(pd.to_datetime(raw["time"], utc=True)).sort_index()
    raw = raw.loc[pd.Timestamp(WINDOW_START_2022, tz="UTC"):]
    raw[CLIP_AT_ZERO] = raw[CLIP_AT_ZERO].clip(lower=0)

    num = raw[C.COMMON_VARS].resample(C.RESOLUTION).mean()
    phase = raw["processphase"].resample(C.RESOLUTION).agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan
    )
    out = num.assign(processphase=phase)
    out["aerated_true"] = np.where(out["processphase"].isna(), np.nan, (out["processphase"] == 2).astype(float))
    out["abnormal"] = _flag_periods(out.index, C.ABNORMAL_2022)
    out = out.rename_axis("time").reset_index().assign(period="2022-24", unit="L3T1")
    return out.dropna(subset=["DO", "NH4", "NO3", "N2O"])


def load_chen(sheets=None) -> pd.DataFrame:
    """Chen et al. 2019 Avedøre data (DTU AMACONOE Data 1), already 5-min averages."""
    sheets = sheets or list(C.CHEN_SHEETS)
    frames = []
    for sheet in sheets:
        df = pd.read_excel(C.CHEN_XLSX, sheet_name=sheet)
        tcol = df.columns[0]
        t = pd.to_datetime(
            df[tcol].astype(str).str.replace(".000", "", regex=False).str.strip(),
            format="%m/%d/%Y %I:%M:%S %p",
        )
        # Clock basis is undocumented. No duplicated hour at the Oct-2018 DST change, and diurnal temperature
        # timing matches 2022-24 UTC within 0-3 h. Treated as UTC; this only affects which date a cycle near
        # midnight is assigned to (day clustering), not cycle-level features. Stated as a limitation.
        t = t.dt.tz_localize("UTC")
        d = df.rename(columns=C.CHEN_COLS)[C.COMMON_VARS + ["N2O_EMIS"]].apply(pd.to_numeric, errors="coerce")
        d = d.assign(time=t, period="2018-19", unit=C.CHEN_SHEETS[sheet], aerated_true=np.nan,
                     processphase=np.nan, abnormal=False)
        d["DO"] = d["DO"].clip(lower=0)  # small negative DO = sensor offset
        frames.append(d.dropna(subset=["time", "DO", "NH4", "NO3", "N2O"]))
    return pd.concat(frames, ignore_index=True)


def _flag_periods(index: pd.DatetimeIndex, periods) -> np.ndarray:
    flag = np.zeros(len(index), dtype=bool)
    for start, end in periods:
        flag |= (index >= pd.Timestamp(start, tz="UTC")) & (index < pd.Timestamp(end, tz="UTC"))
    return flag
