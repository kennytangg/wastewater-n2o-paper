"""Infer aerated / non-aerated phase from DO, NH4, NO3 trends.

Trained on 2022-23 (true PROCESSPHASE known), validated on held-out 2024, then applied to 2018-19
(which has no phase label). Features use only variables that exist in both periods.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C

LAGS = (1, 3, 6)  # 5, 15, 30 min


def features(unit_df: pd.DataFrame) -> pd.DataFrame:
    """Per-unit feature matrix (must be one continuous unit, sorted by time)."""
    f = pd.DataFrame(index=unit_df.index)
    for c in ("DO", "NH4", "NO3"):
        s = unit_df[c].rolling(3, center=True, min_periods=1).median()
        f[c] = s
        for k in LAGS:
            f[f"back_{c}_{k}"] = s.diff(k)          # trend into this point
            f[f"fwd_{c}_{k}"] = s.shift(-k) - s     # trend after this point (offline decoding)
    return f.fillna(0.0)


def _xy(df: pd.DataFrame):
    parts = [features(g.sort_values("time")) for _, g in df.groupby("unit", sort=False)]
    X = pd.concat(parts).loc[df.index]
    return X, df["aerated_true"]


def train_and_validate(d2022: pd.DataFrame):
    """Fit on 2022-23, report accuracy on 2024 (held out) vs a DO-threshold baseline."""
    d = d2022[~d2022["abnormal"] & d2022["aerated_true"].notna()]
    X, y = _xy(d)
    train = d["time"] < pd.Timestamp("2024-01-01", tz="UTC")
    model = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X[train], y[train])
    pred = smooth_runs(pd.Series(model.predict(X[~train]), index=X.index[~train]), d.loc[~train, "time"])
    yt = y[~train]

    # Simple DO-threshold baseline fitted on 2022-23, smoothed identically on held-out 2024.
    grid = np.linspace(0.10, 1.50, 141)
    do_tr, yt_tr = d.loc[train, "DO"].to_numpy(), y[train].to_numpy()
    best_t = float(max(grid, key=lambda t: ((do_tr >= t) == yt_tr).mean()))
    base_raw = pd.Series((d.loc[~train, "DO"] >= best_t).astype(int), index=X.index[~train])
    base = smooth_runs(base_raw, d.loc[~train, "time"])

    metrics = {
        "n_test": int((~train).sum()),
        "accuracy": float((pred == yt).mean()),
        "recall_aerated": float(pred[yt == 1].mean()),
        "recall_nonaerated": float(1 - pred[yt == 0].mean()),
        "baseline_do_threshold": best_t,
        "baseline_accuracy": float((base == yt).mean()),
        "baseline_recall_aerated": float(base[yt == 1].mean()),
        "baseline_recall_nonaerated": float(1 - base[yt == 0].mean()),
    }
    return model, metrics


def predict(model, df: pd.DataFrame) -> pd.Series:
    """Predicted aerated flag (0/1) with short runs merged, per unit."""
    out = []
    for _, g in df.groupby("unit", sort=False):
        g = g.sort_values("time")
        p = pd.Series(model.predict(features(g)), index=g.index)
        out.append(smooth_runs(p, g["time"]))
    return pd.concat(out).loc[df.index]


def smooth_runs(flag: pd.Series, time: pd.Series, min_run_min: int = C.MIN_RUN_MIN) -> pd.Series:
    """Merge runs shorter than min_run_min into the preceding run (removes edge flicker)."""
    v = flag.to_numpy().astype(int).copy()
    step = pd.Series(time.to_numpy()).diff().dt.total_seconds().median() / 60
    min_len = max(1, int(round(min_run_min / step)))
    start = 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[start]:
            if i - start < min_len and start > 0:
                v[start:i] = v[start - 1]
            start = i
    return pd.Series(v, index=flag.index)
