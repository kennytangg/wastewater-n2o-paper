"""RQ2: which end-of-anoxic-phase conditions are associated with N2O being left unreduced?

Unit of analysis: one anoxic phase (between two aerated phases), only where N2O was present (peak >= 0.05).
Outcome: unreduced_frac = N2O at phase end / N2O peak in the phase (0 = fully reduced, 1 = nothing reduced).
Model: fractional logit (binomial GLM, logit link; Papke & Wooldridge style), SEs clustered by day.
Coefficients are reported as odds ratios per 1 SD of each predictor. Associations, not causal effects.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

PREDICTORS = {
    "ax_duration_min": "Anoxic phase length",
    "ax_NO3_end": "NO3 left at end of anoxic phase",
    "ax_DO_early": "Residual DO 5-15 min into anoxic phase",
    "ax_TEMP": "Water temperature",
    "ax_N2O_max": "N2O peak in the phase (load to reduce)",
}


def analysis_set(cyc: pd.DataFrame, period: str, unit: str, label: str = "best") -> pd.DataFrame:
    sel = (cyc.label == label) & (cyc.period == period) & (cyc.unit == unit) & ~cyc.abnormal & cyc.n2o_present
    return cyc.loc[sel].dropna(subset=list(PREDICTORS) + ["unreduced_frac"]).copy()


def fit(c: pd.DataFrame, predictors=None):
    predictors = list(predictors or PREDICTORS)
    X = c[predictors].copy()
    if "ax_N2O_max" in X:
        X["ax_N2O_max"] = np.log(X["ax_N2O_max"])  # heavy right tail (sensor spikes up to 12 mg/L)
    X = X.clip(X.quantile(0.01), X.quantile(0.99), axis=1)  # winsorise 1st/99th percentile
    X = (X - X.mean()) / X.std()
    X = sm.add_constant(X)
    groups = pd.factorize(c["date"])[0]
    model = sm.GLM(c["unreduced_frac"], X, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def odds_table(res, n_cycles: int, n_days: int, tag: str) -> pd.DataFrame:
    ci = res.conf_int().drop(index="const")
    params = res.params.drop("const")
    return pd.DataFrame({
        "model": tag, "predictor": params.index,
        "OR_per_SD": np.exp(params).values,
        "CI_low": np.exp(ci[0]).values, "CI_high": np.exp(ci[1]).values,
        "p_day_clustered": res.pvalues.drop("const").values,
        "n_cycles": n_cycles, "n_days": n_days,
    })


def run_all(cyc: pd.DataFrame) -> pd.DataFrame:
    """Main fits for every Line-3 unit plus sensitivity variants."""
    specs = [
        ("2022-24", "L3T1", "best", None, "main"),
        ("2022-24", "L3T1", "inferred", None, "inferred-phase (2022 check)"),
        ("2022-24", "L3T1", "best", [p if p != "ax_DO_early" else "ax_DO_start" for p in PREDICTORS], "DO at switch"),
        ("2018-19", "L3C1", "inferred", None, "replication"),
        ("2018-19", "L3C2", "inferred", None, "replication"),
    ]
    tabs = []
    for period, unit, label, preds, kind in specs:
        c = analysis_set(cyc, period, unit, label)
        if preds:
            c = c.dropna(subset=preds)
        res = fit(c, preds)
        tabs.append(odds_table(res, len(c), c["date"].nunique(), f"{period} {unit} [{kind}]"))
    out = pd.concat(tabs, ignore_index=True)
    labels = {**PREDICTORS, "ax_DO_start": "Residual DO 0-10 min into anoxic phase"}
    out["predictor"] = out["predictor"].map(labels)
    return out


def model_diagnostics(cyc: pd.DataFrame):
    """Nested comparator fit (Efron R2, McFadden pseudo-R2, MAE), zero/one shares, and predictor SDs."""
    units = [("2022-24", "L3T1", "best"), ("2018-19", "L3C1", "inferred"), ("2018-19", "L3C2", "inferred")]
    comparators = [
        ("peak_only", ["ax_N2O_max"]),
        ("peak_length", ["ax_N2O_max", "ax_duration_min"]),
        ("peak_length_no3", ["ax_N2O_max", "ax_duration_min", "ax_NO3_end"]),
        ("peak_length_no3_do", ["ax_N2O_max", "ax_duration_min", "ax_NO3_end", "ax_DO_early"]),
        ("peak_length_no3_temp", ["ax_N2O_max", "ax_duration_min", "ax_NO3_end", "ax_TEMP"]),
        ("full", list(PREDICTORS)),
    ]
    comp_rows, sd_rows = [], []
    for period, unit, label in units:
        c = analysis_set(cyc, period, unit, label)
        y = c["unreduced_frac"].to_numpy()
        p0, p1 = float((y == 0).mean()), float((y == 1).mean())
        for cname, preds in comparators:
            res = fit(c, preds)
            pred = res.predict()
            efron = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
            mcf = float(1 - res.llf / res.llnull)
            mae = float(np.mean(np.abs(y - pred)))
            comp_rows.append({
                "period": period, "unit": unit, "model": cname, "n_cycles": len(c),
                "exact_zero_share": p0, "exact_one_share": p1,
                "efron_r2": efron, "mcfadden_pseudo_r2": mcf, "mae": mae,
            })

        X_phys = c[list(PREDICTORS)].copy()
        X_phys["ax_N2O_max"] = np.log(X_phys["ax_N2O_max"])
        X_phys = X_phys.clip(X_phys.quantile(0.01), X_phys.quantile(0.99), axis=1)
        groups = pd.factorize(c["date"])[0]
        res_phys = sm.GLM(c["unreduced_frac"], sm.add_constant(X_phys), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups}
        )
        ci_phys = res_phys.conf_int().drop(index="const")
        for col, lbl in PREDICTORS.items():
            sd_rows.append({
                "period": period, "unit": unit, "predictor": lbl,
                "mean_winsorised": float(X_phys[col].mean()),
                "sd_winsorised": float(X_phys[col].std()),
                "or_per_unit": float(np.exp(res_phys.params[col])),
                "or_unit_ci_low": float(np.exp(ci_phys.loc[col, 0])),
                "or_unit_ci_high": float(np.exp(ci_phys.loc[col, 1])),
            })
    return pd.DataFrame(comp_rows), pd.DataFrame(sd_rows)
