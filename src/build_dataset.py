"""Step 1-2: harmonise both Avedøre periods, infer phase for 2018-19, segment cycles.

Run:  .venv/bin/python -m src.build_dataset
Writes data/processed/{harmonized_5min,phase_runs,cycles}.parquet and phase_validation.json.
"""
import json

import pandas as pd

from . import config as C
from . import cycles, harmonize, load, phase


def main() -> None:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)

    d22 = load.load_2022()
    d18 = load.load_chen()
    print(f"2022-24 rows: {len(d22):,}   2018-19 rows: {len(d18):,}")
    both = harmonize.harmonise_n2o(pd.concat([d22, d18], ignore_index=True))
    for (p, u), g in both.groupby(["period", "unit"]):
        print(f"  N2O {p} {u}: zero share before={(g.N2O_uncorrected <= 0).mean():.3f} "
              f"after={(g.N2O == 0).mean():.3f}  mean before={g.N2O_uncorrected.mean():.3f} after={g.N2O.mean():.3f}  "
              f"stuck-sensor rows removed={g.n2o_stuck.sum()} ({g.n2o_stuck.mean():.2%})")
    both = both[~both["n2o_stuck"]]  # removed rows act as data gaps (cycles across them are excluded)
    d22, d18 = both[both.period == "2022-24"], both[both.period == "2018-19"]

    model, metrics = phase.train_and_validate(d22)
    print("phase classifier, held-out 2024:", {k: round(v, 3) for k, v in metrics.items()})

    df = pd.concat([d22, d18], ignore_index=True)
    df["aerated_inferred"] = phase.predict(model, df)
    # For 2022-24 the true label is used in Angle A; the inferred label is used for like-for-like Angle D.
    df["aerated_best"] = df["aerated_true"].fillna(df["aerated_inferred"])
    agree = df.loc[df.period == "2022-24"].eval("aerated_true == aerated_inferred").mean()
    print(f"inferred vs true agreement over all 2022-24: {agree:.3f}")

    df.to_parquet(C.PROCESSED / "harmonized_5min.parquet")

    runs_true = cycles.phase_runs(df, "aerated_best").assign(label="best")
    runs_inf = cycles.phase_runs(df, "aerated_inferred").assign(label="inferred")
    runs = pd.concat([runs_true, runs_inf], ignore_index=True)
    runs.to_parquet(C.PROCESSED / "phase_runs.parquet")

    cyc = pd.concat([
        cycles.anoxic_cycles(runs_true).assign(label="best"),
        cycles.anoxic_cycles(runs_inf).assign(label="inferred"),
    ], ignore_index=True)
    cyc.to_parquet(C.PROCESSED / "cycles.parquet")

    with open(C.PROCESSED / "phase_validation.json", "w") as fh:
        json.dump({**metrics, "agreement_all_2022": float(agree)}, fh, indent=2)
    print(cyc.groupby(["label", "period", "unit"]).size().rename("n_cycles").to_string())


if __name__ == "__main__":
    main()
