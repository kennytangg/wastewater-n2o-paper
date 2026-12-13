# Unreduced N₂O in an alternating aerated/anoxic activated-sludge reactor

Final project for SCIE6062001 Computational Biology (BINUS University, Odd Semester 2026/2027) by Kenny Tang. The deliverables are a 4 to 6 page IEEE conference paper and this reproducible codebase.

## Research question

In an alternating aerated/anoxic activated-sludge reactor (Avedøre WWTP, Line 3), what governs whether dissolved N₂O is reduced within the anoxic phase or left over, and so carried into the next aeration where it is stripped to the air?

* RQ1: What recurring N₂O turnover states exist (hidden Markov model), and how do they map onto aeration phase and season?
* RQ2: Which conditions in an anoxic phase are associated with N₂O being left unreduced at its end?

Both questions are repeated on data from the same line four years earlier (Chen et al. 2019, covering 2018-19). Sustained high-N₂O episodes occur in both periods, but the highest-likelihood fit of the 4-state HMM gives them their own state only in 2022-24.

## Data

| File | Source |
|---|---|
| `data/aved_raw.csv` | Avedøre 2022-24, 1-min SCADA data with quality flags. Mendeley Data `xmbxhscgpr` v4 (Hansen et al. 2024). |
| `data/external/dtu_amaconoe_chen2019/Data1.xlsx` | Avedøre 2018-19, 5-min data from Chen et al. 2019. DTU Data, doi:10.11583/DTU.12281033 (CC BY 4.0). |

This repository includes the DTU file, unmodified. The Mendeley file is **not** included because, at 246 MB, it is over GitHub's 100 MB file limit. Download it from <https://data.mendeley.com/datasets/xmbxhscgpr/4> (doi:10.17632/xmbxhscgpr.4) and save it as `data/aved_raw.csv`. To check you have the right file:

```bash
sha256sum data/aved_raw.csv
# b57bc042a394d84da9fc9620aae5b90f029885dbafa14d3ce6ed437a0b005a2e
```

The code creates `data/processed/`.

The authors of both datasets license them under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

* L. D. Hansen, A. Rani, D. Ortiz-Arroyo, P. Durdevic, *Time Series Dataset for Modeling and Forecasting of N2O in Wastewater Treatment*, Mendeley Data, v4.
* X. Chen, *The AMACONOE Database (full-scale nitrous oxide emission data)*, DTU Data.

## How to run

You need Python 3.12 (`hmmlearn` does not build on Python 3.15). From the project root:

```bash
uv sync                      # recommended (uses Python 3.12); or pip install -r requirements.txt
```

Then run the notebooks in order (Jupyter, or `jupyter nbconvert --to notebook --execute --inplace <file>`):

| Notebook | What it does | Runtime |
|---|---|---|
| `01_harmonize_cycles.ipynb` | Removes bad-quality readings, puts both periods on one 5-min grid, applies one N₂O baseline/stuck-sensor rule, infers the aeration phase for 2018-19 (validated on held-out 2024), and writes anoxic-cycle records to `data/processed/` | ~3 min |
| `02_rq1_hmm_states.ipynb` | RQ1: fits a Gaussian HMM per unit, with K chosen by held-out likelihood. Outputs the state table, transitions, two example windows and seasonal occupancy | ~6 to 15 min (`RUN_K_SELECTION = False` reuses the saved K table) |
| `03_rq2_unreduced_n2o.ipynb` | RQ2: fits a fractional logit of the unreduced N₂O share with day-clustered SEs, repeats it on 2018-19, and refits without high-N₂O episodes and still-rising phases | <1 min |

Notebook 01 must run first. You can also run the data step without Jupyter: `python -m src.build_dataset`.

## Layout

```text
src/            config, loading, N₂O harmonisation, phase inference, cycles, RQ1 (rq1_hmm.py), RQ2 (rq2_cycles.py, rq2_sensitivity.py), plot style
tables/         table1–table7 (CSV), written by the notebooks
figures/        fig1–fig6 (PDF), written by the notebooks
```
