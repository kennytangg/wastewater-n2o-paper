"""Paths and constants shared by the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

AVED_RAW = DATA / "aved_raw.csv"  # Mendeley xmbxhscgpr v4, sha256 b57bc042...
CHEN_XLSX = DATA / "external" / "dtu_amaconoe_chen2019" / "Data1.xlsx"

# Common resolution for both periods (Chen's data are 5-min averages).
RESOLUTION = "5min"

# Variables present in both datasets (harmonised names).
COMMON_VARS = ["DO", "NH4", "NO3", "N2O", "TEMP"]

# Chen sheets -> unit ids. Reactor = line, compartment = tank (numbering vs Hansen's Tank 1 unverified).
CHEN_SHEETS = {
    "Reactor 3 Compartment 1": "L3C1",
    "Reactor 3 Compartment 2": "L3C2",
    "Reactor 1 Compartment 1": "L1C1",
    "Reactor 1 Compartment 2": "L1C2",
}
CHEN_COLS = {
    "DO (g O2/m3)": "DO",
    "NH4 (g N/m3)": "NH4",
    "NO3 (g N/m3)": "NO3",
    "N2O (g N/m3)": "N2O",
    "Temperature (°C)": "TEMP",
    "N2O emission rate (g N/m3/d)": "N2O_EMIS",
}

# Abnormal operation in 2022-24: long PROCESSPHASE=1 runs with O2 ~0.7-1.0.
ABNORMAL_2022 = [
    ("2023-09-06", "2023-09-20"),
    ("2024-03-01", "2024-03-04"),
    ("2024-03-10", "2024-03-12"),
]

# Phase-run cleaning: runs shorter than this are merged into neighbours (sensor/edge noise).
MIN_RUN_MIN = 10
# Window (minutes) used for "start"/"end" summaries of a phase run.
EDGE_WIN_MIN = 10
