"""Shared matplotlib style for the RQ1/RQ2 figures (IEEE two-column paper).

Categorical palette validated with the dataviz validator (light mode, 4 slots: all checks pass;
the two lightest hues are below 3:1 contrast, so figures carry direct labels and tables back them up).
Colours follow the entity, never its rank: the same state or unit always gets the same colour.
"""
import matplotlib as mpl

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow (fixed order)
INK = "#2b2b29"
MUTED = "#8a8a84"

# States 0-2 recur in every unit and period; state 3 is unit-specific (2022-24: sustained high-N2O
# episodes; 2018-19: a second production mode or a short sharp-drop transient). See table4_hmm_states.csv.
STATE_NAMES = {0: "Quiet", 1: "Production", 2: "Consumption", 3: "4th (unit-specific)"}
STATE_COLORS = {k: SLOTS[k] for k in STATE_NAMES}
UNIT_NAMES = {"L3T1": "2022–24 Line 3 Tank 1", "L3C1": "2018–19 Line 3 Comp. 1", "L3C2": "2018–19 Line 3 Comp. 2"}
UNIT_COLORS = {"L3T1": SLOTS[0], "L3C1": SLOTS[1], "L3C2": SLOTS[2]}


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e2", "grid.linewidth": 0.6,
        "lines.linewidth": 1.5, "legend.frameon": False,
    })
