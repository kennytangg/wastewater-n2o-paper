"""The three figures printed in the paper, drawn at IEEE single-column size.

States are coded by colour (plotstyle.STATE_COLORS). Units are coded by marker shape in ink, so a hue
never means a state in one figure and a unit in another.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, HourLocator
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

from . import plotstyle as S
from .config import EDGE_WIN_MIN

COL_WIDTH = 3.45  # inches
AIR = "#e4e4df"
UNITS = ["L3T1", "L3C1", "L3C2"]
UNIT_SHORT = {"L3T1": "T1 (2022–24)", "L3C1": "C1 (2018–19)", "L3C2": "C2 (2018–19)"}
UNIT_MARKS = {
    "L3T1": dict(marker="o", mfc=S.INK, ls="-"),
    "L3C1": dict(marker="s", mfc="white", ls="--"),
    "L3C2": dict(marker="^", mfc=S.MUTED, ls=":"),
}
T1_STATES = ["Quiet", "Production", "Consumption", "Sustained high"]
# Two 8-hour windows of Tank 1 (UTC) shown in the paper: ordinary cycling and a sustained episode.
EXAMPLE_WINDOWS = [("(a) Ordinary cycles", "2023-04-29 08:00"), ("(b) Sustained high N₂O", "2023-04-01 20:00")]
WINDOW = pd.Timedelta("8h")
LENGTH_BINS = [0, 30, 45, 60, 90, 300]
LENGTH_LABELS = ["≤30", "30–45", "45–60", "60–90", ">90"]


def _runs(time: pd.Series, flag: np.ndarray):
    """(start, end, value) for each contiguous run of equal values; end is one 5-min step past the last row."""
    cuts = np.flatnonzero(np.diff(flag)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(flag)]):
        yield time.iloc[a], time.iloc[b - 1] + pd.Timedelta("5min"), flag[a]


def _annotate_outcome(ax, w: pd.DataFrame):
    """Mark the peak and end level of the anoxic phase with the largest peak inside the window."""
    runs = [(a, b) for a, b, v in _runs(w.time, w.aerated_best.to_numpy()) if v == 0]
    inner = [(a, b) for a, b in runs if a > w.time.iloc[0] and b < w.time.iloc[-1]]
    phase = max((w[(w.time >= a) & (w.time < b)] for a, b in inner), key=lambda p: p.N2O.max())
    peak_t, peak = phase.time.loc[phase.N2O.idxmax()], phase.N2O.max()
    tail = phase.tail(EDGE_WIN_MIN // 5)
    end_t, end = tail.time.iloc[-1], tail.N2O.mean()
    ax.plot([peak_t, end_t], [peak, end], "o", ms=4, color=S.INK, ls="none", zorder=4)
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
    arrow = dict(arrowstyle="-", color=S.INK, lw=0.6)
    ax.annotate("peak", (peak_t, peak), xytext=(-26, 7), textcoords="offset points", bbox=box,
                arrowprops=arrow, fontsize=7)
    ax.annotate(f"end: $y$ = {end / peak:.2f}", (end_t, end), xytext=(10, 34), textcoords="offset points",
                bbox=box, arrowprops=arrow, fontsize=7)


def cycle_examples(unit_df: pd.DataFrame, states: pd.Series):
    """Dissolved N2O, aeration (shading) and decoded state (bottom strip) for two Tank 1 windows."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_WIDTH, 2.75))
    for ax, (title, start) in zip(axes, EXAMPLE_WINDOWS):
        t0 = pd.Timestamp(start, tz="UTC")
        w = unit_df[(unit_df.time >= t0) & (unit_df.time < t0 + WINDOW)].sort_values("time")
        for a, b, v in _runs(w.time, w.aerated_best.to_numpy()):
            if v == 1:
                ax.axvspan(a, b, ymin=0.1, color=AIR, lw=0)
        for a, b, k in _runs(w.time, states.loc[w.index].to_numpy()):
            ax.axvspan(a, b, ymax=0.075, color=S.STATE_COLORS[k], lw=0)
        ax.plot(w.time, w.N2O, color=S.INK, lw=1.2)
        top = w.N2O.max() * 1.45
        ax.set_ylim(-0.13 * top, top)
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top])
        ax.set_xlim(t0, t0 + WINDOW)
        ax.xaxis.set_major_locator(HourLocator(interval=2, tz=t0.tz))
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz=t0.tz))
        ax.set_title(f"{title}, {t0.day} {t0:%b %Y}", loc="left", fontsize=7.5)
        ax.set_ylabel("N₂O (mg N/L)")
        ax.grid(False)
    _annotate_outcome(axes[0], unit_df[(unit_df.time >= pd.Timestamp(EXAMPLE_WINDOWS[0][1], tz="UTC")) &
                                       (unit_df.time < pd.Timestamp(EXAMPLE_WINDOWS[0][1], tz="UTC") + WINDOW)])
    handles = [Patch(color=AIR, label="Air on")] + [Patch(color=S.STATE_COLORS[k], label=n)
                                                    for k, n in enumerate(T1_STATES)]
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, ncol=3, loc="upper center", handlelength=1.2, columnspacing=1.0)
    return fig


def seasonal_occupancy(data: dict, states: dict):
    """Monthly share of time in each state, one row per unit."""
    fig, axes = plt.subplots(3, 1, figsize=(COL_WIDTH, 2.9), sharex=True)
    for ax, u in zip(axes, UNITS):
        occ = pd.crosstab(data[u].loc[states[u].index, "time"].dt.month, states[u], normalize="index")
        bottom = np.zeros(len(occ))
        for k in occ.columns:
            ax.bar(occ.index, occ[k], bottom=bottom, color=S.STATE_COLORS[k], width=0.8,
                   edgecolor="white", lw=0.5)
            bottom += occ[k].to_numpy()
        ax.set_title(UNIT_SHORT[u], loc="left", fontsize=7.5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
    axes[-1].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[1].set_ylabel("Share of time")
    names = ["Quiet", "Production", "Consumption", "Fourth state"]
    handles = [Patch(color=S.STATE_COLORS[k], label=n) for k, n in enumerate(names)]
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.94))
    fig.legend(handles=handles, ncol=4, loc="upper center", handlelength=1.0, columnspacing=0.8)
    return fig


def _forest(ax, res: pd.DataFrame, predictors: dict):
    """Odds ratios with CI, three units per predictor, values printed in a right-hand column."""
    main = res[res.model.str.contains(r"\[main\]|\[replication\]")]
    unit = main.model.str.extract(r"(L3\w+)")[0]
    ticks = []
    for i, (full, short) in enumerate(predictors.items()):
        ticks.append((4 * i + 1, short))
        for j, u in enumerate(UNITS):
            r = main[(main.predictor == full) & (unit == u)].iloc[0]
            y = 4 * i + j
            style = {**UNIT_MARKS[u], "ls": "none"}
            ax.errorbar(r.OR_per_SD, y, xerr=[[r.OR_per_SD - r.CI_low], [r.CI_high - r.OR_per_SD]],
                        color=S.INK, ms=3.5, elinewidth=0.9, label=UNIT_SHORT[u] if i == 0 else None, **style)
            ax.text(1.03, y, f"{r.OR_per_SD:.2f} ({r.CI_low:.2f}–{r.CI_high:.2f})", va="center",
                    fontsize=6, color=S.INK, transform=ax.get_yaxis_transform())
    ax.axvline(1, color=S.MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.22, 4.4)
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
    ax.set_ylim(4 * len(predictors) - 1.5, -0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Odds ratio per SD (< 1: more N₂O reduced)")


def _length_panel(ax, cyc: pd.DataFrame):
    """Median unreduced share by anoxic phase length, without any model."""
    d = cyc[(cyc.label == "best") & ~cyc.abnormal & cyc.n2o_present & cyc.unit.isin(UNITS)]
    length = pd.cut(d.ax_duration_min, LENGTH_BINS, labels=LENGTH_LABELS)
    med = d.groupby(["unit", length], observed=False)["unreduced_frac"].median()
    for u in UNITS:
        ax.plot(range(len(LENGTH_LABELS)), med.loc[u].to_numpy(), color=S.INK, lw=0.9, ms=3.5, **UNIT_MARKS[u])
    ax.set_xticks(range(len(LENGTH_LABELS)), LENGTH_LABELS)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Anoxic phase length (min)")
    ax.set_ylabel("Median unreduced\nshare $y$")


def rq2_summary(res: pd.DataFrame, cyc: pd.DataFrame, predictor_labels: dict):
    """(a) forest plot of the fitted odds ratios; (b) the length effect in the raw data."""
    fig = plt.figure(figsize=(COL_WIDTH, 3.95))
    grid = fig.add_gridspec(2, 1, height_ratios=[2.35, 1], hspace=0.55, left=0.19, right=0.72,
                            top=0.9, bottom=0.09)
    top, low = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    _forest(top, res, predictor_labels)
    _length_panel(low, cyc)
    top.set_title("(a) Fractional logit, 95% CI", loc="left", fontsize=7.5)
    low.set_title("(b) Raw data", loc="left", fontsize=7.5)
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", handletextpad=0.2, columnspacing=0.8)
    return fig
