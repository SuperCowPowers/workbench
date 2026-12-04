"""Data plots (matplotlib): how the rows of a keyed comparison overlap, where its one-sided rows concentrate,
which columns a quality check flagged, a column's outliers against its spread, and how far repeat
measurements disagree.

Each takes an optional `ax` so a report can draw onto a page it is laying out; without one it
makes its own figure. Either way it returns the figure.
"""

from typing import TYPE_CHECKING, Dict, Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from workbench.utils.pandas_utils import DataQuality, KeyedComparison, NoiseFloor
from workbench.utils.plots.report import ACCENTS, BODY, HEADING_FONT, HEADING_WEIGHT, INK, MUTED, tidy

if TYPE_CHECKING:
    from workbench.algorithms.models.model_readiness import ModelReadiness
    from workbench.utils.data_quality.bateman import BatemanQuality

# A pair whose values disagree
MISMATCH_COLOR = ACCENTS[3]

# The most characters of a column name on a chart's axis
MAX_COLUMN_CHARS = 24

# The most groups a breakdown draws; the rest are summed into one bar
MAX_GROUPS = 8

# The height of one entry of the flagged-rows list, in inches
ITEM_PITCH = 0.36

# One colour per data quality check
CHECK_COLORS = {
    "missing": ACCENTS[1],
    "non_finite": ACCENTS[3],
    "unparseable": ACCENTS[2],
    "outliers": ACCENTS[4],
    "duplicate_key": ACCENTS[0],
    "duplicate_rows": MUTED,
}


def overlap_venn(
    result: KeyedComparison,
    left: str = "left",
    right: str = "right",
    title: str = "",
    locations: Optional[Dict[str, str]] = None,
    location_chars: int = 60,
    ax=None,
):
    """Two frames as overlapping circles: rows only in one, and paired rows that agree or differ.

    The circles are a fixed size, so a small region stays readable; the counts carry the scale.

    Args:
        result (KeyedComparison): Output of `pandas_utils.compare_keyed`.
        left (str): Name of the left frame.
        right (str): Name of the right frame.
        title (str): Left-aligned axes title.
        locations (Optional[Dict[str, str]]): Where a side's data lives, keyed by its name;
            shown small under that name. Leave it out on a chart drawn small.
        location_chars (int): Most characters of a location; a longer one keeps both ends.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.2, 2.8))[1]
    locations = locations or {}
    counts = result.summary()
    aside = counts["left_out_of_scope"] + counts["right_out_of_scope"]
    for x, color in ((-0.44, ACCENTS[1]), (0.44, ACCENTS[0])):
        ax.add_patch(Circle((x, 0), 1.0, fc=color, alpha=0.16, lw=0))
        ax.add_patch(Circle((x, 0), 1.0, fc="none", ec=color, lw=1.5))
    # The two names meet over the middle and each runs outward, so a long location has its own half of the page
    for x, side, name in ((-0.1, "right", left), (0.1, "left", right)):
        heading = {"fontname": HEADING_FONT, "fontweight": HEADING_WEIGHT}
        ax.text(x, 1.3, name, ha=side, va="bottom", fontsize=8, color=BODY, **heading)
        where = locations.get(name, "")
        if len(where) > location_chars:  # keep both ends: the root and the leaf are what identify it
            keep = (location_chars - 3) // 2
            where = f"{where[:keep]}...{where[-keep:]}"
        ax.text(x, 1.26, where, ha=side, va="top", fontsize=6.4, color=MUTED)

    def region(x: float, count: int, label: str) -> None:
        ax.text(
            x,
            0.06,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            color=INK,
            fontname=HEADING_FONT,
            fontweight=HEADING_WEIGHT,
        )
        ax.text(x, -0.04, label, ha="center", va="top", fontsize=7, color=BODY)

    region(-1.0, counts["left_only"], "only here")
    region(1.0, counts["right_only"], "only here")
    region(0, counts["agree"], "agree")
    # Under the circles: the paired rows that differ, by the counts the report states elsewhere, then rows set aside
    differing = [(counts["mismatched"], "mismatched"), (counts["repeated_differ"], "repeated keys differ")]
    below = [(", ".join(f"{count:,} {label}" for count, label in differing if count), MISMATCH_COLOR)]
    below += [(f"{aside:,} rows not expected, set aside" if aside else "", MUTED)]
    for row, (line, color) in enumerate((line, color) for line, color in below if line):
        ax.text(0, -1.1 - 0.2 * row, line, ha="center", va="top", fontsize=7, color=color)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.52, 1.56)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(
            title, loc="left", pad=7, fontsize=9.5, fontname=HEADING_FONT, fontweight=HEADING_WEIGHT, color=INK
        )
    return ax.figure


def one_sided_bars(
    result: KeyedComparison, by: str, left: str = "left", right: str = "right", title: str = "", ax=None
):
    """Where the rows held by one side only concentrate: a pair of bars per value of a column.

    Args:
        result (KeyedComparison): Output of `pandas_utils.compare_keyed`.
        by (str): The column to group the one-sided rows by. A side without it is left out.
        left (str): Name of the left frame.
        right (str): Name of the right frame.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.

    Raises:
        ValueError: If neither side's one-sided rows carry `by`.
    """
    sides = [(left, result.left_only, ACCENTS[1]), (right, result.right_only, ACCENTS[0])]
    sides = [(name, frame, color) for name, frame, color in sides if by in frame.columns]
    if not sides:
        raise ValueError(f"Neither side's one-sided rows have a column named {by}")
    counts = pd.DataFrame(
        {name: frame[by].astype("string").fillna("(none)").value_counts() for name, frame, _ in sides}
    ).fillna(0)
    if len(counts) > MAX_GROUPS:  # the largest groups, then everything else as one
        order = counts.sum(axis=1).sort_values(ascending=False, kind="stable").index
        rest = counts.loc[order[MAX_GROUPS - 1 :]].sum().rename("other")
        counts = pd.concat([counts.loc[order[: MAX_GROUPS - 1]].sort_index(), rest.to_frame().T])
    else:
        counts = counts.sort_index()

    ax = ax if ax is not None else plt.subplots(figsize=(4.2, 0.6 + 0.4 * len(counts)))[1]
    positions, height = np.arange(len(counts))[::-1], 0.8 / len(sides)
    for i, (name, _, color) in enumerate(sides):
        offsets = positions + 0.4 - height * (i + 0.5)
        ax.barh(offsets, counts[name], height=height * 0.86, color=color, lw=0, label=f"only in {name}")
        for offset, count in zip(offsets, counts[name]):
            if count:
                ax.text(count, offset, f" {int(count):,}", va="center", fontsize=7, color=BODY)
    ax.set_yticks(positions, [str(group) for group in counts.index])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.margins(x=0.12)
    ax.legend(frameon=False, fontsize=7.5, ncols=2, loc="upper left", bbox_to_anchor=(0, -0.16))
    tidy(ax, title, grid="x")
    return ax.figure


def outlier_box(result: DataQuality, column: str, title: str = "", ax=None):
    """One column's spread as an upright box, with its fence and the values outside it marked.

    The box is drawn from the quartiles and whiskers `data_quality` kept, so the column itself
    is not needed. A column fenced on its log10 values gets a log axis; when an outlier is zero,
    the axis is linear near zero so the point has somewhere to sit.

    Args:
        result (DataQuality): Output of `pandas_utils.data_quality`.
        column (str): A column with an outliers finding.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.

    Raises:
        ValueError: If the column has no outliers finding.
    """
    held = result.boxes[result.boxes["column"] == column]
    if held.empty:
        raise ValueError(f"{column} has no outliers finding")
    box = held.iloc[0]
    listed = result.rows[(result.rows["check"] == "outliers") & (result.rows["column"] == column)]
    outliers = pd.to_numeric(listed["value"], errors="coerce").dropna().to_numpy()
    found = result.findings[(result.findings["check"] == "outliers") & (result.findings["column"] == column)]
    total = int(found["count"].iloc[0])  # the rows frame holds at most `max_rows` of them

    ax = ax if ax is not None else plt.subplots(figsize=(1.6, 3.2))[1]
    stats = {"med": box["median"], "q1": box["q1"], "q3": box["q3"]}
    stats.update(whislo=box["whisker_low"], whishi=box["whisker_high"], fliers=[])
    ax.bxp(
        [stats],
        widths=0.5,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": ACCENTS[1], "alpha": 0.18, "edgecolor": ACCENTS[1], "linewidth": 1.2},
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": ACCENTS[1], "linewidth": 1.2},
        capprops={"color": ACCENTS[1], "linewidth": 1.2},
    )
    for fence in (box["fence_low"], box["fence_high"]):
        ax.axhline(fence, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.scatter(
        np.ones(len(outliers)), outliers, s=26, color=MISMATCH_COLOR, edgecolor="white", lw=0.8, zorder=3, clip_on=False
    )
    if box["log"] and (outliers <= 0).any():
        # Linear below a tenth of the smallest value inside the fence, with zero and the decades above it labelled
        threshold = box["whisker_low"] / 10
        ax.set_yscale("symlog", linthresh=threshold)
        ax.set_ylim(bottom=-threshold / 2)
        decades = np.arange(np.ceil(np.log10(threshold)) + 1, np.ceil(np.log10(ax.get_ylim()[1])))
        ax.set_yticks([0] + list(10.0**decades))
        ax.minorticks_off()
    elif box["log"]:
        ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlim(0.5, 1.5)
    # Compact fence notation when drawn in a narrow report panel so adjacent boxes never collide
    lo_s, hi_s = f"{box['fence_low']:.3g}", f"{box['fence_high']:.3g}"
    if ax.get_position().width < 0.12:
        lo_s, hi_s = f"{box['fence_low']:.2g}", f"{box['fence_high']:.2g}"
    fence = f"fence {lo_s} to {hi_s}"
    outside = f"{total:,} outside" + (f", {len(outliers):,} drawn" if len(outliers) < total else "")
    ax.set_xlabel(f"{outside}\n{fence}", fontsize=6.6 if ax.get_position().width < 0.12 else 7).set_color(BODY)
    tidy(ax, title, grid="y")
    ax.spines["bottom"].set_visible(False)
    return ax.figure


def quality_counts(result: DataQuality) -> pd.DataFrame:
    """Flagged rows per column and check, warned columns first and then worst count first.

    Args:
        result (DataQuality): Output of `pandas_utils.data_quality`.

    Returns:
        pd.DataFrame: Indexed by column, one column per check. A whole-row check such as
            `duplicate_rows` is indexed as "(whole row)".
    """
    counted = result.findings.dropna(subset=["count"])
    counted = counted.assign(column=counted["column"].fillna("(whole row)"), count=counted["count"].astype(int))
    table = counted.pivot_table(index="column", columns="check", values="count", aggfunc="sum", fill_value=0)
    warned = set(result.findings.loc[result.findings["severity"] == "warn", "column"].fillna("(whole row)"))
    totals = table.sum(axis=1)
    order = sorted(table.index, key=lambda col: (col not in warned, -int(totals.loc[col])))
    return table.loc[order]


def quality_list(result: DataQuality, most: int = 8, title: str = "", ax=None):
    """Flagged rows per column as a list: the count, the column, and the checks behind the count.

    A count is coloured for a warning and plain for a minor finding, worst column first.

    Args:
        result (DataQuality): Output of `pandas_utils.data_quality`.
        most (int): Most columns listed. Defaults to 8; fewer when the axes is too short.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    table = quality_counts(result)
    ax = ax if ax is not None else plt.subplots(figsize=(3.6, 0.3 + ITEM_PITCH * max(min(len(table), most), 1)))[1]
    warned = result.findings[result.findings["severity"] == "warn"]["column"].fillna("(whole row)")
    width, height = (
        ax.get_position().width * ax.figure.get_figwidth(),
        ax.get_position().height * ax.figure.get_figheight(),
    )
    pitch = ITEM_PITCH / height
    heading = {"fontname": HEADING_FONT, "fontweight": HEADING_WEIGHT}
    for row, (column, counts) in enumerate(table.head(min(most, int(1 / pitch))).iterrows()):
        y = 1 - row * pitch
        color = MISMATCH_COLOR if column in set(warned) else ACCENTS[1]
        ax.text(0.52 / width, y, f"{int(counts.sum()):,}", ha="right", va="top", fontsize=13, color=color, **heading)
        name = str(column) if len(str(column)) <= MAX_COLUMN_CHARS else f"{str(column)[: MAX_COLUMN_CHARS - 3]}..."
        ax.text(0.64 / width, y - 0.02 / height, name, va="top", fontsize=9, color=INK, **heading)
        checks = ", ".join(f"{check} {int(count):,}" for check, count in counts.items() if count)
        ax.text(0.64 / width, y - 0.18 / height, checks, va="top", fontsize=7.5, color=BODY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", pad=7, fontsize=9.5, color=INK, **heading)
    return ax.figure


def replicate_spread(noise: NoiseFloor, title: str = "", ax=None):
    """Each replicated key's spread against its mean, with the pooled noise floor drawn across.

    A spread that climbs with the mean says the noise is proportional, and the target is
    better measured on a log scale.

    Args:
        noise (NoiseFloor): Output of `pandas_utils.noise_floor`, with at least one replicated key.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.2, 2.6))[1]
    reps = noise.replicates
    scale = "log10 " if noise.log else ""
    sizes = 14 + 6 * np.minimum(reps["n"] - 2, 6)
    ax.scatter(reps["mean"], reps["sd"], s=sizes, color=ACCENTS[1], alpha=0.6, edgecolor="white", lw=0.6)
    ax.axhline(noise.sd, color=MISMATCH_COLOR, lw=1.1, ls=(0, (4, 3)))
    ax.annotate(
        f"pooled SD {noise.sd:.3g}",
        (1, noise.sd),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color=MISMATCH_COLOR,
    )
    ax.set_xlabel(f"mean {scale}{noise.target}", fontsize=8.5, color=BODY)
    ax.set_ylabel(f"SD of {scale}{noise.target}", fontsize=8.5, color=BODY)
    ax.set_ylim(bottom=0)
    tidy(ax, title)
    return ax.figure


# Triage category styling for readiness_oof (drawn in order so suspects sit on top)
TRIAGE_STYLE = [
    ("model_miss", MUTED, "o", "model miss"),
    ("sparse_ood", ACCENTS[0], "^", "sparse OOD"),
    ("noisy_pocket", ACCENTS[4], "s", "noisy pocket"),
    ("label_suspect", ACCENTS[2], "D", "label suspect"),
    ("unit_suspect", ACCENTS[3], "X", "unit suspect"),
]


def readiness_oof(readiness: "ModelReadiness", title: str = "", ax=None):
    """Out-of-fold predictions against measured targets, colored by triage category.

    Normal rows sit muted behind flagged categories so collapse toward the mean,
    power-of-10 unit bands, and high-confidence suspect rows read immediately.

    Args:
        readiness (ModelReadiness): Output of `model_readiness.model_readiness`.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.0, 3.0))[1]
    rows = readiness.rows
    if rows.empty:
        tidy(ax, title)
        return ax.figure

    x = rows["target"].to_numpy(dtype=float)
    y = rows["oof_pred"].to_numpy(dtype=float)
    cat = rows["category"].to_numpy()
    if readiness.log:
        pos = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        x, y, cat = x[pos], y[pos], cat[pos]
    else:
        fin = np.isfinite(x) & np.isfinite(y)
        x, y, cat = x[fin], y[fin], cat[fin]

    ok = cat == "ok"
    if ok.any():
        ax.scatter(
            x[ok], y[ok], s=18, color=ACCENTS[1], alpha=0.32, edgecolor="none", zorder=2, rasterized=len(x) > 2000
        )

    handles = []
    for name, color, marker, label in TRIAGE_STYLE:
        m = cat == name
        if m.any():
            sc = ax.scatter(
                x[m], y[m], s=46, color=color, marker=marker, edgecolor="white", lw=0.7, zorder=4, label=label
            )
            handles.append(sc)

    if len(x):
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        if hi > lo:
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)

    if readiness.log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if handles:
        ax.legend(frameon=False, fontsize=7, loc="best", handletextpad=0.3, borderpad=0.2)
    scale = " (log)" if readiness.log else ""
    ax.set_xlabel(f"measured {readiness.target}{scale}", fontsize=8, color=BODY)
    ax.set_ylabel("OOF predicted", fontsize=8, color=BODY)
    tidy(ax, title)
    return ax.figure


def readiness_learning_curve(readiness: "ModelReadiness", title: str = "", ax=None):
    """Learning curve of cheap XGBoost CV R² vs sample size, with ceiling and baseline markers.

    Draws the subsampled CV curve against the local neighbor R² ceiling and Y-scrambling
    baseline, plus Ridge and kNN R² markers at full N.

    Args:
        readiness (ModelReadiness): Output of `model_readiness.model_readiness`.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.0, 3.0))[1]
    lc = readiness.learning_curve
    if lc.empty:
        tidy(ax, title)
        return ax.figure

    ns = lc["n"].to_numpy(dtype=float)
    r2s = lc["r2"].to_numpy(dtype=float)
    stds = lc["r2_std"].to_numpy(dtype=float)
    ax.plot(ns, r2s, color=ACCENTS[1], lw=1.8, marker="o", ms=4.5, label="XGBoost", zorder=3)
    if (stds > 0).any():
        ax.fill_between(ns, r2s - stds, r2s + stds, color=ACCENTS[1], alpha=0.14, zorder=2)

    n_full = float(readiness.n_rows)
    if np.isfinite(readiness.ridge_r2):
        ax.scatter(
            [n_full],
            [readiness.ridge_r2],
            s=36,
            color=ACCENTS[0],
            marker="s",
            edgecolor="white",
            lw=0.6,
            label="Ridge",
            zorder=4,
        )
    if np.isfinite(readiness.knn_r2):
        ax.scatter(
            [n_full],
            [readiness.knn_r2],
            s=40,
            color=ACCENTS[2],
            marker="D",
            edgecolor="white",
            lw=0.6,
            label="kNN",
            zorder=4,
        )

    y_vals = list(r2s) + [v for v in (readiness.ridge_r2, readiness.knn_r2, readiness.y_scramble_r2) if np.isfinite(v)]
    if np.isfinite(readiness.local_r2_ceiling):
        ceil = readiness.local_r2_ceiling
        y_vals.append(ceil)
        ax.axhline(ceil, color=ACCENTS[0], lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate(
            f"local ceiling {ceil:.2f}",
            (0.02, ceil),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=ACCENTS[0],
        )
    if np.isfinite(readiness.y_scramble_r2):
        scram = readiness.y_scramble_r2
        ax.axhline(scram, color=MUTED, lw=0.9, ls=":", zorder=1)
        ax.annotate(
            f"Y-scramble {scram:.2f}",
            (0.02, scram),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=MUTED,
        )

    lo = min(min(y_vals) - 0.12, -0.1)
    hi = max(max(y_vals) + 0.14, 1.05)
    ax.set_ylim(max(lo, -1.0), min(hi, 1.15))
    ax.set_xlim(left=0, right=n_full * 1.08)
    ax.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.3, borderpad=0.2)
    ax.set_xlabel("rows (N)", fontsize=8, color=BODY)
    ax.set_ylabel("5-fold CV R²", fontsize=8, color=BODY)
    tidy(ax, title)
    return ax.figure


def replicate_ceiling_curve(
    noise: NoiseFloor,
    alt: Optional[NoiseFloor] = None,
    max_n: int = 8,
    title: str = "",
    ax=None,
):
    """How the replicate R² ceiling rises as `n` repeats are averaged into one label.

    Plots `noise.max_r2_of_mean(n)` for `n = 1..max_n`, and overlays the alternate scale
    (`alt` or `noise.alt`) when available so linear vs. log10 headroom can be compared directly.

    Args:
        noise (NoiseFloor): Primary noise floor from `pandas_utils.noise_floor`.
        alt (Optional[NoiseFloor]): Alternate-scale noise floor; defaults to `noise.alt`.
        max_n (int): Largest repeat count shown on the x-axis. Defaults to 8.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.0, 2.8))[1]
    other = alt if alt is not None else noise.alt
    ns = np.arange(1, max(2, max_n) + 1)
    series = [(noise, ACCENTS[1], "o")]
    if other is not None and other.groups and not other.exceeds_spread:
        series.append((other, ACCENTS[0], "s"))

    plotted = False
    for nf, color, marker in series:
        if not nf.groups or nf.exceeds_spread:
            continue
        ys = [nf.max_r2_of_mean(int(n)) for n in ns]
        lbl = f"{'log10' if nf.log else 'linear'} (1-row {nf.max_r2:.2f})"
        ax.plot(ns, ys, color=color, lw=1.7, marker=marker, ms=4.0, label=lbl, zorder=3)
        plotted = True

    if plotted:
        ax.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.3, borderpad=0.2)
    ax.set_ylim(0, 1.04)
    ax.set_xlim(0.7, max_n + 0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("repeats averaged per key", fontsize=8, color=BODY)
    ax.set_ylabel("max R² ceiling", fontsize=8, color=BODY)
    tidy(ax, title)
    return ax.figure


def readiness_variogram(
    readiness: "ModelReadiness",
    noise: Optional[NoiseFloor] = None,
    title: str = "",
    ax=None,
):
    """Empirical chemical semivariogram: distinct-compound target SD vs. similarity bin.

    Shows whether target disagreement shrinks as compounds get structurally closer or hits a
    high "nugget" wall, plotted against the global target SD and (when available on the same
    scale) the replicate noise floor at similarity 1.0.

    Args:
        readiness (ModelReadiness): Output of `model_readiness.model_readiness`.
        noise (Optional[NoiseFloor]): Replicate noise floor; matched on scale (using `noise.alt`
            if needed) and anchored at similarity 1.0.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.0, 3.0))[1]
    vg = readiness.variogram
    if vg.empty:
        tidy(ax, title)
        return ax.figure

    xs = vg["sim_mid"].to_numpy(dtype=float)
    sds = vg["sd"].to_numpy(dtype=float)
    ax.plot(xs, sds, color=ACCENTS[1], lw=1.8, marker="o", ms=4.5, label="distinct pairs SD", zorder=3)
    ax.fill_between(xs, 0, sds, color=ACCENTS[1], alpha=0.07, zorder=1)

    y_vals = list(sds)
    if np.isfinite(readiness.global_sd) and readiness.global_sd > 0:
        gsd = readiness.global_sd
        y_vals.append(gsd)
        ax.axhline(gsd, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.annotate(
            f"global SD {gsd:.3g}",
            (0.02, gsd),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.3,
            color=MUTED,
        )

    # Match replicate noise floor on the same scale (checking noise.alt if primary scale differs)
    rep_nf = None
    if noise is not None:
        if noise.groups and noise.log == readiness.log and np.isfinite(noise.sd):
            rep_nf = noise
        elif (
            noise.alt is not None and noise.alt.groups and noise.alt.log == readiness.log and np.isfinite(noise.alt.sd)
        ):
            rep_nf = noise.alt

    if rep_nf is not None:
        rsd = rep_nf.sd
        y_vals.append(rsd)
        ax.axhline(rsd, color=MISMATCH_COLOR, lw=0.9, ls=":", zorder=2)
        ax.scatter(
            [1.0],
            [rsd],
            s=48,
            color=MISMATCH_COLOR,
            marker="D",
            edgecolor="white",
            lw=0.7,
            label=f"replicates {rsd:.3g}",
            zorder=5,
        )

    ymax = max(y_vals) * 1.18 if y_vals else 1.0
    ax.set_ylim(0, ymax)
    ax.set_xlim(max(0.0, float(xs.min()) - 0.06), 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower left", handletextpad=0.3, borderpad=0.2)
    sim_label = "chemical similarity" if readiness.has_chemical_similarity else "feature similarity"
    scale = "log10 " if readiness.log else ""
    ax.set_xlabel(sim_label, fontsize=8, color=BODY)
    ax.set_ylabel(f"pairwise SD ({scale}{readiness.target})", fontsize=8, color=BODY)
    tidy(ax, title)
    return ax.figure


# Bateman diagnostic category styling (drawn in order so severe defects sit on top)
BATEMAN_STYLE = [
    ("flip_flop", ACCENTS[0], "^", "flip-flop / ka"),
    ("prolonged_abs", ACCENTS[4], "v", "prolonged abs"),
    ("multi_compartment", ACCENTS[2], "D", "multi-comp"),
    ("mass_balance_mismatch", "#0369A1", "P", "mass balance"),
    ("impossible_shape", "#9F1239", "s", "impossible shape"),
    ("unit_mismatch", ACCENTS[3], "X", "unit mismatch"),
]


def bateman_manifold(result: "BatemanQuality", title: str = "", ax=None):
    """Dimensionless Bateman manifold plot: ``Cmax / (AUCinf * lambda_z)`` vs. ``lambda_z * Tmax``.

    Every consistent 1-compartment Bateman row lies on ``y = exp(-x)`` regardless of Dose, F, V,
    or ka. Points above the shaded tolerance band indicate multi-compartment peaks or unit errors;
    points below indicate prolonged/blunted absorption or missed Cmax; points right of ``x = 1``
    are in the flip-flop regime (``ka < ke``).

    Args:
        result (BatemanQuality): Output of `data_quality.bateman.bateman_quality`.
        title (str): Left-aligned axes title.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = ax if ax is not None else plt.subplots(figsize=(4.4, 3.2))[1]
    rows = result.rows
    if rows.empty or "x_ke_tmax" not in rows.columns:
        tidy(ax, title)
        return ax.figure

    x = rows["x_ke_tmax"].to_numpy(dtype=float)
    y = rows["y_norm_cmax"].to_numpy(dtype=float)
    cat = rows["category"].to_numpy()
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y > 0)
    if not valid.any():
        tidy(ax, title)
        return ax.figure

    x, y, cat = x[valid], y[valid], cat[valid]
    # Cap display x-axis at 99th percentile (at least 1.5, at most 5.0) so extreme outliers don't crush the curve
    x_hi = float(np.clip(np.percentile(x, 99) * 1.12, 1.4, 5.0))
    x_plot = np.clip(x, 0.0, x_hi)
    xs = np.linspace(0.0, x_hi, 200)
    curve = np.exp(-xs)
    tol = result.shape_tol

    ax.fill_between(xs, curve / tol, curve * tol, color=ACCENTS[1], alpha=0.10, zorder=1)
    ax.plot(xs, curve, color=INK, lw=1.3, ls="-", zorder=2, label="exact Bateman (e^-x)")
    ax.axvline(1.0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        "flip-flop (x > 1)",
        (1.0, 0.96),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=7.0,
        color=MUTED,
    )

    ok = cat == "ok"
    if ok.any():
        ax.scatter(
            x_plot[ok],
            y[ok],
            s=18,
            color=ACCENTS[1],
            alpha=0.35,
            edgecolor="none",
            zorder=3,
            rasterized=len(x) > 2000,
        )

    for name, color, marker, label in BATEMAN_STYLE:
        m = cat == name
        if m.any():
            ax.scatter(
                x_plot[m],
                y[m],
                s=42,
                color=color,
                marker=marker,
                edgecolor="white",
                lw=0.6,
                zorder=5,
                label=label,
            )

    ax.set_yscale("log")
    ax.set_xlim(-0.04, x_hi * 1.04)
    ax.legend(frameon=False, fontsize=6.8, loc="lower left", handletextpad=0.3, borderpad=0.2)
    ax.set_xlabel("dimensionless peak time (lambda_z * Tmax)", fontsize=8, color=BODY)
    ax.set_ylabel("Cmax / (AUCinf * lambda_z)", fontsize=8, color=BODY)
    tidy(ax, title)
    return ax.figure


def missingness_bars(profile_df: pd.DataFrame, title: str = "", max_cols: int = 10, ax=None):
    """Horizontal bar chart of column missingness (or dtype breakdown when 0% missing)."""
    ax = ax if ax is not None else plt.subplots(figsize=(4.2, 2.8))[1]
    if profile_df is None or profile_df.empty:
        tidy(ax, title)
        return ax.figure

    missing = profile_df[profile_df["missing_pct"] > 0].sort_values("missing_pct", ascending=False).head(max_cols)
    if not missing.empty:
        sub = missing.iloc[::-1]
        labels = [c if len(c) <= 22 else c[:19] + "..." for c in sub["column"]]
        vals = sub["missing_pct"].to_numpy(dtype=float)
        bar_colors = [ACCENTS[3] if v >= 25.0 else (ACCENTS[2] if v >= 5.0 else ACCENTS[0]) for v in vals]
        y = np.arange(len(sub))
        ax.barh(y, vals, color=bar_colors, height=0.62, edgecolor="none")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.6, color=BODY)
        x_hi = max(float(vals.max()) * 1.24, 5.0)
        ax.set_xlim(0, min(108.0, x_hi))
        for yi, v in zip(y, vals):
            ax.text(v + x_hi * 0.02, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.4, color=INK)
        ax.set_xlabel("Missing (%)", fontsize=8, color=BODY)
        tidy(ax, title or "Missingness by column", grid="x")
        return ax.figure

    # 0% missing -> show crisp column type breakdown
    counts = profile_df["kind"].value_counts()
    sub_labels = list(counts.index)[::-1]
    vals = [int(counts[k]) for k in sub_labels]
    y = np.arange(len(sub_labels))
    palette = [ACCENTS[i % len(ACCENTS)] for i in range(len(sub_labels))]
    ax.barh(y, vals, color=palette, height=0.55, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(sub_labels, fontsize=8.0, color=BODY)
    x_hi = max(vals) * 1.22 if vals else 1.0
    ax.set_xlim(0, x_hi)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for yi, v in zip(y, vals):
        ax.text(v + x_hi * 0.02, yi, f"{v:,}", va="center", ha="left", fontsize=7.8, color=INK)
    ax.set_xlabel("Columns", fontsize=8, color=BODY)
    tidy(ax, title or "Column types (0% missing)", grid="x")
    return ax.figure


def similarity_histogram(nn1_sims: np.ndarray, title: str = "", ax=None):
    """Nearest-neighbor (1-NN) chemical similarity histogram with median guide."""
    ax = ax if ax is not None else plt.subplots(figsize=(4.2, 2.8))[1]
    vals = np.asarray(nn1_sims, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        tidy(ax, title)
        return ax.figure

    bins = np.linspace(0.0, 1.0, 21)
    counts, edges = np.histogram(vals, bins=bins)
    mids = 0.5 * (edges[:-1] + edges[1:])
    # Color bars by similarity regime: sparse OOD (<0.4) amber -> moderate teal -> dense indigo
    bar_colors = [ACCENTS[2] if m < 0.4 else (ACCENTS[0] if m < 0.7 else ACCENTS[1]) for m in mids]
    ax.bar(mids, counts, width=(edges[1] - edges[0]) * 0.92, color=bar_colors, edgecolor="none", alpha=0.88)

    med = float(np.median(vals))
    ax.axvline(med, color=INK, lw=1.2, ls="--", zorder=4)
    y_top = max(float(counts.max()), 1.0) * 1.14
    ax.set_ylim(0, y_top)
    ax.annotate(
        f"median {med:.2f}",
        (med, y_top * 0.94),
        xytext=(-4 if med > 0.65 else 4, 0),
        textcoords="offset points",
        ha="right" if med > 0.65 else "left",
        va="top",
        fontsize=7.5,
        color=INK,
    )
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Nearest-neighbor similarity (1-NN Ruzicka)", fontsize=8, color=BODY)
    ax.set_ylabel("Compounds", fontsize=8, color=BODY)
    tidy(ax, title or "Chemical space density")
    return ax.figure


def numeric_mini_hist(series: pd.Series, col_name: str, ax=None):
    """Compact histogram for one numeric column in a small-multiple distribution grid."""
    ax = ax if ax is not None else plt.subplots(figsize=(2.4, 1.6))[1]
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    label = col_name if len(col_name) <= 22 else col_name[:19] + "..."
    if len(vals) == 0:
        tidy(ax, label)
        return ax.figure

    n_bins = min(20, max(6, int(np.sqrt(len(vals)))))
    ax.hist(vals, bins=n_bins, color=ACCENTS[0], alpha=0.82, edgecolor="white", lw=0.35)
    med = float(np.median(vals))
    ax.axvline(med, color=INK, lw=1.0, ls="--", zorder=4)
    ax.tick_params(axis="both", labelsize=6.8)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
    tidy(ax, f"{label}  (med {med:.3g})")
    return ax.figure
