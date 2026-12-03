"""Model performance plots (matplotlib): predicted against measured, residuals, breakouts,
and High Residual / High Target Gradient (HTG) neighborhood diagnostics.

Each takes an optional `ax` so a report can draw onto a page it is laying out; without
one it makes its own figure. Either way it returns the figure.
"""

from typing import TYPE_CHECKING, Optional

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from workbench.utils.plots.report import ACCENTS, BODY, INK, MUTED, PANEL, RULE, tidy

if TYPE_CHECKING:
    from workbench.algorithms.models.residual_analysis import ResidualAnalysis

# Scatters above this many points are rasterized, which keeps a PDF small
RASTERIZE_ABOVE = 2000

# Perceptual residual severity palette: cool teal near diagonal -> warm amber -> rich crimson
_ERROR_CMAP = LinearSegmentedColormap.from_list(
    "wb_error",
    [(0.0, "#0F766E"), (0.45, "#0D9488"), (0.72, "#D97706"), (1.0, "#BE123C")],
)

# High-residual triage scatter markers/colors (order = z-order from back to front)
RESIDUAL_STYLE = [
    ("model_error", "#475569", "o", "Model error"),
    ("isolated_ood", ACCENTS[0], "v", "Isolated OOD"),
    ("neighbor_outlier", ACCENTS[4], "^", "Nbr outlier"),
    ("duplicate_conflict", ACCENTS[2], "s", "Duplicate"),
    ("htg_cliff", ACCENTS[3], "D", "HTG cliff"),
]


def _axes(ax, figsize: tuple):
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def _pairs(y_true, y_pred, positive: bool = False) -> pd.DataFrame:
    """Aligned truth/prediction pairs with non-finite values (and, for log axes, non-positives) dropped."""
    pairs = pd.DataFrame({"true": np.asarray(y_true, dtype=float), "pred": np.asarray(y_pred, dtype=float)})
    keep = pd.Series(np.isfinite(pairs.to_numpy()).all(axis=1), index=pairs.index)
    if positive:
        keep &= (pairs > 0).all(axis=1)
    return pairs[keep]


def fold_bands(ax, lo: float, hi: float) -> None:
    """Fold-error guides on a log-log axis: the 1:1 line, a shaded 2x band, dashed 3x and
    dotted 10x lines.

    Args:
        ax: Axes to draw on; set to equal-aspect log scales spanning `lo` to `hi`.
        lo (float): Lower limit of both axes, > 0.
        hi (float): Upper limit of both axes.
    """
    x = np.array([lo, hi])
    ax.fill_between(x, x / 2, x * 2, color="#CCFBF1", alpha=0.45, lw=0, zorder=0)
    ax.plot(x, x, color=BODY, lw=1.0, zorder=1)
    for fold, style in ((3, "--"), (10, ":")):
        for k in (fold, 1 / fold):
            ax.plot(x, x * k, color=MUTED, lw=0.8, ls=style, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")


def pred_vs_actual(
    y_true,
    y_pred,
    groups=None,
    log: bool = False,
    unit: Optional[str] = None,
    title: str = "",
    color: str = ACCENTS[0],
    color_by_error: bool = True,
    show_details: bool = True,
    ax=None,
):
    """Predicted against measured, with error bands, residual coloring, OLS trend, and stats inset.

    Args:
        y_true: Measured values.
        y_pred: Predicted values, aligned with `y_true`.
        groups: Optional label per row; points are coloured by group, in `ACCENTS` order by
            group size, with groups beyond the palette pooled as "other".
        log (bool): Log axes with fold-error bands, for positive quantities. Non-positive
            pairs are left off. Defaults to False.
        unit (Optional[str]): Unit shown in the axis labels.
        title (str): Left-aligned axes title.
        color (str): Point colour when `groups` is not given and `color_by_error` is False.
        color_by_error (bool): Color points by residual severity (teal -> amber -> crimson)
            when `groups` is None. Defaults to True.
        show_details (bool): Draw +/-1 & +/-2 RMSE bands, OLS trendline, and compact stats box.
            Set False for tiny summary-card thumbnails. Defaults to True.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = _axes(ax, (4.6, 4.6))
    pairs = _pairs(y_true, y_pred, positive=log)
    if pairs.empty:
        tidy(ax, title)
        return ax.figure

    x_vals = pairs["true"].to_numpy(dtype=float)
    y_vals = pairs["pred"].to_numpy(dtype=float)
    err = np.log10(y_vals / x_vals) if log else (y_vals - x_vals)
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(abs_err))
    y_ref = np.log10(x_vals) if log else x_vals
    ss_tot = float(np.sum((y_ref - np.mean(y_ref)) ** 2))
    r2 = 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 0 else float("nan")

    if log:
        lo = 10 ** np.floor(np.log10(pairs.to_numpy().min()))
        hi = 10 ** np.ceil(np.log10(pairs.to_numpy().max()))
        fold_bands(ax, lo, hi)
    else:
        lo, hi = float(pairs.to_numpy().min()), float(pairs.to_numpy().max())
        pad = 0.04 * (hi - lo) if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad
        diag = np.array([lo, hi])
        if show_details and np.isfinite(rmse) and rmse > 0:
            ax.fill_between(diag, diag - rmse, diag + rmse, color="#CCFBF1", alpha=0.40, lw=0, zorder=0)
            ax.plot(diag, diag + 2 * rmse, color=MUTED, lw=0.75, ls="--", zorder=1)
            ax.plot(diag, diag - 2 * rmse, color=MUTED, lw=0.75, ls="--", zorder=1)
        ax.plot(diag, diag, color=BODY, lw=1.05, zorder=1)
        if show_details and len(pairs) >= 3 and np.std(x_vals) > 0:
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            ax.plot(diag, slope * diag + intercept, color=ACCENTS[1], lw=1.0, ls=(0, (4, 3)), alpha=0.75, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

    rasterize = len(pairs) > RASTERIZE_ABOVE
    if groups is None:
        if color_by_error and np.isfinite(rmse) and rmse > 0:
            # Sort so largest residuals draw on top and visually stand out
            order = np.argsort(abs_err)
            norm_cap = np.log10(5.0) if log else max(2.6 * rmse, 1e-9)
            severity = np.clip(abs_err[order] / norm_cap, 0.0, 1.0)
            sizes = np.where(severity >= 0.72, 18.0, 10.0) if show_details else 8.0
            ax.scatter(
                x_vals[order],
                y_vals[order],
                c=severity,
                cmap=_ERROR_CMAP,
                vmin=0.0,
                vmax=1.0,
                s=sizes,
                alpha=0.72,
                lw=0,
                zorder=2,
                rasterized=rasterize,
            )
        else:
            ax.scatter(x_vals, y_vals, color=color, s=9, alpha=0.7, lw=0, zorder=2, rasterized=rasterize)
    else:
        style = dict(s=10, alpha=0.72, lw=0, zorder=2, rasterized=rasterize)
        labels = pd.Series(np.asarray(groups)).reindex(pairs.index).fillna("unknown").astype(str)
        named = [label for label in labels.value_counts().index if label != "other"][: len(ACCENTS)]
        labels = labels.where(labels.isin(named), "other")
        for label, group_color in list(zip(named, ACCENTS)) + [("other", MUTED)]:
            hit = pairs[labels == label]
            if not hit.empty:
                ax.scatter(hit["true"], hit["pred"], color=group_color, label=label, **style)
        if show_details:
            ax.legend(frameon=False, fontsize=7.2, handletextpad=0.2, borderaxespad=0.2, loc="upper left")

    if show_details:
        if log:
            gmfe = 10**mae
            w2 = float(np.mean(abs_err <= np.log10(2.0)))
            stats_txt = f"GMFE {gmfe:.2f}\nWithin 2x {w2:.0%}\nn = {len(pairs):,}"
        else:
            r2_str = f"{r2:.2f}" if np.isfinite(r2) else "n/a"
            stats_txt = f"R² = {r2_str}\nRMSE = {rmse:.3g}\nMAE = {mae:.3g}\nn = {len(pairs):,}"
        # Keep clear of upper-left group legend when `groups` is present
        box_xy = (0.96, 0.05) if groups is not None else (0.04, 0.96)
        ha, va = ("right", "bottom") if groups is not None else ("left", "top")
        ax.text(
            box_xy[0],
            box_xy[1],
            stats_txt,
            transform=ax.transAxes,
            fontsize=6.9,
            color=INK,
            ha=ha,
            va=va,
            linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=RULE, alpha=0.88, lw=0.7),
            zorder=5,
        )

    suffix = f" ({unit})" if unit else ""
    ax.set_xlabel(f"Measured{suffix}", fontsize=8.5)
    ax.set_ylabel(f"Predicted{suffix}", fontsize=8.5)
    tidy(ax, title)
    return ax.figure


def residuals(
    y_true,
    y_pred,
    log: bool = False,
    unit: Optional[str] = None,
    bins: int = 30,
    title: str = "",
    color: str = ACCENTS[0],
    ax=None,
):
    """Distribution of the prediction error, with tail bars color-coded and zero/median/2-sigma marked.

    Args:
        y_true: Measured values.
        y_pred: Predicted values, aligned with `y_true`.
        log (bool): Plot log10(predicted / measured) rather than predicted - measured, for
            positive quantities. Defaults to False.
        unit (Optional[str]): Unit shown in the axis label (ignored when `log`).
        bins (int): Histogram bins. Defaults to 30.
        title (str): Left-aligned axes title.
        color (str): Core bar colour.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = _axes(ax, (4.6, 3.2))
    pairs = _pairs(y_true, y_pred, positive=log)
    if pairs.empty:
        tidy(ax, title, grid="y")
        return ax.figure

    error = np.log10(pairs["pred"] / pairs["true"]) if log else pairs["pred"] - pairs["true"]
    _, edges, patches = ax.hist(error, bins=bins, color=color, alpha=0.85, lw=0)

    # Color moderate and extreme residual tail bars in amber/crimson
    sigma = float(np.sqrt(np.mean(error**2)))
    warn_cut = np.log10(2.0) if log else 1.5 * sigma
    high_cut = np.log10(3.0) if log else 2.0 * sigma
    for left, right, patch in zip(edges[:-1], edges[1:], patches):
        mid = abs(0.5 * (left + right))
        if mid >= high_cut:
            patch.set_facecolor(ACCENTS[3])
        elif mid >= warn_cut:
            patch.set_facecolor("#D97706")

    ax.axvline(0, color=BODY, lw=1.05)
    ax.axvline(float(error.median()), color=ACCENTS[1], lw=1.0, ls="--")
    if np.isfinite(high_cut) and high_cut > 0:
        for sign in (-1.0, 1.0):
            ax.axvline(sign * high_cut, color=MUTED, lw=0.75, ls=":")

    label = "log10(predicted / measured)" if log else "Predicted - measured" + (f" ({unit})" if unit else "")
    ax.set_xlabel(label, fontsize=8.5)
    ax.set_ylabel("Rows", fontsize=8.5)
    tidy(ax, title, grid="y")
    return ax.figure


def residual_triage_scatter(analysis: "ResidualAnalysis", title: str = "", unit: Optional[str] = None, ax=None):
    """Predicted vs measured scatter colored by high-residual root-cause category (HTG, duplicate, OOD)."""
    ax = _axes(ax, (4.6, 4.2))
    rows = analysis.rows
    if rows.empty:
        tidy(ax, title)
        return ax.figure

    x = rows[analysis.target].to_numpy(dtype=float)
    y = rows[analysis.prediction].to_numpy(dtype=float)
    cat = rows["category"].to_numpy()
    if analysis.log:
        pos = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        x, y, cat = x[pos], y[pos], cat[pos]
        lo = 10 ** np.floor(np.log10(min(x.min(), y.min())))
        hi = 10 ** np.ceil(np.log10(max(x.max(), y.max())))
        fold_bands(ax, lo, hi)
    else:
        fin = np.isfinite(x) & np.isfinite(y)
        x, y, cat = x[fin], y[fin], cat[fin]
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        pad = 0.04 * (hi - lo) if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

    ok = cat == "ok"
    if ok.any():
        ax.scatter(
            x[ok],
            y[ok],
            s=14,
            color=ACCENTS[1],
            alpha=0.22,
            edgecolor="none",
            zorder=2,
            rasterized=len(x) > RASTERIZE_ABOVE,
        )

    handles = []
    for name, cat_color, marker, label in RESIDUAL_STYLE:
        m = cat == name
        if m.any():
            sc = ax.scatter(
                x[m],
                y[m],
                s=38,
                color=cat_color,
                marker=marker,
                edgecolor="white",
                lw=0.6,
                alpha=0.92,
                zorder=4,
                label=label,
                rasterized=int(m.sum()) > RASTERIZE_ABOVE,
            )
            handles.append(sc)

    if handles:
        ax.legend(frameon=False, fontsize=6.8, loc="upper left", handletextpad=0.25, borderpad=0.2)
    suffix = f" ({unit})" if unit else ""
    ax.set_xlabel(f"Measured {analysis.target}{suffix}", fontsize=8.2, color=BODY)
    ax.set_ylabel(f"Predicted{suffix}", fontsize=8.2, color=BODY)
    tidy(ax, title)
    return ax.figure


def error_vs_similarity(analysis: "ResidualAnalysis", title: str = "", ax=None):
    """Absolute prediction error vs nearest-neighbor similarity, with a binned median trend curve."""
    ax = _axes(ax, (4.2, 3.0))
    rows = analysis.rows
    if rows.empty:
        tidy(ax, title)
        return ax.figure

    err_col = analysis.summary.get("err_col", "error")
    sim = rows["nn_sim"].to_numpy(dtype=float)
    abs_err = np.abs(rows[err_col].to_numpy(dtype=float))
    cat = rows["category"].to_numpy()
    fin = np.isfinite(sim) & np.isfinite(abs_err)
    sim, abs_err, cat = sim[fin], abs_err[fin], cat[fin]

    ok = cat == "ok"
    if ok.any():
        ax.scatter(
            sim[ok],
            abs_err[ok],
            s=10,
            color=ACCENTS[1],
            alpha=0.20,
            lw=0,
            zorder=2,
            rasterized=len(sim) > RASTERIZE_ABOVE,
        )
    for name, cat_color, marker, _ in RESIDUAL_STYLE:
        m = cat == name
        if m.any():
            ax.scatter(
                sim[m],
                abs_err[m],
                s=24,
                color=cat_color,
                marker=marker,
                edgecolor="white",
                lw=0.4,
                alpha=0.88,
                zorder=4,
                rasterized=int(m.sum()) > RASTERIZE_ABOVE,
            )

    # Binned median error curve across similarity bins
    if len(sim) >= 20:
        edges = np.linspace(float(np.percentile(sim, 2)), float(np.percentile(sim, 98)), 9)
        bx, by = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            mask = (sim >= a) & (sim <= b)
            if mask.sum() >= 5:
                bx.append(float(np.median(sim[mask])))
                by.append(float(np.median(abs_err[mask])))
        if len(bx) >= 2:
            ax.plot(bx, by, color=INK, lw=1.6, marker="o", ms=3.5, zorder=5, label="Binned median |err|")

    cutoff = float(analysis.summary.get("high_z", 2.0)) * float(analysis.summary.get("sigma", 0.0))
    if np.isfinite(cutoff) and cutoff > 0:
        ax.axhline(cutoff, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.axvline(0.40, color=ACCENTS[0], lw=0.75, ls=":", zorder=1)

    ax.set_xlabel("Nearest-neighbor similarity (1-NN)", fontsize=8.0, color=BODY)
    ax.set_ylabel("|log10 fold|" if analysis.log else "|Error|", fontsize=8.0, color=BODY)
    tidy(ax, title)
    return ax.figure


def error_vs_htg(analysis: "ResidualAnalysis", title: str = "", ax=None):
    """Absolute prediction error vs nearest-neighbor target jump (HTG cliff diagnostic)."""
    ax = _axes(ax, (4.2, 3.0))
    rows = analysis.rows
    if rows.empty:
        tidy(ax, title)
        return ax.figure

    err_col = analysis.summary.get("err_col", "error")
    jump = rows["nn_target_diff"].to_numpy(dtype=float)
    abs_err = np.abs(rows[err_col].to_numpy(dtype=float))
    cat = rows["category"].to_numpy()
    fin = np.isfinite(jump) & np.isfinite(abs_err)
    jump, abs_err, cat = jump[fin], abs_err[fin], cat[fin]

    # Shade the upper-right HTG cliff quadrant subtly
    sigma = float(analysis.summary.get("sigma", 0.0))
    high_cut = float(analysis.summary.get("high_z", 2.0)) * sigma
    jump_cut = 1.5 * sigma
    if len(jump) and np.isfinite(high_cut) and high_cut > 0:
        xmax = max(float(np.percentile(jump, 99.5)) * 1.08, jump_cut * 1.5)
        ymax = max(float(np.percentile(abs_err, 99.5)) * 1.08, high_cut * 1.5)
        ax.axvspan(jump_cut, xmax, ymin=min(high_cut / ymax, 0.99), ymax=1.0, color=PANEL, alpha=0.8, zorder=0)
        ax.axvline(jump_cut, color=ACCENTS[3], lw=0.75, ls=":", zorder=1)
        ax.axhline(high_cut, color=MUTED, lw=0.8, ls="--", zorder=1)

    ok = cat == "ok"
    if ok.any():
        ax.scatter(
            jump[ok],
            abs_err[ok],
            s=10,
            color=ACCENTS[1],
            alpha=0.20,
            lw=0,
            zorder=2,
            rasterized=len(jump) > RASTERIZE_ABOVE,
        )
    for name, cat_color, marker, _ in RESIDUAL_STYLE:
        m = cat == name
        if m.any():
            ax.scatter(
                jump[m],
                abs_err[m],
                s=24,
                color=cat_color,
                marker=marker,
                edgecolor="white",
                lw=0.4,
                alpha=0.88,
                zorder=4,
                rasterized=int(m.sum()) > RASTERIZE_ABOVE,
            )

    ax.set_xlabel("|Target - 1-NN target| (local jump)", fontsize=8.0, color=BODY)
    ax.set_ylabel("|log10 fold|" if analysis.log else "|Error|", fontsize=8.0, color=BODY)
    tidy(ax, title)
    return ax.figure


def breakout_bars(
    values: pd.Series,
    reference: Optional[float] = None,
    xlabel: str = "",
    title: str = "",
    color: str = ACCENTS[0],
    ax=None,
):
    """One metric per group as horizontal bars, each labelled with its value.

    Args:
        values (pd.Series): The metric, indexed by group, drawn top to bottom in the order given.
        reference (Optional[float]): A value to mark across every bar, e.g. the metric over all rows.
        xlabel (str): Axis label, normally the metric name.
        title (str): Left-aligned axes title.
        color (str): Bar colour.
        ax: Axes to draw on. Defaults to a new figure.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    ax = _axes(ax, (4.6, 0.6 + 0.28 * len(values)))
    positions = np.arange(len(values))[::-1]
    bars = ax.barh(positions, values.to_numpy(dtype=float), color=color, alpha=0.85, lw=0, height=0.62)
    ax.bar_label(bars, labels=[f"{v:.3g}" for v in values], padding=3, fontsize=7.5, color=BODY)
    if reference is not None:
        ax.axvline(reference, color=BODY, lw=1.0, ls="--")
    ax.set_yticks(positions, [str(label) for label in values.index])
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.margins(x=0.12)
    tidy(ax, title, grid="x")
    return ax.figure
