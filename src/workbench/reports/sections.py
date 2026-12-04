"""Report sections: each turns an analysis result into pages, plus the detail frames behind them.

A section's pages show counts and a few example rows; its frames hold every row, and the
Report publishes them so a reader can look the rest up.
"""

import textwrap
from typing import TYPE_CHECKING, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from workbench.reports.paginator import LABEL, TABLE_HEAD, TABLE_ROW, Paginator, Panel
from workbench.reports.report import Report, Section, Summary
from workbench.utils.metrics_utils import performance_breakout
from workbench.utils.archive import Archive, ArchiveRead
from workbench.utils.pandas_utils import DataQuality, KeyedComparison, NoiseFloor
from workbench.utils.plots import data as data_charts
from workbench.utils.plots import performance as charts
from workbench.utils.plots import report as pages

if TYPE_CHECKING:
    from workbench.algorithms.models.model_readiness import ModelReadiness
    from workbench.algorithms.models.residual_analysis import ResidualAnalysis
    from workbench.utils.data_quality.bateman import BatemanQuality

# Table sampling rule: show every row when a table holds at most SHOW_ALL_MAX rows;
# when it holds more, show EXAMPLE_ROWS and point to the full published frame in DFStore.
SHOW_ALL_MAX = 15
EXAMPLE_ROWS = 10

# Columns whose outliers get a box plot on the data quality page
OUTLIER_BOXES = 3

# Beside the box plots: where they start, the pitch between them, and the most findings listed
BOXES_X, BOX_PITCH, FINDINGS_BESIDE_BOXES = 0.58, 0.115, 12

# A noise floor's spread is said to move with the value at a Spearman correlation this far from zero
NOISE_TREND = 0.3

# Columns shown beside the key in a one-sided example table
EXTRA_COLUMNS = 3

SETS_DIFFER = "several rows share a key, and the two sides do not hold the same values"

# How a repeated key was judged, by `compare_keyed`'s `repeats`
REPEATS = {
    "exact": "agree when both sides hold the same rows: the same count with the same values",
    "values": "agree when every value is on both sides, however many rows carry it",
}

METRIC_NOTES = (
    "R2 is the share of the target's variance the predictions explain. RMSE and MAE are in target units; "
    "RMSE weights large misses more. Spearman scores ranking alone."
)
LOG_METRIC_NOTES = (
    "R2, RMSE, MAE and Spearman are computed on log10 values, over the rows where measured and predicted are "
    "both positive. GMFE is the typical fold miss (1.5 means off by 50% in either direction), and within 2x "
    "is the share of predictions between half and double the measured value; 3x and 10x likewise."
)

# Fold bands reported for a positive quantity
FOLDS = ("2x", "3x", "10x")


def _num(value) -> str:
    """A cell as text: three significant figures for a float, blank for a missing value."""
    if value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return ""
    return f"{value:.3g}" if isinstance(value, (float, np.floating)) else str(value)


def _is_number(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _clip(value, width: int) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def _table_limit(n: int, cap: int = EXAMPLE_ROWS, show_all_max: int = SHOW_ALL_MAX) -> int:
    """Show all rows when a table has at most `show_all_max` rows; otherwise cap at `cap`."""
    return n if n <= show_all_max else cap


def _rows(df: pd.DataFrame, columns: List[str], limit: Optional[int] = None, width: int = 28) -> List[List[str]]:
    take = _table_limit(len(df)) if limit is None else limit
    return [[_clip(_num(v), width) for v in row] for row in df[columns].head(take).itertuples(index=False)]


def _sample_warning_rows(behind: pd.DataFrame) -> pd.DataFrame:
    """Apply the 15/10 rule to warning example rows, preferring non-missing checks and mixing groups round-robin."""
    limit = _table_limit(len(behind))
    if len(behind) <= limit:
        return behind
    # Put high-signal row defects (duplicate_key, unparseable, non_finite) ahead of blank missing-value rows
    ordered = behind.assign(_is_missing=(behind["check"] == "missing").astype(int)).sort_values(
        "_is_missing", kind="stable"
    )
    groups = [
        grp.drop(columns="_is_missing") for _, grp in ordered.groupby(["check", "column"], sort=False, dropna=False)
    ]
    picked = []
    pos = 0
    while len(picked) < limit:
        added = False
        for grp in groups:
            if pos < len(grp):
                picked.append(grp.iloc[pos])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        pos += 1
    return pd.DataFrame(picked)


# High-residual neighborhood/HTG category styling matching `residual_triage_scatter`:
# (category, label, accent_color, tint_fill, border_color, key_blurb, section_blurb)
RESIDUAL_META = [
    (
        "htg_cliff",
        "HTG cliff",
        pages.ACCENTS[3],
        "#FDF2F4",
        "#F3C6CF",
        "Close neighbor with a steep target jump (activity cliff)",
        "High residual on a compound whose close structural neighbor carries a sharply different target "
        "(High Target Gradient / activity cliff) — small structural changes drive large target shifts.",
    ),
    (
        "duplicate_conflict",
        "Duplicate",
        pages.ACCENTS[2],
        "#FEF7EC",
        "#F4D5A6",
        "Coincident structure/features with conflicting targets",
        "High residual where an identical fingerprint/feature vector carries a conflicting measured value — "
        "irreducible label contradiction (check replicates, stereochemistry, or assay conditions).",
    ),
    (
        "neighbor_outlier",
        "Nbr outlier",
        pages.ACCENTS[4],
        "#F5F2FD",
        "#D7C8F6",
        "Measured value disagrees with a tight neighbor pocket",
        "High residual where close neighbors agree tightly and the model's prediction tracks the neighbors — "
        "strong candidate for a measurement, unit, or curation error on this compound.",
    ),
    (
        "isolated_ood",
        "Isolated OOD",
        pages.ACCENTS[0],
        "#EFF8F7",
        "#BBE2DD",
        "Low similarity to nearest neighbor (sparse domain)",
        "High residual on an isolated compound with weak nearest-neighbor support — "
        "extrapolation outside the model's training domain rather than a local data defect.",
    ),
    (
        "model_error",
        "Model error",
        "#475569",
        "#F6F7F9",
        "#DCE1E7",
        "Smooth, well-supported neighborhood (modeling headroom)",
        "High residual inside a dense, smooth neighborhood where neither HTG cliffs, duplicates, nor OOD "
        "explain the miss — genuine headroom for richer features or model capacity.",
    ),
]


def _high_residual_analysis(
    flow: Paginator,
    analysis: "ResidualAnalysis",
    high_frame: str,
    unit: Optional[str] = None,
) -> None:
    """High-residual & neighborhood (HTG) subsection inside Model Performance."""
    s = analysis.summary
    counts = s.get("counts", {})
    n_high = int(s.get("n_high", 0))
    n_rows = int(s.get("n_rows", 0))
    pct_high = float(s.get("pct_high", 0.0))

    flow.heading("High-residual & neighborhood analysis", keep=0.56)

    tiles = [
        ("High residuals", f"{n_high:,} ({pct_high:.1f}%)"),
        ("HTG cliffs", f"{counts.get('htg_cliff', 0):,}"),
        ("Duplicates", f"{counts.get('duplicate_conflict', 0):,}"),
        ("Isolated OOD", f"{counts.get('isolated_ood', 0):,}"),
    ]
    htg_ratio = s.get("htg_enrichment")
    if htg_ratio is not None and np.isfinite(htg_ratio):
        tiles.append(("HTG jump ratio", f"{htg_ratio:.1f}x"))
    conf_hi, conf_ok = s.get("median_conf_high"), s.get("median_conf_ok")
    if conf_hi is not None and conf_ok is not None and np.isfinite(conf_hi) and np.isfinite(conf_ok):
        tiles.append(("Conf (miss/ok)", f"{conf_hi:.2f} / {conf_ok:.2f}"))
    flow.tiles(tiles)

    flow.para(f"{analysis.verdict}. {analysis.summary_text()}", size=8.4)
    flow.para(
        f"Neighborhood space: {analysis.space_label}. High residuals are rows with |z| >= {s.get('high_z', 2.0):.1f}; "
        "HTG (High Target Gradient) measures the normalized target jump to the nearest distinct neighbor.",
        size=7.4,
        color=pages.MUTED,
    )

    # Hero color-coded high-residual scatter + 4-card category key beside it
    above, hero_h, below_pad = 0.022, 0.315, 0.042

    def draw_hero_residuals(fig, y):
        top = y - above
        bot = top - hero_h
        ax = fig.add_axes([0.13, bot, 0.515, hero_h])
        charts.residual_triage_scatter(analysis, title="High-residual root-cause triage", unit=unit, ax=ax)

        kx0, kx1 = 0.675, pages.R
        key_cats = RESIDUAL_META[:4]
        card_gap = 0.011
        card_h = (hero_h - card_gap * (len(key_cats) - 1)) / len(key_cats)
        for idx, (cat_key, label, accent, tint, border, blurb, _) in enumerate(key_cats):
            cnt = int(counts.get(cat_key, 0))
            cy1 = top - idx * (card_h + card_gap)
            cy0 = cy1 - card_h
            active = cnt > 0
            pages.panel(
                fig,
                kx0,
                cy0,
                kx1,
                cy1,
                fill=tint if active else pages.PANEL,
                edge=border if active else pages.RULE,
            )
            fig.add_artist(
                Line2D(
                    [kx0 + 0.0045, kx0 + 0.0045],
                    [cy0 + 0.006, cy1 - 0.006],
                    color=accent if active else pages.MUTED,
                    lw=3.0,
                    solid_capstyle="round",
                    transform=fig.transFigure,
                )
            )
            pages.badge(fig, kx0 + 0.014, cy1 - 0.009, label, accent if active else pages.MUTED)
            fig.text(
                kx1 - 0.012,
                cy1 - 0.0166,
                f"{cnt:,}",
                fontsize=11.5,
                color=accent if active else pages.MUTED,
                ha="right",
                va="center",
            ).set(fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT)
            pages.para(
                fig,
                cy1 - 0.032,
                blurb,
                size=7.3,
                width=31,
                lead=0.0135,
                color=pages.BODY if active else pages.MUTED,
                x=kx0 + 0.014,
                gap=0.0,
            )
        return bot - below_pad

    flow.block(above + hero_h + below_pad, draw_hero_residuals)

    # Side-by-side neighborhood diagnostics: Error vs 1-NN Similarity + Error vs Local Target Jump (HTG)
    sim_hi, sim_ok = s.get("median_sim_high"), s.get("median_sim_ok")
    if (
        sim_hi is not None
        and sim_ok is not None
        and np.isfinite(sim_hi)
        and np.isfinite(sim_ok)
        and sim_hi < sim_ok - 0.05
    ):
        sim_title = f"Errors rise in sparser space (1-NN {sim_hi:.2f} vs {sim_ok:.2f})"
    else:
        sim_title = "Error vs nearest-neighbor similarity"

    if htg_ratio is not None and np.isfinite(htg_ratio) and htg_ratio >= 1.3:
        htg_title = f"Misses cluster on {htg_ratio:.1f}x steeper target jumps"
    else:
        htg_title = "Error vs nearest-neighbor target jump (HTG)"

    flow.charts(
        0.23,
        Panel(0.10, 0.37, lambda ax: charts.error_vs_similarity(analysis, title=sim_title, ax=ax)),
        Panel(0.56, 0.37, lambda ax: charts.error_vs_htg(analysis, title=htg_title, ax=ax)),
        above=0.04,
        below=0.055,
    )

    # Color-coded breakdown tables for each non-empty high-residual category
    if analysis.high_residuals.empty:
        flow.para("No high-residual compounds were flagged beyond the residual threshold.", size=8.6, color=pages.MUTED)
        return

    err_col = s.get("err_col", "error")
    tcols = list(analysis.key_cols) + [
        analysis.target,
        analysis.prediction,
        err_col,
        "nn_sim",
        "nn_target",
        "htg_score",
    ]
    if "confidence" in analysis.high_residuals.columns:
        tcols.append("confidence")

    for cat_key, label, accent, tint, border, _, desc in RESIDUAL_META:
        cat_df = analysis.high_residuals[analysis.high_residuals["category"] == cat_key]
        if cat_df.empty:
            continue
        shown_rows = _rows(cat_df, tcols, width=20)
        desc_lines = textwrap.wrap(desc, 108)
        banner_h = 0.033 + len(desc_lines) * 0.0145 + 0.007
        needed = banner_h + 0.008 + TABLE_HEAD + min(len(shown_rows), 3) * TABLE_ROW
        if not flow._fits(needed):
            flow.turn()

        pct = 100.0 * len(cat_df) / max(n_rows, 1)
        count_str = f"{len(cat_df):,} {'row' if len(cat_df) == 1 else 'rows'} ({pct:.1f}%)"

        def draw_banner(
            fig,
            y,
            _h=banner_h,
            _tint=tint,
            _border=border,
            _accent=accent,
            _label=label,
            _count=count_str,
            _lines=desc_lines,
        ):
            pages.panel(fig, pages.L, y - _h, pages.R, y, fill=_tint, edge=_border)
            fig.add_artist(
                Line2D(
                    [pages.L + 0.0045, pages.L + 0.0045],
                    [y - _h + 0.006, y - 0.006],
                    color=_accent,
                    lw=3.4,
                    solid_capstyle="round",
                    transform=fig.transFigure,
                )
            )
            tx = pages.L + 0.018
            right = pages.badge(fig, tx, y - 0.009, _label, _accent)
            fig.text(right + 0.012, y - 0.0166, _count, fontsize=8.8, color=pages.INK, va="center").set(
                fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT
            )
            pages.para(
                fig,
                y - 0.032,
                "\n".join(_lines),
                size=8.3,
                width=112,
                lead=0.0145,
                color=pages.BODY,
                x=tx,
                gap=0.0,
            )
            return y - _h - 0.008

        flow.block(banner_h + 0.008, draw_banner)
        flow.table(tcols, shown_rows)
        if len(cat_df) > SHOW_ALL_MAX:
            loc = flow.report.location(high_frame)
            note = f"Showing the first {len(shown_rows):,} of {len(cat_df):,} {label.lower()} rows."
            if loc:
                note += f" Full high-residual table: DFStore {loc}"
            flow.para(note, size=8.0, color=pages.MUTED)
        flow.gap(0.010)

    flow.where(high_frame, len(analysis.high_residuals))


def performance(
    df: pd.DataFrame,
    target: str,
    prediction: str = "prediction",
    by: Optional[str] = None,
    key: Union[str, List[str], None] = None,
    log: bool = False,
    unit: Optional[str] = None,
    name: str = "performance",
    about: Optional[str] = None,
    smiles_col: Optional[str] = "smiles",
    features: Optional[List[str]] = None,
    residual_diagnostics: bool = True,
) -> Section:
    """Model performance: metrics and charts, where the model misses, and high-residual HTG analysis.

    Args:
        df (pd.DataFrame): Predictions, with the target and prediction columns.
        target (str): Measured value column.
        prediction (str): Predicted value column. Defaults to "prediction".
        by (Optional[str]): Column to break performance out on, e.g. "project".
        key (Union[str, List[str], None]): Column(s) identifying a row, shown beside the
            largest errors. Defaults to the index.
        log (bool): The target is a positive quantity: log axes and fold-error metrics.
            Defaults to False.
        unit (Optional[str]): Target unit for axis labels.
        name (str): Prefix for this section's frames. Defaults to "performance".
        about (Optional[str]): The model or endpoint scored, by the name the report uses for it.
            The report's notes on it are shown at the top of the page.
        smiles_col (Optional[str]): SMILES column used for neighborhood & HTG high-residual
            diagnostics when present in ``df``. Defaults to ``"smiles"``.
        features (Optional[List[str]]): Numeric feature columns used for feature-space
            neighborhood diagnostics when SMILES is absent.
        residual_diagnostics (bool): Run neighborhood & HTG high-residual analysis when SMILES
            or ``features`` are available. Defaults to True.

    Returns:
        Section: Pages, summary card, and frames `<name>_rows`, `<name>_breakout`, plus
            `<name>_high_residuals` and `<name>_neighborhood` when residual diagnostics run.
    """
    key_cols = [key] if isinstance(key, str) else list(key or [])
    breakout = performance_breakout(df, target, by=by, prediction_col=prediction, log=log)
    overall = breakout.iloc[0]

    if int(overall["support"]) == 0:
        raise ValueError(f"No row has both '{target}' and '{prediction}' to score")
    detail = df[list(dict.fromkeys(key_cols + ([by] if by else []) + [target, prediction]))].copy()
    if not key_cols:
        detail.insert(0, "index", df.index)
    if log:
        positive = (detail[target] > 0) & (detail[prediction] > 0)
        detail["log10_fold"] = np.log10((detail[prediction] / detail[target]).where(positive))
        error = "log10_fold"
    else:
        detail["error"] = detail[prediction] - detail[target]
        error = "error"
    detail = detail.sort_values(error, key=abs, ascending=False, na_position="last", kind="stable")
    rows_frame, breakout_frame = f"{name}_rows", f"{name}_breakout"
    high_frame, neighborhood_frame = f"{name}_high_residuals", f"{name}_neighborhood"

    # Run neighborhood / HTG high-residual analysis when SMILES or features are available
    res_analysis = None
    if residual_diagnostics:
        from workbench.algorithms.models.residual_analysis import residual_analysis

        res_analysis = residual_analysis(
            df,
            target,
            prediction=prediction,
            key=key,
            smiles_col=smiles_col,
            features=features,
            log=log,
        )

    about = [about] if about else []

    def build(report: Report):
        flow = Paginator(report, f"Model performance: {target}", f"{int(overall['support']):,} rows scored.")
        flow.notes(about)
        stats = [("R2", _num(overall["r2"])), ("RMSE", _num(overall["rmse"])), ("MAE", _num(overall["mae"]))]
        stats += [("Spearman", _num(overall["spearmanr"])), ("Rows", f"{int(overall['support']):,}")]
        if log:
            stats += [("GMFE", _num(overall["gmfe"]))]
            stats += [(f"Within {fold}", f"{overall[f'within_{fold}']:.0%}") for fold in FOLDS]
        flow.tiles(stats)
        flow.para(LOG_METRIC_NOTES if log else METRIC_NOTES, size=8.6)

        scatter_title = (
            f"Predicted vs measured ({overall['within_2x']:.0%} within 2x)" if log else "Predicted vs measured"
        )
        groups = df[by] if by else None
        median = detail[error].median()
        flow.charts(
            0.33,
            Panel(
                0.10,
                0.37,
                lambda ax: charts.pred_vs_actual(
                    df[target], df[prediction], groups=groups, log=log, unit=unit, title=scatter_title, ax=ax
                ),
            ),
            Panel(
                0.58,
                0.35,
                lambda ax: charts.residuals(
                    df[target], df[prediction], log=log, unit=unit, title=f"Median error {median:+.3g}", ax=ax
                ),
            ),
            above=0.07,
            below=0.06,
        )

        flow.heading("Where the model misses")
        if by:
            metric = "gmfe" if log else "mae"
            within = [f"within_{fold}" for fold in FOLDS]
            columns = ["group", "support", "r2", "rmse"] + (["gmfe"] + within if log else ["mae"])
            shown = breakout.assign(**{c: breakout[c].map("{:.0%}".format) for c in within}) if log else breakout
            flow.label(f"By {by}")
            flow.table(columns, _rows(shown, columns, limit=len(shown)), hl_row=0)
            scores = breakout.iloc[1:].set_index("group")[metric]
            worst = scores.idxmax() if len(scores) else ""
            bars_title = f"{worst} has the highest {metric.upper()}"
            flow.charts(
                0.026 * len(scores) + 0.02,
                Panel(
                    0.24,
                    0.50,
                    lambda ax: charts.breakout_bars(scores, overall[metric], metric.upper(), bars_title, ax=ax),
                ),
                below=0.06,
            )
            flow.where(breakout_frame, len(breakout))
        flow.label("Largest errors")
        columns = list(detail.columns)
        flow.table(columns, _rows(detail, columns), frame=rows_frame, count=len(detail))

        if res_analysis is not None:
            _high_residual_analysis(flow, res_analysis, high_frame, unit=unit)
        return flow.figs

    if log:
        headline = f"{overall['within_2x']:.0%} of {target} predictions are within 2x of the measured value."
        stats = [("GMFE", _num(overall["gmfe"])), ("Within 3x", f"{overall['within_3x']:.0%}")]
    else:
        headline = f"Predictions explain {overall['r2']:.0%} of the variance in {target}."
        stats = [("RMSE", _num(overall["rmse"])), ("MAE", _num(overall["mae"]))]
    if by and len(breakout) > 2:
        metric = "gmfe" if log else "mae"
        headline += f" {breakout.iloc[1:].set_index('group')[metric].idxmax()} is the weakest {by}."
    stats += [("Spearman", _num(overall["spearmanr"])), ("Rows", f"{int(overall['support']):,}")]
    card = Summary(
        "Model performance",
        headline,
        stats,
        lambda ax: charts.pred_vs_actual(
            df[target], df[prediction], groups=df[by] if by else None, log=log, show_details=False, ax=ax
        ),
        hero=(f"{overall['within_2x']:.0%}", "within 2x") if log else (f"{overall['r2']:.2f}", "R2"),
    )
    frames = {rows_frame: detail, breakout_frame: breakout}
    if res_analysis is not None:
        frames[high_frame] = res_analysis.high_residuals
        frames[neighborhood_frame] = res_analysis.rows
    return Section(pages=[build], frames=frames, summary=card, about=about)


def data_quality(
    result: DataQuality,
    title: str = "Data quality",
    name: str = "quality",
    about: Optional[str] = None,
) -> Section:
    """Data quality: the findings, the target's noise floor, then example rows for each warning.

    Args:
        result (DataQuality): Output of `pandas_utils.data_quality`.
        title (str): Page headline. Defaults to "Data quality".
        name (str): Prefix for this section's frames. Defaults to "quality".
        about (Optional[str]): The artifact the frame came from, by the name the report uses
            for it. The report's notes on that artifact are shown at the top of the page.

    Returns:
        Section: One or two pages, and the frames `<name>_findings`, `<name>_rows` (every
            offending cell) and, with a noise floor, `<name>_replicates` (every replicated key).
    """
    findings, rows = result.findings, result.rows
    key_cols = [c for c in rows.columns if c not in ("check", "column", "value")]
    warnings = int((findings["severity"] == "warn").sum())
    minor = int((findings["severity"] == "info").sum())
    about = [about] if about else []
    flagged = int(findings["count"].sum())
    per_column = data_charts.quality_counts(result).sum(axis=1)
    findings_frame, rows_frame = f"{name}_findings", f"{name}_rows"
    counted = [(warnings, "warning", "warnings"), (minor, "minor finding", "minor findings")]
    verdict = " and ".join(f"{count} {one if count == 1 else many}" for count, one, many in counted) + "."
    verdict = verdict if warnings or minor else "No problems found."

    # Only some warnings have rows behind them (target checks describe the column as a whole).
    # Also skip 100%-missing columns from the per-row sample table: listing 10 blank IDs for an
    # entirely empty column adds pages of noise and hides real row-level defects like duplicates.
    warn_findings = findings[findings["severity"] == "warn"]
    all_missing = (warn_findings["check"] == "missing") & warn_findings["value"].astype(str).str.contains(
        "(100.0%)", regex=False
    )
    warned = warn_findings.loc[~all_missing, ["check", "column"]]
    behind = rows.merge(warned, on=["check", "column"])
    has_examples = not behind.empty
    noise = result.noise
    readiness = result.readiness
    replicates_frame = f"{name}_replicates"
    readiness_findings_frame = f"{name}_readiness_findings"
    readiness_probes_frame = f"{name}_readiness_probes"
    readiness_rows_frame = f"{name}_readiness_rows"
    readiness_suspects_frame = f"{name}_readiness_suspects"
    readiness_meta_frame = f"{name}_readiness_metadata"
    readiness_variogram_frame = f"{name}_readiness_variogram"

    def build(report: Report):
        flow = Paginator(report, title, verdict)
        flow.notes(about)
        if findings.empty:
            if noise is not None:
                _noise_floor(flow, noise, replicates_frame)
            if readiness is not None:
                _model_readiness(
                    flow,
                    readiness,
                    readiness_findings_frame,
                    readiness_rows_frame,
                    readiness_meta_frame,
                    noise=noise,
                )
            return flow.figs
        boxed = list(result.boxes["column"].head(OUTLIER_BOXES))
        shown = findings.drop(columns="count").fillna("")
        if not boxed:  # the findings take the page's width, with their detail
            shown = shown.assign(detail=shown["detail"].map(lambda d: _clip(d, 50)))
            columns = ["check", "column", "severity", "value", "detail"]
            flow.label("Findings, worst first")
            flow.table(columns, _rows(shown, columns, width=60), frame=findings_frame, count=len(findings))
        else:  # the findings on the left, a box per column with outliers on the right
            columns = ["check", "column", "severity", "value"]
            cap_beside = _table_limit(len(shown), cap=EXAMPLE_ROWS, show_all_max=FINDINGS_BESIDE_BOXES)
            listed = _rows(shown, columns, limit=cap_beside, width=24)
            box_height = 0.2

            def beside(fig, y):
                pages.sec(fig, y, "Findings, worst first")
                below = pages.table(fig, y - LABEL, columns, listed, x1=BOXES_X - 0.04)
                for place, column in enumerate(boxed):
                    ax = fig.add_axes([BOXES_X + 0.03 + BOX_PITCH * place, y - 0.02 - box_height, 0.07, box_height])
                    data_charts.outlier_box(result, column, _clip(column, 12), ax=ax)
                return min(below, y - 0.02 - box_height - 0.06)

            table_height = LABEL + TABLE_HEAD + len(listed) * TABLE_ROW
            flow.block(max(table_height, 0.02 + box_height + 0.06), beside)
            flow.where(findings_frame, len(findings), shown=len(listed))
        if noise is not None:
            _noise_floor(flow, noise, replicates_frame)
        if readiness is not None:
            _model_readiness(
                flow,
                readiness,
                readiness_findings_frame,
                readiness_rows_frame,
                readiness_meta_frame,
                noise=noise,
            )
        if has_examples:
            picks = _sample_warning_rows(behind)
            columns = ["check", "column"] + key_cols + ["value"]
            flow.heading("Rows to look at")
            # Say rows were held back only when warnings hold more rows than are shown
            held_back = len(picks) < len(behind)
            cells = _rows(picks.fillna(""), columns, limit=len(picks), width=90)
            flow.table(columns, cells, frame=rows_frame, count=len(rows), sample=held_back)
        return flow.figs

    headline = verdict
    if len(per_column):
        top_col, top_count = per_column.index[0], int(per_column.iloc[0])
        if top_count == int(per_column.max()):
            headline += f" {top_col} has the most flagged rows ({top_count:,})."
        else:
            headline += f" Largest warning: {top_col} ({top_count:,} rows)."
    if readiness is not None:
        headline += f" Model readiness: {readiness.verdict}."
    has_noise = noise is not None and noise.groups
    stats = [("Warnings", warnings), ("Minor", minor)]
    if not (has_noise and readiness is not None):
        stats.append(("Cells flagged", f"{flagged:,}"))
    if has_noise:
        stats.append(("Noise floor", f"{noise.fold:.2g}x" if noise.log else f"SD {noise.sd:.3g}"))
    if readiness is not None:
        stats.append(("XGB R²", _num(readiness.xgb_r2)))
    card = Summary(
        title,
        headline,
        stats,
        (lambda ax: data_charts.quality_list(result, most=4, ax=ax)) if len(per_column) else None,
        hero=(str(warnings), "warning" if warnings == 1 else "warnings"),
        needs_action=bool(warnings) or bool(readiness is not None and readiness.has_warnings),
    )
    frames = {findings_frame: findings, rows_frame: rows}
    if has_noise:
        frames[replicates_frame] = noise.replicates
    if readiness is not None:
        frames[readiness_findings_frame] = readiness.findings
        frames[readiness_probes_frame] = readiness.probes
        frames[readiness_rows_frame] = readiness.rows
        if not readiness.suspects.empty:
            frames[readiness_suspects_frame] = readiness.suspects
        if not readiness.metadata_shifts.empty:
            frames[readiness_meta_frame] = readiness.metadata_shifts
        if not readiness.variogram.empty:
            frames[readiness_variogram_frame] = readiness.variogram
    return Section(pages=[build], frames=frames, summary=card, about=about)


def _noise_floor(flow: Paginator, noise: NoiseFloor, frame: str) -> None:
    """The noise floor part of a data quality section: what repeats say about the target's noise."""
    what = ", ".join(noise.replicate_key)
    scale = "log10 " if noise.log else ""
    if not noise.groups:
        flow.heading("Noise floor: no repeat measurements to estimate it from")
        flow.para(f"No {what} holds more than one {noise.target} value, so its noise cannot be estimated.")
        return
    spread = f"within {noise.fold:.2g}x" if noise.log else f"by an SD of {noise.sd:.3g}"
    flow.heading(f"Noise floor: repeat measurements agree {spread}")
    repeats = noise.typical_repeats
    ceiling = "none" if noise.exceeds_spread else f"{noise.max_r2:.2f}"
    tiles = [("Replicated", f"{noise.groups:,}"), (f"SD ({scale.strip() or 'linear'})", f"{noise.sd:.3g}")]
    tiles += [("Fold error", f"{noise.fold:.2g}x")] if noise.log else []
    tiles += [("Median key SD", f"{noise.median_sd:.3g}"), ("Max R², one row", ceiling)]
    tiles += [] if noise.exceeds_spread else [(f"Max R², mean of {repeats}", f"{noise.max_r2_of_mean(repeats):.2f}")]
    flow.tiles(tiles)
    low, high = noise.sd_interval()
    text = (
        f"{noise.groups:,} {what} values were measured more than once, over {noise.rows:,} rows. Their repeats "
        f"disagree by a pooled SD of {noise.sd:.3g} in {scale}{noise.target} (95% interval {low:.3g} to {high:.3g})"
        + (f", a typical {noise.fold:.2g}x either way. " if noise.log else ". ")
    )
    if noise.exceeds_spread:
        text += (
            f"That is more than the whole target spreads (SD {noise.total_sd:.3g}), so the replicated values are "
            "not representative of the rest and no R² ceiling follows from them."
        )
    else:
        text += (
            f"Against single measurements no model of {noise.target} can honestly beat an RMSE of about "
            f"{noise.sd:.3g} or an R² of about {noise.max_r2:.2f}; against the mean of {repeats} repeats the R² "
            f"ceiling is {noise.max_r2_of_mean(repeats):.2f}."
        )
    caveats = []
    if noise.concentrated:
        caveats.append(
            f"The {noise.top_groups:,} most scattered of the {noise.groups:,} supply {100 * noise.top_share:.0f}% of "
            f"that spread; the median one has an SD of {noise.median_sd:.3g}."
        )
    if abs(noise.trend) >= NOISE_TREND:
        low_end, high_end = ("over", "under") if noise.trend > 0 else ("under", "over")
        caveats.append(
            f"The spread {'rises' if noise.trend > 0 else 'falls'} with the value (Spearman {noise.trend:.2f}), so "
            f"the noise is not constant on this scale: one SD {low_end}-states the floor at low values and "
            f"{high_end}-states it at high."
        )
    if noise.rough:
        caveats.append("So few repeats make this a rough estimate.")
    paragraphs = [text] + ([" ".join(caveats)] if caveats else [])

    alt = noise.alt
    show_scale_panel = bool(alt is not None and noise.groups >= 3 and alt.groups >= 3)
    if show_scale_panel:
        for paragraph in paragraphs:
            flow.para(paragraph, size=8.8)
        scale_rows = []
        for nf in (noise, alt):
            lo_s, hi_s = nf.sd_interval()
            unit = " dex" if nf.log else ""
            ceil_1 = "none" if nf.exceeds_spread else f"{nf.max_r2:.2f}"
            ceil_3 = "none" if nf.exceeds_spread else f"{nf.max_r2_of_mean(3):.2f}"
            trend_s = f"{nf.trend:+.2f}" if np.isfinite(nf.trend) else "--"
            share_s = f"{100 * nf.top_share:.0f}%" if np.isfinite(nf.top_share) else "--"
            scale_rows.append(
                [
                    "log10" if nf.log else "linear",
                    f"{nf.groups:,}",
                    f"{nf.sd:.3g}{unit}",
                    f"{lo_s:.3g} to {hi_s:.3g}",
                    f"{nf.median_sd:.3g}",
                    share_s,
                    trend_s,
                    ceil_1,
                    ceil_3,
                ]
            )
        flow.label("Noise floor by scale (active vs. alternate)")
        flow.table(
            ["scale", "groups", "SD", "95% CI", "median SD", "top 5%", "trend", "max R²", "3-mean R²"],
            scale_rows,
            size=7.8,
        )
        spread_title = (
            f"Spread climbs with mean (rho {noise.trend:+.2f})"
            if abs(noise.trend) >= NOISE_TREND
            else f"Key spread around pooled SD ({noise.sd:.3g})"
        )
        ceil_title = "Averaging repeats lifts the R² ceiling"
        flow.charts(
            0.20,
            Panel(0.10, 0.37, lambda ax: data_charts.replicate_spread(noise, title=spread_title, ax=ax)),
            Panel(0.56, 0.37, lambda ax: data_charts.replicate_ceiling_curve(noise, title=ceil_title, ax=ax)),
            above=0.03,
            below=0.055,
        )
        flow.where(frame, noise.groups)
        return

    chart_x, chart_height, wrap = 0.6, 0.19, 60

    def beside(fig, y):  # the reading on the left, each key's spread on the right
        below = y
        for paragraph in paragraphs:
            below = pages.para(fig, below, paragraph, width=wrap) - 0.008
        ax = fig.add_axes([chart_x, y - 0.012 - chart_height, pages.R - chart_x, chart_height])
        data_charts.replicate_spread(noise, ax=ax)
        return min(below, y - 0.012 - chart_height - 0.055)

    lines = sum(len(textwrap.wrap(paragraph, wrap)) for paragraph in paragraphs)
    flow.block(max(lines * 0.0155 + 0.008 * len(paragraphs), 0.012 + chart_height + 0.055), beside)
    flow.where(frame, noise.groups)


# Triage category styling & copy matching `readiness_oof` scatter markers/colors:
# (category, label, accent_color, tint_fill, border_color, key_blurb, section_blurb)
TRIAGE_META = [
    (
        "unit_suspect",
        "Unit suspect",
        pages.ACCENTS[3],
        "#FDF2F4",
        "#F3C6CF",
        "~10x/100x off model & neighbors; check units or dose",
        "Target sits a power of 10 from both OOF prediction and close neighbors — "
        "check unit conversion, dilution factor, or dose scaling.",
    ),
    (
        "label_suspect",
        "Label suspect",
        pages.ACCENTS[2],
        "#FEF7EC",
        "#F4D5A6",
        "High error inside a tight, self-consistent neighborhood",
        "High OOF error where close structural neighbors tightly agree on another value — "
        "inspect assay record, structure/salt, or study arm.",
    ),
    (
        "noisy_pocket",
        "Noisy pocket",
        pages.ACCENTS[4],
        "#F5F2FD",
        "#D7C8F6",
        "Close neighbors also disagree strongly with each other",
        "High OOF error in a chemical pocket where close neighbors also scatter widely — "
        "reflects local assay noise or a steep activity cliff.",
    ),
    (
        "sparse_ood",
        "Sparse OOD",
        pages.ACCENTS[0],
        "#EFF8F7",
        "#BBE2DD",
        "Isolated chemistry with weak nearest-neighbor support",
        "High OOF error on an isolated compound far from training neighbors — "
        "unsupported out-of-domain prediction rather than a label defect.",
    ),
    (
        "model_miss",
        "Model miss",
        "#64748B",
        "#F6F7F9",
        "#DCE1E7",
        "High error without neighborhood consensus",
        "High OOF error where the neighborhood is too sparse or mixed to assign a specific data defect.",
    ),
]


def _model_readiness(
    flow: Paginator,
    readiness: "ModelReadiness",
    findings_frame: str,
    rows_frame: str,
    meta_frame: str,
    noise: Optional[NoiseFloor] = None,
) -> None:
    """The model readiness part of a data quality section: probes, ceiling, hero OOF triage, and colored breakdowns."""
    flow.heading(f"Model readiness: {readiness.verdict}")
    ceiling = f"{readiness.local_r2_ceiling:.2f}" if np.isfinite(readiness.local_r2_ceiling) else "none"
    tiles = [
        ("XGB R²", _num(readiness.xgb_r2)),
        ("Huber R²", _num(readiness.huber_r2)),
        ("Ridge R²", _num(readiness.ridge_r2)),
        ("kNN R²", _num(readiness.knn_r2)),
        ("Local ceiling", ceiling),
        ("Suspects", f"{len(readiness.suspects):,}"),
    ]
    flow.tiles(tiles)

    # Conclusion-first chart titles for semivariogram and learning curve
    slope = readiness.learning_slope
    if np.isfinite(slope) and slope >= 0.08:
        lc_title = f"Curve still climbing (+{slope:.2f} R² from 50% N)"
    elif np.isfinite(readiness.local_r2_ceiling) and readiness.best_probe_r2 >= readiness.local_r2_ceiling - 0.12:
        lc_title = f"Near local ceiling ({readiness.local_r2_ceiling:.2f})"
    else:
        lc_title = f"Flat learning curve (Y-scramble {readiness.y_scramble_r2:.2f})"

    summary_text = readiness.summary_text()
    glossary = (
        "OOF predictions are 5-fold out-of-fold; Y-scramble shuffles the target to measure chance R²; "
        "local ceiling is 1 - (1-NN SD / global SD)²; eta² is the share of residual variance explained by group."
    )
    if not readiness.variogram.empty:
        flow.para(summary_text, size=8.6)
        flow.para(glossary, size=7.6, color=pages.MUTED)
        if not np.isfinite(readiness.local_r2_ceiling) or readiness.local_r2_ceiling < 0.40:
            vg_title = f"Spread stays high even near sim 1.0 (ceiling {ceiling})"
        else:
            vg_title = f"Closer pairs tighten spread (ceiling {ceiling})"
        flow.charts(
            0.22,
            Panel(
                0.10, 0.37, lambda ax: data_charts.readiness_variogram(readiness, noise=noise, title=vg_title, ax=ax)
            ),
            Panel(0.56, 0.37, lambda ax: data_charts.readiness_learning_curve(readiness, title=lc_title, ax=ax)),
            above=0.035,
            below=0.055,
        )
    else:
        chart_x, chart_h, wrap_main, wrap_gloss = 0.58, 0.215, 56, 62
        n_main = len(textwrap.wrap(summary_text, wrap_main))
        n_gloss = len(textwrap.wrap(glossary, wrap_gloss))
        prose_h = n_main * 0.0145 + 0.010 + n_gloss * 0.013 + 0.010
        chart_total_h = 0.028 + chart_h + 0.052

        def overview_beside(fig, y):
            below = pages.para(fig, y, summary_text, size=8.5, width=wrap_main, lead=0.0145) - 0.008
            below = pages.para(fig, below, glossary, size=7.6, width=wrap_gloss, lead=0.013, color=pages.MUTED)
            ax = fig.add_axes([chart_x, y - 0.028 - chart_h, pages.R - chart_x, chart_h])
            data_charts.readiness_learning_curve(readiness, title=lc_title, ax=ax)
            return min(below, y - chart_total_h)

        flow.block(max(prose_h, chart_total_h), overview_beside)

    if not readiness.findings.empty:
        shown = readiness.findings.drop(columns="count").fillna("")
        shown = shown.assign(detail=shown["detail"].map(lambda d: _clip(d, 56)))
        cols = ["check", "column", "severity", "value", "detail"]
        flow.label("Readiness diagnostics")
        flow.table(
            cols,
            _rows(shown, cols, width=60),
            frame=findings_frame,
            count=len(readiness.findings),
            sample=len(readiness.findings) > SHOW_ALL_MAX,
        )

    if not readiness.metadata_shifts.empty:
        flow.label("Metadata residual shifts")
        mcols = ["column", "eta2", "span_sd", "worst_group", "worst_shift", "worst_n"]
        flow.table(
            mcols,
            _rows(readiness.metadata_shifts, mcols, width=28),
            frame=meta_frame,
            count=len(readiness.metadata_shifts),
        )

    # Hero compound triage centerpiece: large OOF scatter + color-coded key + colored category sections below
    n_susp = len(readiness.suspects)
    if np.isfinite(readiness.xgb_r2) and readiness.xgb_r2 < 0.05 and readiness.huber_r2 - readiness.xgb_r2 >= 0.20:
        oof_title = f"Outliers crush linear MSE (R² {readiness.xgb_r2:.2f})"
    elif n_susp:
        oof_title = f"{n_susp} suspect {'row sits' if n_susp == 1 else 'rows sit'} off the diagonal"
    else:
        oof_title = f"OOF predictions track diagonal (R² {readiness.xgb_r2:.2f})"

    flow.heading(f"Compound triage: {oof_title}", keep=0.42)
    counts_by_cat = readiness.rows["category"].value_counts().to_dict() if not readiness.rows.empty else {}
    above, hero_h, below_pad = 0.028, 0.34, 0.048

    def draw_hero_triage(fig, y):
        top = y - above
        bot = top - hero_h
        ax = fig.add_axes([0.13, bot, 0.515, hero_h])
        data_charts.readiness_oof(readiness, title="Out-of-fold predicted vs measured", ax=ax)

        # Color-coded Triage Key aligned beside the hero scatter
        kx0, kx1 = 0.675, pages.R
        key_cats = TRIAGE_META[:4]
        card_gap = 0.011
        card_h = (hero_h - card_gap * (len(key_cats) - 1)) / len(key_cats)
        for idx, (cat_key, label, accent, tint, border, blurb, _) in enumerate(key_cats):
            cnt = int(counts_by_cat.get(cat_key, 0))
            cy1 = top - idx * (card_h + card_gap)
            cy0 = cy1 - card_h
            active = cnt > 0
            pages.panel(
                fig,
                kx0,
                cy0,
                kx1,
                cy1,
                fill=tint if active else pages.PANEL,
                edge=border if active else pages.RULE,
            )
            fig.add_artist(
                Line2D(
                    [kx0 + 0.0045, kx0 + 0.0045],
                    [cy0 + 0.006, cy1 - 0.006],
                    color=accent if active else pages.MUTED,
                    lw=3.0,
                    solid_capstyle="round",
                    transform=fig.transFigure,
                )
            )
            pages.badge(fig, kx0 + 0.014, cy1 - 0.009, label, accent if active else pages.MUTED)
            fig.text(
                kx1 - 0.012,
                cy1 - 0.0166,
                f"{cnt:,}",
                fontsize=11.5,
                color=accent if active else pages.MUTED,
                ha="right",
                va="center",
            ).set(fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT)
            pages.para(
                fig,
                cy1 - 0.032,
                blurb,
                size=7.3,
                width=31,
                lead=0.0135,
                color=pages.BODY if active else pages.MUTED,
                x=kx0 + 0.014,
                gap=0.0,
            )
        return bot - below_pad

    flow.block(above + hero_h + below_pad, draw_hero_triage)

    # Color-coded sections below the scatter for each non-empty triage category
    if readiness.rows.empty:
        return
    scols = readiness.key_cols + ["target", "oof_pred", "neighbor_median", "nn1_sim", "oof_z"]
    any_flagged = False
    for cat_key, label, accent, tint, border, _, desc in TRIAGE_META:
        cat_df = readiness.rows[readiness.rows["category"] == cat_key]
        if cat_df.empty:
            continue
        any_flagged = True
        cat_df = (
            cat_df.assign(_abs_z=cat_df["oof_z"].abs()).sort_values("_abs_z", ascending=False).drop(columns="_abs_z")
        )
        shown_rows = _rows(cat_df, scols, width=24)
        desc_lines = textwrap.wrap(desc, 108)
        banner_h = 0.033 + len(desc_lines) * 0.0145 + 0.007
        needed = banner_h + 0.008 + TABLE_HEAD + min(len(shown_rows), 3) * TABLE_ROW
        if not flow._fits(needed):
            flow.turn()

        pct = 100.0 * len(cat_df) / max(readiness.n_rows, 1)
        count_str = f"{len(cat_df):,} {'row' if len(cat_df) == 1 else 'rows'} ({pct:.1f}%)"

        def draw_banner(
            fig,
            y,
            _h=banner_h,
            _tint=tint,
            _border=border,
            _accent=accent,
            _label=label,
            _count=count_str,
            _lines=desc_lines,
        ):
            pages.panel(fig, pages.L, y - _h, pages.R, y, fill=_tint, edge=_border)
            fig.add_artist(
                Line2D(
                    [pages.L + 0.0045, pages.L + 0.0045],
                    [y - _h + 0.006, y - 0.006],
                    color=_accent,
                    lw=3.4,
                    solid_capstyle="round",
                    transform=fig.transFigure,
                )
            )
            tx = pages.L + 0.018
            right = pages.badge(fig, tx, y - 0.009, _label, _accent)
            fig.text(right + 0.012, y - 0.0166, _count, fontsize=8.8, color=pages.INK, va="center").set(
                fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT
            )
            pages.para(
                fig,
                y - 0.032,
                "\n".join(_lines),
                size=8.3,
                width=112,
                lead=0.0145,
                color=pages.BODY,
                x=tx,
                gap=0.0,
            )
            return y - _h - 0.008

        flow.block(banner_h + 0.008, draw_banner)
        flow.table(scols, shown_rows)
        if len(cat_df) > SHOW_ALL_MAX:
            loc = flow.report.location(rows_frame)
            note = f"Showing the first {len(shown_rows):,} of {len(cat_df):,} {label.lower()} rows."
            if loc:
                note += f" Full triage table: DFStore {loc}"
            flow.para(note, size=8.0, color=pages.MUTED)
        flow.gap(0.010)

    if any_flagged:
        flow.where(rows_frame, len(readiness.rows))
    else:
        flow.para("No rows were flagged off the diagonal across any triage category.", size=8.6, color=pages.MUTED)


def comparison(
    result: KeyedComparison,
    left: str = "left",
    right: str = "right",
    title: Optional[str] = None,
    name: str = "comparison",
    max_rows: Optional[int] = None,
    locations: Optional[Dict[str, str]] = None,
    by: Optional[str] = None,
) -> Section:
    """Data comparison: what is fine and what needs a look, then the rows that need it.

    Fine is every pair that agrees, plus rows set aside by `scope` as not expected on the
    other side. Needing a look is mismatched pairs, rows on one side only, and repeated keys
    whose two sides hold different values.

    Args:
        result (KeyedComparison): Output of `pandas_utils.compare_keyed`.
        left (str): What to call the left frame in the document.
        right (str): What to call the right frame.
        title (Optional[str]): Page headline. Defaults to "<left> against <right>".
        name (str): Prefix for this section's frames. Defaults to "comparison".
        max_rows (int): Most rows shown per bucket in the rows to look at. Defaults to 10;
            every row is in the bucket's frame, whose location is printed under the table.
            The tables run onto further pages when they do not fit on one.
        locations (Optional[Dict[str, str]]): Where a side's data lives (a network drive, an S3
            prefix), keyed by its name. Shown under that name on the overlap chart, and in
            full with how the rows were compared.
        by (Optional[str]): A column to break the one-sided rows down by (a year, a route, a
            project), drawn beside the overlap chart. Rows of a side that lacks the column
            are left out of it.

    Returns:
        Section: The overview page, the rows to look at, and a frame per bucket: `<name>_mismatched` (one row per
            disagreeing value), `_left_only`, `_right_only`, `_repeated_differ`,
            `_left_out_of_scope`, `_right_out_of_scope`.
    """
    title = title or f"{left} against {right}"
    on, pairs, counts = result.on, result.pairs, result.summary()
    values = result.values
    numeric = [v for v in values if all(_is_number(pairs[f"{v}_{side}"]) for side in ("left", "right"))]
    disagreements = []
    for value in values:
        off = pairs[~pairs[f"{value}_agree"]]
        if value in numeric:  # largest relative difference first
            a, b = (off[f"{value}_{side}"].to_numpy(dtype=float, na_value=np.nan) for side in ("left", "right"))
            with np.errstate(divide="ignore", invalid="ignore"):
                gap = np.abs(a - b) / np.abs(b)
            off = off.iloc[np.argsort(-np.nan_to_num(gap, nan=-1.0), kind="stable")]
        sides = {left: off[f"{value}_left"].astype(str), right: off[f"{value}_right"].astype(str)}
        disagreements.append(off[on].assign(column=value, **sides))
    mismatched = pd.concat(disagreements, ignore_index=True) if disagreements else pd.DataFrame(columns=on)
    differ = result.repeated_differ.drop(columns="values_match")
    differ = differ.sort_values(["left_rows", "right_rows"], ascending=False, kind="stable")
    renamed = {"left_rows": f"{left} rows", "right_rows": f"{right} rows"}
    renamed.update({f"{v}_left": f"{v} in {left}" for v in values})
    renamed.update({f"{v}_right": f"{v} in {right}" for v in values})
    differ = differ.rename(columns=renamed)

    # What needs a look: frame suffix, what the document calls it, its rows, its size, what it means
    look = [
        (
            "mismatched",
            "mismatched",
            mismatched,
            f"{counts['mismatched']:,} pairs",
            "one row on each side, values disagree",
        ),
        ("left_only", f"{left} only", result.left_only, None, f"key not in {right}"),
        ("right_only", f"{right} only", result.right_only, None, f"key not in {left}"),
        ("repeated_differ", "repeated key, values differ", differ, f"{len(differ):,} keys", SETS_DIFFER),
    ]
    # What was set aside as not expected: the side it came from, the side that never holds it, its rows
    aside = [
        ("left_out_of_scope", left, right, result.left_out_of_scope),
        ("right_out_of_scope", right, left, result.right_out_of_scope),
    ]
    frames = {f"{name}_{suffix}": frame for suffix, _, frame, _, _ in look}
    frames.update({f"{name}_{suffix}": frame for suffix, _, _, frame in aside})
    verdict = f"{counts['agree']:,} of {counts['pairs']:,} paired rows agree."
    # How the rows were compared, stated so a reader knows what "agree" means here
    if result.rtol and result.atol:  # the two allowances add
        tolerance = f"within {result.atol:g} plus {result.rtol:.3g} of the {right} value"
    elif result.rtol:
        tolerance = f"within {result.rtol:.3g} of the {right} value"
    else:
        tolerance = f"within {result.atol:g}" if result.atol else "exactly"
    method = [[f"{side} is at", where] for side, where in (locations or {}).items() if side in (left, right)]
    method += [["matched on", ", ".join(on)]]
    method += [["compared", f"{', '.join(values)}; numbers agree {tolerance}"]] if values else []
    method += [[f"limited to {col}", ", ".join(str(v) for v in held)] for col, held in result.scope.items()]
    method += [["rows sharing a key", REPEATS[result.repeats]]]
    phrases = [  # a count, then what one of them and several of them are called
        (counts["mismatched"], "mismatched pair", "mismatched pairs"),
        (counts["left_only"], f"row only in {left}", f"rows only in {left}"),
        (counts["right_only"], f"row only in {right}", f"rows only in {right}"),
        (counts["repeated_differ"], "repeated key whose values differ", "repeated keys whose values differ"),
    ]
    open_items = [f"{count:,} {one if count == 1 else many}" for count, one, many in phrases if count]

    has_examples = bool(open_items) or any(not frame.empty for *_, frame in aside)

    def build(report: Report):
        flow = Paginator(report, title, verdict)
        flow.notes([left, right])
        stats = [("Agree", counts["agree"]), ("Mismatched", counts["mismatched"])]
        stats += [(f"{left} only", counts["left_only"]), (f"{right} only", counts["right_only"])]
        stats += [("Repeated keys differ", counts["repeated_differ"])]
        flow.tiles([(k, f"{v:,}") for k, v in stats])
        flow.table(["how rows were compared", ""], method, aligns=["left", "left"])
        if by is None:
            overlap = Panel(
                pages.L,
                pages.R - pages.L,
                lambda ax: data_charts.overlap_venn(result, left, right, locations=locations, ax=ax),
            )
            flow.charts(0.2, overlap, above=0.0, below=0.025)
        else:  # the breakdown of one-sided rows on the left, the overlap on the right
            breakdown = Panel(
                pages.L + 0.07,
                0.36,
                lambda ax: data_charts.one_sided_bars(
                    result, by, left, right, title=f"Rows on one side only, by {by}", ax=ax
                ),
                height=0.145,
                lift=0.015,
            )
            overlap = Panel(
                0.54,
                pages.R - 0.54,
                lambda ax: data_charts.overlap_venn(result, left, right, locations=locations, location_chars=36, ax=ax),
            )
            flow.charts(0.2, breakdown, overlap, above=0.0, below=0.025)

        fine = [["agree", f"{counts['agree']:,} pairs", "the two sides hold the same values"]]
        for _, source, other, frame in aside:
            if not frame.empty:
                meaning = f"{source} rows with a {' or '.join(result.scope)} {other} never holds"
                fine.append([f"not expected in {other}", f"{len(frame):,} rows", meaning])
        buckets = {"aligns": ["left", "right", "left"]}
        flow.label("Fine")
        flow.table(["bucket", "size", "meaning"], fine, **buckets)
        flow.gap(0.004)
        flow.label("Needs a look")
        needing = [[label, shown or f"{len(frame):,} rows", meaning] for _, label, frame, shown, meaning in look]
        flow.table(["bucket", "size", "meaning"], needing, **buckets)
        if not has_examples:
            return flow.figs

        flow.heading("Rows to look at")
        for suffix, label, frame, _, meaning in look:
            if frame.empty:
                continue
            if suffix == "mismatched":
                parsed = frame[[left, right]].apply(pd.to_numeric, errors="coerce")
                shown = {s: parsed[s].map(_num).where(parsed[s].notna(), frame[s]) for s in (left, right)}
                frame, columns = frame.assign(**shown), list(frame.columns)
            elif suffix == "repeated_differ":
                columns = list(frame.columns)
            else:  # the key, then the first few other columns
                columns = on + [c for c in frame.columns if c not in on][:EXTRA_COLUMNS]
            flow.label(f"{label}: {meaning}", short=label)
            cells = _rows(frame, columns, limit=max_rows, width=22)
            flow.table(columns, cells, frame=f"{name}_{suffix}", count=len(frame))
        for suffix, source, other, frame in aside:
            if frame.empty:
                continue
            reasons = frame.groupby("scope_reason").size().sort_values(ascending=False, kind="stable")
            cells = [[reason, f"{count:,}"] for reason, count in reasons.items()]
            label = f"Not expected in {other}"
            flow.label(f"{label}: {source} rows it holds no counterpart for", pages.MUTED, short=label)
            flow.table(["reason", "rows"], cells, frame=f"{name}_{suffix}", count=len(frame), sample=False)
        return flow.figs

    headline = verdict + (f" Needs a look: {', '.join(open_items)}." if open_items else " Nothing needs a look.")
    stats = [("Agree", f"{counts['agree']:,}"), ("Mismatched", f"{counts['mismatched']:,}")]
    stats += [(f"{left} only", f"{counts['left_only']:,}"), (f"{right} only", f"{counts['right_only']:,}")]
    card = Summary(
        title,
        headline,
        stats,
        lambda ax: data_charts.overlap_venn(result, left, right, ax=ax),
        hero=(f"{counts['agree']:,}", f"of {counts['pairs']:,} paired rows agree"),
        needs_action=bool(open_items),
    )
    return Section(pages=[build], frames=frames, summary=card, about=[left, right])


def archive(
    result: ArchiveRead,
    source: Archive,
    title: Optional[str] = None,
    name: str = "archive",
    card_size: str = "half_height",
) -> Section:
    """How an Archive was read: where it is, how many of its files gave rows, and which could not be read.

    Args:
        result (ArchiveRead): Output of `Archive.read`.
        source (Archive): The Archive that was read.
        title (Optional[str]): Page headline. Defaults to "How the <name> was read".
        name (str): Prefix for this section's frames. Defaults to "archive".
        card_size (str): The size of its card on the summary page: "half_height" (the default),
            "half_width" or "full".

    Returns:
        Section: The page, and the frame `<name>_unreadable` (every file the reader raised on).
    """
    title = title or f"How the {source.name} was read"
    unreadable, unreadable_frame = result.unreadable, f"{name}_unreadable"
    read = result.files - len(unreadable)
    verdict = f"{read:,} of {result.files:,} files read, giving {len(result.rows):,} rows."
    if len(unreadable):
        verdict += f" {len(unreadable):,} could not be read."

    def build(report: Report):
        flow = Paginator(report, title, verdict)
        flow.notes([source.name])
        stats = [("Files", f"{result.files:,}"), ("Read", f"{read:,}"), ("Unreadable", f"{len(unreadable):,}")]
        flow.tiles(stats + [("Rows", f"{len(result.rows):,}")])
        where = [[f"{source.name} is at", source.location], ["files", source.pattern]]
        flow.table(["how it was read", ""], where, aligns=["left", "left"])
        if len(unreadable):
            flow.label("Files that could not be read")
            cells = _rows(unreadable, ["source_file", "reason"], width=70)
            flow.table(["file", "reason"], cells, frame=unreadable_frame, count=len(unreadable))
        return flow.figs

    card = Summary(
        title,
        verdict,
        [("Files", f"{result.files:,}"), ("Unreadable", f"{len(unreadable):,}"), ("Rows", f"{len(result.rows):,}")],
        hero=(f"{read:,}", f"of {result.files:,} files read"),
        needs_action=bool(len(unreadable)),
        size=card_size,
    )
    return Section(pages=[build], frames={unreadable_frame: unreadable}, summary=card, about=[source.name])


# Bateman diagnostic category styling matching `bateman_manifold` scatter markers/colors:
# (category, label, accent_color, tint_fill, border_color, key_blurb, section_blurb)
BATEMAN_META = [
    (
        "unit_mismatch",
        "Unit mismatch",
        pages.ACCENTS[3],
        "#FDF2F4",
        "#F3C6CF",
        "~10x / 60x / 100x / 1000x off Bateman",
        "Shape or mass-balance ratio sits near a unit conversion factor (10x, 60x min/h, 100x, 1000x) — "
        "inspect units on Cmax, AUCinf, Tmax, t1/2, or F%.",
    ),
    (
        "impossible_shape",
        "Impossible shape",
        "#9F1239",
        "#FFF1F2",
        "#FECDD3",
        "Cmax * Tmax / AUCinf exceeds shape_tol/e",
        "Peak-area ratio exceeds the 1-compartment Bateman tolerance ceiling (shape_tol/e) — "
        "indicates lag time, missed early curve, multi-dose peak, or time-unit mismatch.",
    ),
    (
        "hard_bound",
        "Hard bound",
        "#B42318",
        "#FEF3F2",
        "#FECDCA",
        "Non-positive value, Vss < 0.04, or AUClast > AUCinf",
        "Physically impossible parameter value or AUClast exceeding AUCinf — inspect source record.",
    ),
    (
        "mass_balance_mismatch",
        "Mass balance",
        "#0369A1",
        "#F0F9FF",
        "#BAE6FD",
        "AUCinf disagrees with F * Dose / CL",
        "Observed AUCinf diverges from F * Dose / CL — check nonlinear clearance at high PO dose or IV pairing.",
    ),
    (
        "multi_compartment",
        "Multi-comp",
        pages.ACCENTS[2],
        "#FEF7EC",
        "#F4D5A6",
        "Sharp peak above e^-x (alpha/beta distribution)",
        "Cmax sits well above the 1-compartment Bateman curve for its terminal slope — "
        "classic 2-compartment rapid distribution peak or over-extrapolated t1/2.",
    ),
    (
        "prolonged_abs",
        "Prolonged abs",
        pages.ACCENTS[4],
        "#F5F2FD",
        "#D7C8F6",
        "Blunted peak below e^-x (flat / missed Cmax)",
        "Cmax sits well below the Bateman curve — indicates solubility-limited/prolonged absorption, "
        "double peaks, or coarse sampling that missed true Cmax.",
    ),
    (
        "flip_flop",
        "Flip-flop / ka",
        pages.ACCENTS[0],
        "#EFF8F7",
        "#BBE2DD",
        "lambda_z * Tmax > 1 or implied ka out of bounds",
        "Absorption appears slower than elimination (flip-flop kinetics) or implied ka lies outside "
        "typical oral absorption bounds.",
    ),
]


def bateman_quality(
    result: "BatemanQuality",
    title: str = "Bateman PK consistency",
    name: str = "bateman",
    about: Optional[str] = None,
) -> Section:
    """Bateman PK consistency section: manifold hero chart, findings, and color-coded row triage.

    Args:
        result (BatemanQuality): Output of `data_quality.bateman.bateman_quality`.
        title (str): Page headline and summary card title. Defaults to "Bateman PK consistency".
        name (str): Prefix for this section's published frames. Defaults to "bateman".
        about (Optional[str]): Artifact name for linking report notes.

    Returns:
        Section: Pages, summary card, and frames `<name>_findings`, `<name>_rows`, `<name>_flagged`.
    """
    findings_frame = f"{name}_findings"
    rows_frame = f"{name}_rows"
    flagged_frame = f"{name}_flagged"
    about_list = [about] if about else []
    counts = result.rows["category"].value_counts().to_dict() if not result.rows.empty else {}

    def build(report: Report):
        flow = Paginator(report, title, result.verdict)
        flow.notes(about_list)
        fit_str = f"{100 * result.fit_rate:.0f}%" if np.isfinite(result.fit_rate) else "n/a"
        med_shape = f"{result.median_shape_ratio:.2f}" if np.isfinite(result.median_shape_ratio) else "n/a"
        n_defects = sum(int(counts.get(k, 0)) for k in ("hard_bound", "unit_mismatch", "impossible_shape"))
        n_phys = sum(int(counts.get(k, 0)) for k in ("multi_compartment", "prolonged_abs", "flip_flop"))
        tiles = [
            ("Evaluated", f"{result.n_evaluated:,}"),
            ("Fit Bateman", fit_str),
            ("Unit / Hard", f"{n_defects:,}"),
            ("Non-1-comp", f"{n_phys:,}"),
            ("Median shape", med_shape),
        ]
        flow.tiles(tiles)
        flow.para(result.summary_text(), size=8.8)

        # Hero Bateman Manifold chart + 4-card color-coded summary key beside it
        above, hero_h, below_pad = 0.028, 0.34, 0.048
        key_cats = [
            BATEMAN_META[0],  # unit_mismatch
            BATEMAN_META[4],  # multi_compartment
            BATEMAN_META[5],  # prolonged_abs
            BATEMAN_META[6],  # flip_flop
        ]

        def draw_hero_bateman(fig, y):
            top = y - above
            bot = top - hero_h
            ax = fig.add_axes([0.13, bot, 0.515, hero_h])
            data_charts.bateman_manifold(result, title="Dimensionless Bateman manifold (y = e^-x)", ax=ax)

            kx0, kx1 = 0.675, pages.R
            card_gap = 0.011
            card_h = (hero_h - card_gap * (len(key_cats) - 1)) / len(key_cats)
            for idx, (cat_key, label, accent, tint, border, blurb, _) in enumerate(key_cats):
                cnt = int(counts.get(cat_key, 0))
                cy1 = top - idx * (card_h + card_gap)
                cy0 = cy1 - card_h
                active = cnt > 0
                pages.panel(
                    fig,
                    kx0,
                    cy0,
                    kx1,
                    cy1,
                    fill=tint if active else pages.PANEL,
                    edge=border if active else pages.RULE,
                )
                fig.add_artist(
                    Line2D(
                        [kx0 + 0.0045, kx0 + 0.0045],
                        [cy0 + 0.006, cy1 - 0.006],
                        color=accent if active else pages.MUTED,
                        lw=3.0,
                        solid_capstyle="round",
                        transform=fig.transFigure,
                    )
                )
                pages.badge(fig, kx0 + 0.014, cy1 - 0.009, label, accent if active else pages.MUTED)
                fig.text(
                    kx1 - 0.012,
                    cy1 - 0.0166,
                    f"{cnt:,}",
                    fontsize=11.5,
                    color=accent if active else pages.MUTED,
                    ha="right",
                    va="center",
                ).set(fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT)
                pages.para(
                    fig,
                    cy1 - 0.032,
                    blurb,
                    size=7.3,
                    width=31,
                    lead=0.0135,
                    color=pages.BODY if active else pages.MUTED,
                    x=kx0 + 0.014,
                    gap=0.0,
                )
            return bot - below_pad

        flow.block(above + hero_h + below_pad, draw_hero_bateman)

        if not result.findings.empty:
            shown = result.findings.drop(columns="count").fillna("")
            shown = shown.assign(detail=shown["detail"].map(lambda d: _clip(d, 56)))
            cols = ["check", "column", "severity", "value", "detail"]
            flow.label("Bateman consistency findings")
            flow.table(
                cols,
                _rows(shown, cols, width=60),
                frame=findings_frame,
                count=len(result.findings),
                sample=len(result.findings) > SHOW_ALL_MAX,
            )

        # Color-coded category sections below for each non-empty flagged category
        bcols = result.key_cols + ["cmax", "tmax", "auc_inf", "half_life", "shape_ratio", "implied_ka"]
        if "auc_ratio" in result.rows.columns and result.rows["auc_ratio"].notna().any():
            bcols.append("auc_ratio")

        any_flagged = False
        for cat_key, label, accent, tint, border, _, desc in BATEMAN_META:
            cat_df = result.rows[result.rows["category"] == cat_key]
            if cat_df.empty:
                continue
            any_flagged = True
            shown_rows = _rows(cat_df, bcols, width=22)
            desc_lines = textwrap.wrap(desc, 108)
            banner_h = 0.033 + len(desc_lines) * 0.0145 + 0.007
            needed = banner_h + 0.008 + TABLE_HEAD + min(len(shown_rows), 3) * TABLE_ROW
            if not flow._fits(needed):
                flow.turn()

            pct = 100.0 * len(cat_df) / max(result.n_evaluated, 1)
            count_str = f"{len(cat_df):,} {'row' if len(cat_df) == 1 else 'rows'} ({pct:.1f}%)"

            def draw_banner(
                fig,
                y,
                _h=banner_h,
                _tint=tint,
                _border=border,
                _accent=accent,
                _label=label,
                _count=count_str,
                _lines=desc_lines,
            ):
                pages.panel(fig, pages.L, y - _h, pages.R, y, fill=_tint, edge=_border)
                fig.add_artist(
                    Line2D(
                        [pages.L + 0.0045, pages.L + 0.0045],
                        [y - _h + 0.006, y - 0.006],
                        color=_accent,
                        lw=3.4,
                        solid_capstyle="round",
                        transform=fig.transFigure,
                    )
                )
                tx = pages.L + 0.018
                right = pages.badge(fig, tx, y - 0.009, _label, _accent)
                fig.text(right + 0.012, y - 0.0166, _count, fontsize=8.8, color=pages.INK, va="center").set(
                    fontname=pages.HEADING_FONT, fontweight=pages.HEADING_WEIGHT
                )
                pages.para(
                    fig,
                    y - 0.032,
                    "\n".join(_lines),
                    size=8.3,
                    width=112,
                    lead=0.0145,
                    color=pages.BODY,
                    x=tx,
                    gap=0.0,
                )
                return y - _h - 0.008

            flow.block(banner_h + 0.008, draw_banner)
            flow.table(bcols, shown_rows)
            if len(cat_df) > SHOW_ALL_MAX:
                loc = flow.report.location(flagged_frame)
                note = f"Showing the first {len(shown_rows):,} of {len(cat_df):,} {label.lower()} rows."
                if loc:
                    note += f" Full flagged table: DFStore {loc}"
                flow.para(note, size=8.0, color=pages.MUTED)
            flow.gap(0.010)

        if any_flagged:
            flow.where(rows_frame, len(result.rows))
        return flow.figs

    fit_hero = (f"{100 * result.fit_rate:.0f}%", "fit Bateman") if np.isfinite(result.fit_rate) else ("0", "evaluated")
    card = Summary(
        title,
        result.verdict,
        [
            ("Evaluated", f"{result.n_evaluated:,}"),
            ("Fit", f"{result.n_ok:,}"),
            ("Flagged", f"{len(result.flagged):,}"),
            ("Shape med", f"{result.median_shape_ratio:.2f}" if np.isfinite(result.median_shape_ratio) else "n/a"),
        ],
        (lambda ax: data_charts.bateman_manifold(result, ax=ax)) if result.n_evaluated else None,
        hero=fit_hero,
        needs_action=result.has_warnings,
    )
    frames = {findings_frame: result.findings, rows_frame: result.rows}
    if not result.flagged.empty:
        frames[flagged_frame] = result.flagged
    return Section(pages=[build], frames=frames, summary=card, about=about_list)


def _column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact per-column profile DataFrame (dtype, kind, missing %, unique, summary)."""
    n_rows = max(len(df), 1)
    records = []
    for col in df.columns:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_pct = 100.0 * miss_cnt / n_rows
        n_uniq = int(s.nunique(dropna=True))
        if pd.api.types.is_bool_dtype(s):
            kind = "Boolean"
            top = s.dropna().value_counts()
            summary = f"{top.index[0]} ({100.0 * top.iloc[0] / max(len(s.dropna()), 1):.0f}%)" if not top.empty else ""
        elif pd.api.types.is_numeric_dtype(s):
            kind = "Numeric"
            vals = pd.to_numeric(s, errors="coerce").dropna()
            if not vals.empty:
                summary = f"med {vals.median():.3g} [{vals.min():.3g}, {vals.max():.3g}]"
            else:
                summary = "all missing"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "Datetime"
            vals = s.dropna()
            summary = f"{str(vals.min())[:10]} to {str(vals.max())[:10]}" if not vals.empty else "all missing"
        else:
            kind = "Text / Cat"
            top = s.dropna().astype(str).value_counts()
            if not top.empty:
                summary = f"top: {_clip(str(top.index[0]), 22)} ({top.iloc[0]:,})"
            else:
                summary = "all missing"
        records.append(
            {
                "column": str(col),
                "kind": kind,
                "dtype": str(s.dtype),
                "missing_pct": round(miss_pct, 1),
                "unique": n_uniq,
                "summary": summary,
            }
        )
    return pd.DataFrame(records)


def _compute_nn1_similarities(df: pd.DataFrame, smiles_col: str, max_rows: int = 5000) -> tuple[np.ndarray, int, int]:
    """Return (nn1_sims, n_valid_smiles, n_unique_smiles) using FingerprintProximity."""
    raw = df[smiles_col].dropna().astype(str).str.strip()
    raw = raw[raw != ""]
    if len(raw) < 5:
        return np.array([], dtype=float), len(raw), int(raw.nunique())

    sample = raw.sample(n=max_rows, random_state=42) if len(raw) > max_rows else raw
    try:
        from workbench.algorithms.dataframe.fingerprint_proximity import FingerprintProximity

        sub = pd.DataFrame({"_idx": np.arange(len(sample), dtype=int), "smiles": sample.values})
        prox = FingerprintProximity(sub, id_column="_idx")
        X = prox._transform_features(prox.df)
        if len(prox.df) < 2:
            return np.array([], dtype=float), len(prox.df), int(raw.nunique())
        distances, indices = prox.nn.kneighbors(X, n_neighbors=2)
        nn1_dist = np.where(indices[:, 0] == np.arange(len(prox.df)), distances[:, 1], distances[:, 0])
        nn1_sim = np.clip(1.0 - nn1_dist, 0.0, 1.0)
        return nn1_sim, len(prox.df), int(raw.nunique())
    except Exception:
        return np.array([], dtype=float), len(raw), int(raw.nunique())


def dataset_profile(
    df: pd.DataFrame,
    key: Union[str, List[str], None] = None,
    smiles_col: Optional[str] = "smiles",
    title: str = "Dataset profile",
    name: str = "profile",
    about: Optional[str] = None,
) -> Section:
    """Target-agnostic dataset profile: completeness, chemical space density, numeric distributions, schema.

    Gives DataSource and FeatureSet Auto Data Quality reports a rich visual fingerprint
    even when no regression target is declared.

    Args:
        df (pd.DataFrame): Input DataFrame to profile.
        key (Union[str, List[str], None]): Optional key column(s) excluded from numeric histograms.
        smiles_col (Optional[str]): SMILES column name (case-insensitive) for chemical space density.
        title (str): Page headline and summary card title. Defaults to "Dataset profile".
        name (str): Prefix for published DFStore frames. Defaults to "profile".
        about (Optional[str]): Artifact name for linking report notes.

    Returns:
        Section: Pages, summary card, and `<name>_columns` frame.
    """
    profile_df = _column_profile(df)
    n_rows, n_cols = len(df), len(df.columns)
    total_cells = max(n_rows * max(n_cols, 1), 1)
    completeness_pct = 100.0 * (1.0 - float(df.isna().sum().sum()) / total_cells)
    n_num = int((profile_df["kind"] == "Numeric").sum())
    n_cat = int((profile_df["kind"] == "Text / Cat").sum())
    n_missing_cols = int((profile_df["missing_pct"] > 0).sum())

    resolved_smiles = None
    if smiles_col:
        for c in df.columns:
            if str(c).lower() == smiles_col.lower():
                resolved_smiles = c
                break

    nn1_sims = np.array([], dtype=float)
    n_unique_smiles = 0
    if resolved_smiles is not None:
        nn1_sims, _, n_unique_smiles = _compute_nn1_similarities(df, resolved_smiles)

    key_set = {key} if isinstance(key, str) else set(key or [])
    num_cols = [
        row["column"]
        for _, row in profile_df.iterrows()
        if row["kind"] == "Numeric"
        and row["column"] not in key_set
        and int(row["unique"]) >= 3
        and float(row["missing_pct"]) < 100.0
    ]
    # Prefer informative non-flag columns (more unique values first) and cap at 6 panels
    num_cols.sort(key=lambda c: -int(profile_df.loc[profile_df["column"] == c, "unique"].iloc[0]))
    hist_cols = num_cols[:6]

    columns_frame = f"{name}_columns"
    about_list = [about] if about else []
    med_sim = float(np.median(nn1_sims)) if len(nn1_sims) else np.nan

    if np.isfinite(med_sim):
        if med_sim >= 0.75:
            sim_title = f"Tight chemical series (median 1-NN {med_sim:.2f})"
        elif med_sim >= 0.50:
            sim_title = f"Moderate chemical diversity (median 1-NN {med_sim:.2f})"
        else:
            sim_title = f"Broad chemical library (median 1-NN {med_sim:.2f})"
    else:
        sim_title = ""

    miss_title = (
        f"{n_missing_cols} of {n_cols} columns have missing values"
        if n_missing_cols
        else f"Complete table: 0% missing across {n_cols} columns"
    )

    def build(report: Report):
        verdict = f"{n_rows:,} rows x {n_cols:,} columns ({completeness_pct:.1f}% complete)."
        flow = Paginator(report, title, verdict)
        flow.notes(about_list)

        tiles = [
            ("Rows", f"{n_rows:,}"),
            ("Columns", f"{n_cols:,}"),
            ("Complete", f"{completeness_pct:.1f}%"),
            ("Numeric", f"{n_num:,}"),
            ("Text / Cat", f"{n_cat:,}"),
        ]
        if resolved_smiles is not None and n_unique_smiles:
            tiles.append(("Unique SMILES", f"{n_unique_smiles:,}"))
        if np.isfinite(med_sim):
            tiles.append(("Med 1-NN sim", f"{med_sim:.2f}"))
        flow.tiles(tiles)

        # Overview charts: missingness/dtypes + chemical space density (when SMILES present)
        if len(nn1_sims):
            flow.charts(
                0.23,
                Panel(0.12, 0.36, lambda ax: data_charts.missingness_bars(profile_df, title=miss_title, ax=ax)),
                Panel(0.57, 0.36, lambda ax: data_charts.similarity_histogram(nn1_sims, title=sim_title, ax=ax)),
                above=0.035,
                below=0.055,
            )
        else:
            flow.charts(
                0.22,
                Panel(0.14, 0.72, lambda ax: data_charts.missingness_bars(profile_df, title=miss_title, ax=ax)),
                above=0.035,
                below=0.055,
            )

        # Small-multiple numeric distribution grid (up to 6 columns in rows of 3)
        if hist_cols:
            flow.heading("Numeric distributions", keep=0.22)
            for row_start in range(0, len(hist_cols), 3):
                batch = hist_cols[row_start : row_start + 3]
                panels = []
                for idx, col_name in enumerate(batch):
                    x0 = 0.09 + idx * 0.295
                    panels.append(
                        Panel(x0, 0.245, lambda ax, _c=col_name: data_charts.numeric_mini_hist(df[_c], _c, ax=ax))
                    )
                flow.charts(0.145, *panels, above=0.025, below=0.04)

        # Compact column profile table (follows 15/10 rule)
        flow.heading("Column summary", keep=0.18)
        tcols = ["column", "kind", "dtype", "missing_pct", "unique", "summary"]
        shown = _rows(profile_df, tcols, width=36)
        flow.table(
            ["column", "kind", "dtype", "missing %", "unique", "summary"],
            shown,
            frame=columns_frame,
            count=len(profile_df),
            sample=len(profile_df) > SHOW_ALL_MAX,
        )
        return flow.figs

    card_headline = f"{n_rows:,} rows across {n_cols:,} columns ({n_num} numeric, {n_cat} text/cat)."
    if np.isfinite(med_sim):
        card_headline += f" {sim_title}."
    card_stats = [("Rows", f"{n_rows:,}"), ("Columns", f"{n_cols:,}"), ("Numeric", f"{n_num:,}")]
    if np.isfinite(med_sim):
        card_stats.append(("Med 1-NN", f"{med_sim:.2f}"))
    else:
        card_stats.append(("Missing cols", f"{n_missing_cols:,}"))

    card_chart = (
        (lambda ax: data_charts.similarity_histogram(nn1_sims, ax=ax))
        if len(nn1_sims)
        else (lambda ax: data_charts.missingness_bars(profile_df, ax=ax))
    )
    card = Summary(
        title,
        card_headline,
        card_stats,
        card_chart,
        hero=(f"{completeness_pct:.0f}%", "complete"),
        needs_action=bool(completeness_pct < 85.0),
    )
    return Section(pages=[build], frames={columns_frame: profile_df}, summary=card, about=about_list)


def model_readiness(
    readiness: "ModelReadiness",
    noise: Optional[NoiseFloor] = None,
    title: str = "Data ceiling & model readiness",
    name: str = "readiness",
    about: Optional[str] = None,
) -> Section:
    """Standalone Model Readiness & Data Ceiling section for a ``(FeatureSet, target)`` pair.

    Wraps the replicate noise floor, 5-fold cheap-probe benchmarks (XGBoost, Huber, Ridge, kNN),
    chemical semivariogram, learning curve, metadata residual shifts, and OOF compound triage
    so it can be attached directly to Model Performance reports (or standalone readiness reports).

    Args:
        readiness (ModelReadiness): Output of ``workbench.algorithms.models.model_readiness.model_readiness``.
        noise (Optional[NoiseFloor]): Optional replicate noise floor for the same target.
        title (str): Page headline and summary card title. Defaults to "Data ceiling & model readiness".
        name (str): Prefix for published DFStore frames. Defaults to "readiness".
        about (Optional[str]): Artifact name for linking report notes.

    Returns:
        Section: Pages, summary card, and published readiness/noise frames.
    """
    findings_frame = f"{name}_findings"
    probes_frame = f"{name}_probes"
    rows_frame = f"{name}_rows"
    suspects_frame = f"{name}_suspects"
    meta_frame = f"{name}_metadata"
    variogram_frame = f"{name}_variogram"
    replicates_frame = f"{name}_replicates"
    about_list = [about] if about else []
    has_noise = noise is not None and bool(noise.groups)

    def build(report: Report):
        flow = Paginator(report, f"{title}: {readiness.target}", f"{readiness.n_rows:,} rows analyzed.")
        flow.notes(about_list)
        if noise is not None:
            _noise_floor(flow, noise, replicates_frame)
        _model_readiness(flow, readiness, findings_frame, rows_frame, meta_frame, noise=noise)
        return flow.figs

    ceiling_finite = np.isfinite(readiness.local_r2_ceiling)
    hero = (
        (f"{readiness.local_r2_ceiling:.2f}", "local ceiling")
        if ceiling_finite
        else (_num(readiness.best_probe_r2), "best probe R²")
    )
    stats = [
        ("XGB R²", _num(readiness.xgb_r2)),
        ("Huber R²", _num(readiness.huber_r2)),
        ("kNN R²", _num(readiness.knn_r2)),
        ("Suspects", f"{len(readiness.suspects):,}"),
    ]
    if has_noise:
        stats.append(("Noise floor", f"{noise.fold:.2g}x" if noise.log else f"SD {noise.sd:.3g}"))

    thumb = (
        (lambda ax: data_charts.readiness_variogram(readiness, noise=noise, ax=ax))
        if not readiness.variogram.empty
        else (lambda ax: data_charts.readiness_learning_curve(readiness, ax=ax))
    )
    card = Summary(
        title,
        f"Target '{readiness.target}': {readiness.verdict}.",
        stats,
        thumb,
        hero=hero,
        needs_action=readiness.has_warnings,
    )
    frames = {
        findings_frame: readiness.findings,
        probes_frame: readiness.probes,
        rows_frame: readiness.rows,
    }
    if has_noise:
        frames[replicates_frame] = noise.replicates
    if not readiness.suspects.empty:
        frames[suspects_frame] = readiness.suspects
    if not readiness.metadata_shifts.empty:
        frames[meta_frame] = readiness.metadata_shifts
    if not readiness.variogram.empty:
        frames[variogram_frame] = readiness.variogram
    return Section(pages=[build], frames=frames, summary=card, about=about_list)
