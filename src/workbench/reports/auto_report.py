"""Auto reports: automatic PDF reports generated when Workbench artifacts are onboarded.

- DataSource & FeatureSet -> ``Auto Data Quality`` (via ``data_quality`` +
  ``sections.data_quality``, including target health, noise floor, and Model
  Readiness whenever a target column is specified or resolved from metadata /
  downstream models)
- Model -> ``Auto Model Performance`` (via ``sections.performance`` for regressors,
  metrics + confusion matrix for classifiers)
- Endpoint -> None (no auto report for now)
"""

from datetime import datetime, timezone
import logging
from typing import Optional

import pandas as pd

from workbench.reports import sections
from workbench.reports.paginator import Paginator
from workbench.reports.report import InputInfo, Report, Section, Summary
from workbench.utils.dashboard_utils import DEFAULT_REPORT_LINK_ORIGIN, report_dashboard_url
from workbench.utils.metrics_utils import resolve_primary_target
from workbench.utils.pandas_utils import data_quality

log = logging.getLogger("workbench")

# Map artifact class names (walking MRO) -> (ReportStore namespace slug, display label)
_ARTIFACT_TYPES = (
    ("DataSource", ("data_sources", "DataSource")),
    ("AthenaSource", ("data_sources", "DataSource")),
    ("FeatureSet", ("feature_sets", "FeatureSet")),
    ("MetaEndpoint", ("endpoints", "Endpoint")),
    ("Endpoint", ("endpoints", "Endpoint")),
    ("Model", ("models", "Model")),
)

# Common row-identifier columns, in preference order, when an artifact doesn't declare id_column
_COMMON_KEY_COLS = ("id", "arm_id", "udm_mol_id", "compound_id", "mol_id", "batch")

# SageMaker Feature Store bookkeeping columns to strip before Data Quality analysis
_AWS_INTERNAL_COLS = {"write_time", "api_invocation_time", "is_deleted", "event_time"}

# Regression ModelType values that work with sections.performance() and model_readiness()
_REGRESSOR_TYPES = {"regressor", "uq_regressor", "ensemble_regressor"}


def artifact_type_info(artifact) -> tuple[str, str]:
    """Return ``(namespace_slug, display_label)`` for any Workbench Artifact instance."""
    mro_names = [cls.__name__ for cls in type(artifact).__mro__]
    for prefix, info in _ARTIFACT_TYPES:
        if any(
            name.startswith(prefix) or name.startswith(f"Local{prefix}") or name.startswith(f"Cached{prefix}")
            for name in mro_names
        ):
            return info
    cls_name = type(artifact).__name__
    return f"{cls_name.lower()}s", cls_name


_AUTO_REPORT_NAMES = {
    "data_sources": "data_quality",
    "feature_sets": "data_quality",
    "models": "model_performance",
}


def auto_report_location(artifact_type: str, artifact_name: str) -> str:
    """Return the canonical ReportStore logical location for an artifact's auto report.

    Follows ``/<artifact_type>/<artifact_name>/auto/<report_name>``:
      - ``/data_sources/<name>/auto/data_quality``
      - ``/feature_sets/<name>/auto/data_quality``
      - ``/models/<name>/auto/model_performance``
    """
    report_name = _AUTO_REPORT_NAMES.get(artifact_type, "report")
    return f"/{artifact_type}/{artifact_name}/auto/{report_name}"


def _fmt_timestamp(value: datetime) -> str:
    dt = value.astimezone(timezone.utc) if value.tzinfo else value
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _fmt_date(value) -> Optional[str]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value
        return dt.strftime("%Y-%m-%d")
    text = str(value).strip()
    return text[:10] if len(text) >= 10 else text


def _fmt_size_mb(value) -> Optional[str]:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if val <= 0:
        return None
    return "<0.01 MB" if val < 0.01 else f"{val:.2f} MB"


def _dataframe_info_lines(
    df: pd.DataFrame,
    *,
    size_mb=None,
    created=None,
    note: Optional[str] = None,
) -> list[str]:
    """Build compact ``df.info()``-style summary lines (shape, nulls, memory, dtypes, columns)."""
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols
    nulls = int(df.isna().sum().sum()) if total_cells else 0
    if total_cells == 0:
        completeness = "empty"
    elif nulls == 0:
        completeness = "0 nulls (100% complete)"
    else:
        pct = 100.0 * (1.0 - nulls / total_cells)
        completeness = f"{nulls:,} nulls ({pct:.1f}% non-null)"

    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    mem_str = "<0.01 MB" if mem_mb < 0.01 else f"{mem_mb:.2f} MB"

    top_bits = [f"{n_rows:,} rows x {n_cols:,} columns", completeness, f"Memory {mem_str}"]
    size_str = _fmt_size_mb(size_mb)
    if size_str:
        top_bits.append(f"Storage {size_str}")
    created_str = _fmt_date(created)
    if created_str:
        top_bits.append(f"Created {created_str}")

    dtype_counts = df.dtypes.astype(str).value_counts()
    dtype_str = ", ".join(f"{dtype} ({count})" for dtype, count in dtype_counts.items())

    col_names = [str(c) for c in df.columns]
    max_preview = 8
    shown = ", ".join(col_names[:max_preview])
    extra = len(col_names) - max_preview
    cols_str = f"{shown}, ... (+{extra} more)" if extra > 0 else shown

    lines = ["  |  ".join(top_bits), f"Dtypes: {dtype_str}", f"Columns: {cols_str}"]
    if note:
        lines.insert(0, note)
    return lines


def _upstream_artifact_details(kind: str, name: str) -> list[str]:
    """Best-effort compact metadata (rows x cols, modified date) for an upstream DataSource or FeatureSet."""
    details: list[str] = []
    try:
        if kind == "FeatureSet":
            from workbench.cached.cached_feature_set import CachedFeatureSet

            upstream = CachedFeatureSet(name)
        elif kind == "DataSource":
            from workbench.cached.cached_data_source import CachedDataSource

            upstream = CachedDataSource(name)
        else:
            return details

        if not upstream.exists():
            return details
        info = upstream.details() or {}
        bits: list[str] = []
        num_rows, num_cols = info.get("num_rows"), info.get("num_columns")
        if num_rows is not None and num_cols is not None:
            bits.append(f"{int(num_rows):,} rows x {int(num_cols):,} columns")
        mod = _fmt_date(info.get("modified"))
        if mod:
            bits.append(f"Modified {mod}")
        if bits:
            details.append("  |  ".join(bits))
    except Exception as e:
        log.debug(f"Could not fetch metadata for upstream {kind} '{name}': {e}")
    return details


def _resolve_input_info(artifact, type_slug: str, df: Optional[pd.DataFrame] = None) -> InputInfo:
    """Build the Page 1 InputInfo summary (with hyperlink to upstream Auto Report when applicable)."""
    try:
        raw_input = artifact.get_input() if hasattr(artifact, "get_input") else None
    except Exception:
        raw_input = None
    raw_input = str(raw_input).strip() if raw_input is not None else ""
    is_df_or_unknown = not raw_input or raw_input.lower() in {"unknown", "none", "dataframe"}

    if type_slug == "models":
        if is_df_or_unknown:
            details = ["Trained directly from an in-memory Pandas DataFrame"]
            if hasattr(artifact, "features"):
                try:
                    feats = artifact.features()
                    if feats:
                        details.append(f"Features: {len(feats)} columns")
                except Exception:
                    pass
            return InputInfo(kind="DataFrame", name="Pandas DataFrame", details=details)

        loc = auto_report_location("feature_sets", raw_input)
        details = _upstream_artifact_details("FeatureSet", raw_input) if hasattr(artifact, "meta") else []
        return InputInfo(
            kind="FeatureSet",
            name=raw_input,
            details=details,
            report_label="Auto Data Quality",
            report_url=report_dashboard_url(loc, fallback_origin=DEFAULT_REPORT_LINK_ORIGIN),
            report_location=loc,
        )

    if type_slug == "feature_sets":
        if is_df_or_unknown:
            details = (
                _dataframe_info_lines(df, note="Built directly from an in-memory Pandas DataFrame")
                if df is not None
                else ["Built directly from an in-memory Pandas DataFrame"]
            )
            return InputInfo(kind="DataFrame", name="Pandas DataFrame", details=details)

        loc = auto_report_location("data_sources", raw_input)
        details = _upstream_artifact_details("DataSource", raw_input) if hasattr(artifact, "meta") else []
        return InputInfo(
            kind="DataSource",
            name=raw_input,
            details=details,
            report_label="Auto Data Quality",
            report_url=report_dashboard_url(loc, fallback_origin=DEFAULT_REPORT_LINK_ORIGIN),
            report_location=loc,
        )

    # DataSource (S3 file, external source, or Pandas DataFrame)
    size_mb = None
    created = None
    try:
        size_mb = artifact.size() if hasattr(artifact, "size") else None
    except Exception:
        pass
    try:
        created = artifact.created() if hasattr(artifact, "created") else None
    except Exception:
        pass

    details = _dataframe_info_lines(df, size_mb=size_mb, created=created) if df is not None else []
    if not details:
        fallback_bits = []
        size_str = _fmt_size_mb(size_mb)
        if size_str:
            fallback_bits.append(f"Storage {size_str}")
        created_str = _fmt_date(created)
        if created_str:
            fallback_bits.append(f"Created {created_str}")
        if fallback_bits:
            details.append("  |  ".join(fallback_bits))

    if raw_input.lower().startswith("s3://"):
        return InputInfo(kind="S3 File", name=raw_input, details=details)
    if not is_df_or_unknown:
        return InputInfo(kind="Source", name=raw_input, details=details)
    return InputInfo(kind="DataFrame", name="Pandas DataFrame", details=details)


def _model_input_id_column(model) -> Optional[str]:
    """Resolve the ``id_column`` declared on a Model's input FeatureSet, if available."""
    if not hasattr(model, "get_input"):
        return None
    try:
        raw_input = model.get_input()
    except Exception:
        return None
    fs_name = str(raw_input).strip() if raw_input is not None else ""
    if not fs_name or fs_name.lower() in {"unknown", "none", "dataframe"}:
        return None
    # Only hit AWS/cache for real AWS-backed artifacts
    if not hasattr(model, "meta"):
        return None
    try:
        from workbench.cached.cached_feature_set import CachedFeatureSet

        fs = CachedFeatureSet(fs_name)
        if fs.exists():
            id_col = getattr(fs, "id_column", None)
            if isinstance(id_col, str) and id_col:
                return id_col
    except Exception as e:
        log.debug(f"Could not resolve id_column from input FeatureSet '{fs_name}': {e}")
    return None


def _infer_key_col(df: pd.DataFrame, artifact=None, explicit_id_col: Optional[str] = None) -> Optional[str]:
    """Infer a row-identifier column from an explicit/artifact ``id_column`` or common names."""
    for candidate in (explicit_id_col, getattr(artifact, "id_column", None)):
        if isinstance(candidate, str) and candidate in df.columns:
            return candidate
    lower_map = {str(c).lower(): c for c in df.columns}
    for candidate in _COMMON_KEY_COLS:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _infer_smiles_col(df: pd.DataFrame) -> Optional[str]:
    """Return the SMILES column name (case-insensitive) if present in ``df``."""
    for col in df.columns:
        if str(col).lower() == "smiles":
            return col
    return None


def _infer_target_col(artifact, type_slug: str, df: pd.DataFrame) -> Optional[str]:
    """Resolve an explicit numeric regression target from ``workbench_target`` metadata if present.

    Note: DataSources and FeatureSets can feed multiple Models with different targets, so
    Model Readiness for a specific ``(FeatureSet, target)`` pair lives in the Model's
    Auto Model Performance report unless ``target=`` or ``workbench_target`` is explicitly set.
    """
    try:
        meta = artifact.workbench_meta() or {}
    except Exception:
        meta = {}
    meta_target = meta.get("workbench_target")
    if meta_target:
        resolved = resolve_primary_target(meta_target)
        if resolved in df.columns and pd.api.types.is_numeric_dtype(df[resolved]):
            return resolved
    return None


_DEFAULT_MAX_ROWS = 100_000


def _pull_artifact_dataframe(artifact, limit: int = _DEFAULT_MAX_ROWS) -> Optional[pd.DataFrame]:
    """Retrieve the artifact's full DataFrame (up to ``limit`` rows), minus AWS internal columns.

    Prefers ``pull_dataframe(limit=...)``, then Athena ``SELECT * LIMIT ...`` for raw
    ``AthenaSource`` instances, falling back to ``sample()`` only for lightweight stubs.
    """
    df = None
    if hasattr(artifact, "pull_dataframe"):
        try:
            df = artifact.pull_dataframe(limit=limit)
        except Exception as e:
            log.warning(f"Could not pull dataframe for '{artifact.name}': {e}")
    elif hasattr(artifact, "query") and hasattr(artifact, "table"):
        try:
            df = artifact.query(f'SELECT * FROM "{artifact.table}" LIMIT {limit}')
        except Exception as e:
            log.warning(f"Could not query table for '{artifact.name}': {e}")
    if (df is None or not isinstance(df, pd.DataFrame) or df.empty) and hasattr(artifact, "sample"):
        try:
            df = artifact.sample()
        except Exception as e:
            log.warning(f"Could not sample '{artifact.name}': {e}")
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    drop_cols = [c for c in df.columns if str(c).lower() in _AWS_INTERNAL_COLS]
    return df.drop(columns=drop_cols) if drop_cols else df


def _build_data_quality_auto_report(
    artifact,
    type_slug: str,
    display_type: str,
    generated: datetime,
    key: Optional[str] = None,
    target: Optional[str] = None,
    readiness: bool = True,
) -> Optional[Report]:
    """Build an Auto Data Quality report for a DataSource or FeatureSet (matches data_quality_report)."""
    df = _pull_artifact_dataframe(artifact)
    if df is None:
        log.info(f"No data available for {display_type} '{artifact.name}'; skipping Auto Data Quality report.")
        return None

    key_col = key if (key and key in df.columns) else _infer_key_col(df, artifact=artifact)
    smiles_col = _infer_smiles_col(df)
    target_col = target if (target and target in df.columns) else _infer_target_col(artifact, type_slug, df)

    dq = data_quality(
        df,
        key=key_col,
        target=target_col,
        smiles_col=smiles_col,
        readiness=readiness,
    )

    n_warnings = len(dq.findings[dq.findings["severity"] == "warn"]) if not dq.findings.empty else 0
    verdict = f"{n_warnings} warning{'s' if n_warnings != 1 else ''} found" if n_warnings else "no warnings found"
    target_note = f", target={target_col}" if target_col else ""
    row_note = (
        f"{len(df):,} rows (capped at {_DEFAULT_MAX_ROWS:,})" if len(df) >= _DEFAULT_MAX_ROWS else f"{len(df):,} rows"
    )
    summary_text = (
        f"Auto Data Quality report for {display_type} '{artifact.name}' "
        f"({row_note} x {len(df.columns)} columns{target_note}; {verdict})."
    )
    filters = [
        f"{display_type}: {artifact.name} ({row_note} x {len(df.columns)} columns)",
        f"Generated: {_fmt_timestamp(generated)}",
    ]
    if target_col:
        filters.append(f"Target: {target_col}")

    report = Report(
        title=f"Auto Data Quality: {artifact.name}",
        name=f"auto_{type_slug}_{artifact.name}",
        summary=summary_text,
        filters=filters,
        input_info=_resolve_input_info(artifact, type_slug, df=df),
    )
    report.add(sections.data_quality(dq, title="Data quality", about=artifact.name))
    report.add(
        sections.dataset_profile(
            df,
            key=key_col,
            smiles_col=smiles_col,
            title="Dataset profile",
            about=artifact.name,
        )
    )
    return report


def _resolve_model_predictions(model) -> tuple[Optional[str], Optional[pd.DataFrame]]:
    """Find the best available captured predictions for a Model (default run -> validation -> training)."""
    candidates: list[str] = []
    if hasattr(model, "default_inference_run"):
        try:
            default_run = model.default_inference_run()
            if default_run:
                candidates.append(default_run)
        except Exception as e:
            log.debug(f"Could not resolve default_inference_run for '{model.name}': {e}")
    for fallback in ("validation", "training"):
        if fallback not in candidates:
            candidates.append(fallback)

    for run_name in candidates:
        try:
            df = model.get_inference_predictions(run_name)
        except Exception as e:
            log.debug(f"Could not pull '{run_name}' predictions for '{model.name}': {e}")
            continue
        if isinstance(df, pd.DataFrame) and not df.empty:
            return run_name, df
    return None, None


def _build_classifier_auto_report(model, run_name: Optional[str], generated: datetime) -> Optional[Report]:
    """Build a compact Auto Model Performance report for a Classifier from stored metrics/confusion matrix."""
    metrics_df = None
    cm_df = None
    capture = run_name or "default"
    if hasattr(model, "get_inference_metrics"):
        try:
            metrics_df = model.get_inference_metrics(capture)
        except Exception as e:
            log.debug(f"Could not pull classifier metrics for '{model.name}': {e}")
    if hasattr(model, "confusion_matrix"):
        try:
            cm_df = model.confusion_matrix(capture)
        except Exception as e:
            log.debug(f"Could not pull confusion matrix for '{model.name}': {e}")

    has_metrics = isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty
    has_cm = isinstance(cm_df, pd.DataFrame) and not cm_df.empty
    if not has_metrics and not has_cm:
        return None

    target = model.target() if hasattr(model, "target") else None
    target_str = str(target) if target else "classification"
    filters = [
        f"Model: {model.name} (classifier, target={target_str})",
        f"Inference run: {capture}",
        f"Generated: {_fmt_timestamp(generated)}",
    ]

    def _df_to_cells(df: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
        display = df.reset_index() if df.index.name or not isinstance(df.index, pd.RangeIndex) else df
        cols = [str(c) for c in display.columns]
        rows = [
            [f"{v:.3g}" if isinstance(v, float) else ("" if pd.isna(v) else str(v)) for v in row]
            for row in display.head(15).itertuples(index=False)
        ]
        return cols, rows

    def build_pages(report: Report):
        flow = Paginator(report, f"Model performance: {target_str}", f"Classifier evaluation ({capture}).")
        if has_metrics:
            flow.label("Classification metrics")
            cols, rows = _df_to_cells(metrics_df)
            flow.table(cols, rows)
        if has_cm:
            flow.heading("Confusion matrix")
            cols, rows = _df_to_cells(cm_df)
            flow.table(cols, rows)
        return flow.figs

    card = Summary(
        label="Classification performance",
        headline=f"Classifier evaluation on '{capture}' for {model.name}.",
        stats=[("Run", str(capture)), ("Target", target_str)],
        size="half_height",
    )
    report = Report(
        title=f"Auto Model Performance: {model.name}",
        name=f"auto_models_{model.name}",
        summary=f"Auto Model Performance report for classifier '{model.name}' ({capture}).",
        filters=filters,
        input_info=_resolve_input_info(model, "models"),
    )
    report.add(Section(pages=[build_pages], frames={}, summary=card, about=[model.name]))
    return report


def _build_model_readiness_section(
    model,
    target: str,
    pred_df: pd.DataFrame,
    key_col: Optional[str],
) -> Optional[Section]:
    """Compute a Model Readiness & Data Ceiling section for a Model's ``(FeatureSet, target)`` pair."""
    readiness_df = None
    fs_key = key_col

    # Prefer the Model's input FeatureSet dataframe (full training table + all features/metadata)
    if hasattr(model, "meta") and hasattr(model, "get_input"):
        try:
            raw_input = str(model.get_input() or "").strip()
            if raw_input and raw_input.lower() not in {"unknown", "none", "dataframe"}:
                from workbench.core.artifacts.feature_set_core import FeatureSetCore

                fs = FeatureSetCore(raw_input)
                if fs.exists():
                    pulled = _pull_artifact_dataframe(fs)
                    if isinstance(pulled, pd.DataFrame) and not pulled.empty and target in pulled.columns:
                        readiness_df = pulled
                        fs_key = _infer_key_col(readiness_df, artifact=fs, explicit_id_col=key_col)
        except Exception as e:
            log.debug(f"Could not pull input FeatureSet for model_readiness on '{model.name}': {e}")

    if readiness_df is None:
        readiness_df = pred_df

    r_smiles = _infer_smiles_col(readiness_df)
    r_features = None
    if hasattr(model, "features"):
        try:
            raw_feats = model.features() or []
            present = [
                f for f in raw_feats if f in readiness_df.columns and pd.api.types.is_numeric_dtype(readiness_df[f])
            ]
            if present:
                r_features = present
        except Exception:
            pass

    if not r_smiles and not r_features:
        return None
    if len(readiness_df) < 25:
        return None

    # Use compound-level replicate key when available (e.g. udm_mol_id/compound_id/smiles) for noise floor
    lower_map = {str(c).lower(): c for c in readiness_df.columns}
    rep_key = next((lower_map[c] for c in ("udm_mol_id", "compound_id", "mol_id") if c in lower_map), None)
    if rep_key is None:
        rep_key = r_smiles or fs_key

    try:
        from workbench.algorithms.models.model_readiness import model_readiness
        from workbench.utils.pandas_utils import noise_floor

        nf = noise_floor(readiness_df, target, replicate_key=rep_key) if rep_key else None
        mr = model_readiness(
            readiness_df,
            target,
            features=r_features,
            smiles_col=r_smiles,
            key=fs_key,
            replicate_key=rep_key,
        )
        if mr is None:
            return None
        return sections.model_readiness(mr, noise=nf, title="Data ceiling & model readiness", about=model.name)
    except Exception as e:
        log.debug(f"Skipping model_readiness section for '{model.name}': {e}")
        return None


def _build_model_performance_auto_report(model, generated: datetime, *, readiness: bool = True) -> Optional[Report]:
    """Build an Auto Model Performance report for a Model."""
    raw_type = getattr(model, "model_type", None)
    model_type_val = getattr(raw_type, "value", str(raw_type or "")).lower()

    run_name, pred_df = _resolve_model_predictions(model)

    if model_type_val == "classifier":
        return _build_classifier_auto_report(model, run_name, generated)

    if model_type_val and model_type_val not in _REGRESSOR_TYPES:
        log.info(f"Model '{model.name}' has type '{model_type_val}'; skipping Auto Model Performance report.")
        return None

    if pred_df is None:
        log.info(f"No captured predictions available for Model '{model.name}'; skipping Auto Model Performance report.")
        return None

    raw_target = model.target() if hasattr(model, "target") else None
    target = resolve_primary_target(raw_target) if raw_target else None
    if not target or target not in pred_df.columns:
        log.info(f"Target '{target}' not found in predictions for Model '{model.name}'; skipping auto report.")
        return None

    pred_col = f"{target}_pred" if f"{target}_pred" in pred_df.columns else "prediction"
    if pred_col not in pred_df.columns:
        log.info(f"Prediction column '{pred_col}' not found for Model '{model.name}'; skipping auto report.")
        return None

    key_col = _infer_key_col(pred_df, artifact=model, explicit_id_col=_model_input_id_column(model))
    smiles_col = _infer_smiles_col(pred_df)
    features = None
    if smiles_col is None and hasattr(model, "features"):
        try:
            raw_feats = model.features() or []
            present = [f for f in raw_feats if f in pred_df.columns and pd.api.types.is_numeric_dtype(pred_df[f])]
            if len(present) >= 2:
                features = present
        except Exception as e:
            log.debug(f"Could not inspect features for Model '{model.name}': {e}")

    perf_section = sections.performance(
        pred_df,
        target,
        prediction=pred_col,
        key=key_col,
        smiles_col=smiles_col,
        features=features,
        about=model.name,
    )
    filters = [
        f"Model: {model.name} ({model_type_val or 'regressor'})",
        f"Target: {target} | Run: {run_name} ({len(pred_df):,} rows)",
        f"Generated: {_fmt_timestamp(generated)}",
    ]

    report = Report(
        title=f"Auto Model Performance: {model.name}",
        name=f"auto_models_{model.name}",
        summary=f"Auto Model Performance report for '{model.name}' scored on {run_name} ({len(pred_df):,} rows).",
        filters=filters,
        input_info=_resolve_input_info(model, "models", df=pred_df),
    )
    report.add(perf_section)
    if readiness:
        readiness_section = _build_model_readiness_section(model, target, pred_df, key_col)
        if readiness_section is not None:
            report.add(readiness_section)
    return report


def build_auto_report(
    artifact,
    generated_at: Optional[datetime] = None,
    *,
    key: Optional[str] = None,
    target: Optional[str] = None,
    readiness: bool = True,
) -> Optional[Report]:
    """Build the appropriate auto-report :class:`Report` for a Workbench Artifact, or None.

    - DataSource / FeatureSet -> ``Auto Data Quality`` (with noise floor + Model Readiness when
      a target is provided, set in ``workbench_target``, or resolved from a downstream Model)
    - Model -> ``Auto Model Performance``
    - Endpoint (and unsupported artifact types) -> ``None``

    Args:
        artifact (Artifact): A Workbench DataSource, FeatureSet, Model, or Endpoint.
        generated_at (Optional[datetime]): Override report generation timestamp (Defaults to now UTC).
        key (Optional[str]): Explicit key column for Data Quality reports.
        target (Optional[str]): Explicit target column for Data Quality + Model Readiness reports.
        readiness (bool): Run ``model_readiness`` when target + features/SMILES exist (Defaults to True).

    Returns:
        Optional[Report]: A ready-to-save/upload Report, or None if not applicable/available.
    """
    type_slug, display_type = artifact_type_info(artifact)
    generated = generated_at or datetime.now(timezone.utc)

    # Skip internal SageMaker Feature Store backing tables (the FeatureSet itself owns the report)
    if type_slug == "data_sources" and getattr(artifact, "database", None) == "sagemaker_featurestore":
        log.debug(f"Skipping auto report for FeatureStore backing table '{artifact.name}'.")
        return None

    if type_slug in ("data_sources", "feature_sets"):
        return _build_data_quality_auto_report(
            artifact, type_slug, display_type, generated, key=key, target=target, readiness=readiness
        )
    if type_slug == "models":
        return _build_model_performance_auto_report(artifact, generated, readiness=readiness)
    return None


def publish_auto_report(
    artifact,
    report_store=None,
    generated_at: Optional[datetime] = None,
    publish_frames: bool = False,
    *,
    key: Optional[str] = None,
    target: Optional[str] = None,
    readiness: bool = True,
) -> Optional[str]:
    """Build an auto report, upload it to ReportStore, and link it on the artifact.

    Returns ``None`` without touching ReportStore or artifact metadata when no auto
    report applies (e.g. Endpoints, or Models with no captured predictions yet).

    Args:
        artifact (Artifact): The Workbench artifact to report on.
        report_store (Optional[ReportStoreCore]): Store to upload to (defaults to ``ReportStore()``).
        generated_at (Optional[datetime]): Override report generation timestamp (Defaults to now UTC).
        publish_frames (bool): Whether to also publish detail frames to ``DFStore`` (Defaults to False).
        key (Optional[str]): Explicit key column for Data Quality reports.
        target (Optional[str]): Explicit target column for Data Quality + Model Readiness reports.
        readiness (bool): Run ``model_readiness`` when target + features/SMILES exist (Defaults to True).

    Returns:
        Optional[str]: Normalized ReportStore location (e.g. ``"/models/abalone_regression/auto/model_performance"``),
            or None.
    """
    type_slug, display_type = artifact_type_info(artifact)
    report = build_auto_report(artifact, generated_at=generated_at, key=key, target=target, readiness=readiness)
    if report is None:
        log.info(f"No auto report generated for {display_type} '{artifact.name}'.")
        return None

    if report_store is None:
        from workbench.api.report_store import ReportStore

        report_store = ReportStore()

    location = auto_report_location(type_slug, artifact.name)
    stored_location = report_store.upsert(
        location,
        report,
        metadata={
            "kind": "auto",
            "artifact_type": type_slug,
            "artifact_label": display_type,
            "artifact": artifact.name,
        },
        publish_frames=publish_frames,
    )
    artifact.add_report(stored_location)
    log.info(f"Published auto report for {display_type} '{artifact.name}' -> {stored_location}")
    return stored_location
