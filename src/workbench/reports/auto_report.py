"""Auto reports: lightweight PDF reports generated automatically when an artifact is onboarded.

Starts intentionally simple (artifact identity, timestamps, and metadata) and is
structured as a ``workbench.reports.Report`` so richer sections (Data Quality,
Model Readiness, Model Performance) can be plugged in later without changing callers.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Optional

from workbench.reports.paginator import Paginator
from workbench.reports.report import Report, Section, Summary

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

# Keys already presented in the Core Details table (or noisy raw blobs better suited for future sections)
_CORE_KEYS = {
    "name",
    "created",
    "modified",
    "size",
    "input",
    "health_tags",
    "aws_arn",
    "path",
    "workbench_status",
    "workbench_owner",
    "workbench_tags",
    "workbench_health_tags",
    "workbench_input",
    "workbench_reports",
    "workbench_created",
}
_SKIP_BLOB_KEYS = {
    "workbench_details",
    "workbench_descriptive_stats",
    "workbench_value_counts",
    "workbench_column_stats",
    "descriptive_stats",
    "value_counts",
    "column_stats",
}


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


def auto_report_location(artifact_type: str, artifact_name: str) -> str:
    """Return the canonical ReportStore logical location for an artifact's auto report."""
    return f"/auto/{artifact_type}/{artifact_name}"


def _fmt_datetime(value: Any, date_only: bool = False) -> str:
    """Format a datetime or ISO string concisely for report tables and tiles."""
    if value is None or value == "":
        return "-"
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value
        return dt.strftime("%Y-%m-%d") if date_only else dt.strftime("%Y-%m-%d %H:%M UTC")
    text = str(value).strip()
    return text[:10] if date_only and len(text) >= 10 else text


def _fmt_size(size_mb: Any) -> str:
    """Format artifact size in MB cleanly."""
    if size_mb is None:
        return "-"
    try:
        val = float(size_mb)
    except (TypeError, ValueError):
        return str(size_mb)
    if val == 0:
        return "0 MB"
    if val < 0.01:
        return "<0.01 MB"
    return f"{val:.2f} MB"


def _fmt_meta_value(value: Any, max_len: int = 84) -> str:
    """Format an arbitrary metadata value into a single compact table cell string."""
    if value is None or value == "" or value == [] or value == {}:
        return "-"
    if isinstance(value, datetime):
        return _fmt_datetime(value)
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
        if len(items) <= 5:
            text = ", ".join(items)
        else:
            text = f"{len(items)} items: {', '.join(items[:4])}, ..."
    elif isinstance(value, dict):
        if len(value) <= 5 and all(not isinstance(v, (dict, list)) for v in value.values()):
            text = ", ".join(f"{k}={v}" for k, v in value.items())
        else:
            text = f"{len(value)} entries"
    else:
        text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _clean_meta_label(key: str) -> str:
    """Turn a metadata key like ``workbench_model_type`` into ``Model Type``."""
    stripped = key[len("workbench_") :] if key.startswith("workbench_") else key
    return stripped.replace("_", " ").strip().title() or key


def build_auto_report(artifact, generated_at: Optional[datetime] = None) -> Report:
    """Build a starter auto-report :class:`Report` for any Workbench Artifact.

    Args:
        artifact (Artifact): Any DataSource, FeatureSet, Model, Endpoint, or LocalArtifact.
        generated_at (Optional[datetime]): Override report generation timestamp (Defaults to now UTC).

    Returns:
        Report: A ready-to-save/upload Report instance.
    """
    type_slug, display_type = artifact_type_info(artifact)
    generated = generated_at or datetime.now(timezone.utc)
    generated_str = _fmt_datetime(generated)
    generated_date = _fmt_datetime(generated, date_only=True)

    summary_data = dict(artifact.summary() or {})
    name = summary_data.get("name") or artifact.name
    status = str(summary_data.get("workbench_status") or "unknown")
    owner = str(summary_data.get("workbench_owner") or "unknown")
    input_ref = str(summary_data.get("input") or "unknown")
    size_str = _fmt_size(summary_data.get("size"))
    created_str = _fmt_datetime(summary_data.get("created"))
    created_date = _fmt_datetime(summary_data.get("created"), date_only=True)
    modified_str = _fmt_datetime(summary_data.get("modified"))

    # Tags (handle both list and tag_delimiter-joined string)
    raw_tags = summary_data.get("workbench_tags")
    if isinstance(raw_tags, str):
        tags = [t for t in raw_tags.split(getattr(artifact, "tag_delimiter", "::")) if t]
    elif isinstance(raw_tags, (list, tuple)):
        tags = [str(t) for t in raw_tags if t]
    else:
        tags = []

    raw_health = summary_data.get("health_tags") or []
    health_tags = [str(t) for t in raw_health if t] if isinstance(raw_health, (list, tuple)) else [str(raw_health)]

    # Extra artifact-specific metadata rows
    extra_rows = []
    for key in sorted(summary_data.keys()):
        if key in _CORE_KEYS or key in _SKIP_BLOB_KEYS:
            continue
        formatted = _fmt_meta_value(summary_data[key])
        if formatted != "-":
            extra_rows.append([_clean_meta_label(key), formatted])

    core_rows = [
        ["Name", str(name)],
        ["Type", display_type],
        ["Status", status],
        ["Owner", owner],
        ["Input", input_ref],
        ["Size", size_str],
        ["Created", created_str],
        ["Modified", modified_str],
        ["Generated", generated_str],
        ["Tags", ", ".join(tags) if tags else "-"],
        ["Health", ", ".join(health_tags) if health_tags else "Healthy"],
    ]
    if summary_data.get("aws_arn"):
        core_rows.append(["AWS ARN", _fmt_meta_value(summary_data["aws_arn"], max_len=92)])

    def metadata_pages(report: Report):
        flow = Paginator(
            report,
            f"{display_type} metadata",
            f"Auto-generated snapshot captured on {generated_str}.",
        )
        flow.tiles(
            [
                ("Type", display_type),
                ("Status", status),
                ("Size", size_str),
                ("Owner", _fmt_meta_value(owner, max_len=18)),
            ]
        )
        flow.label("Core artifact details")
        flow.table(["Field", "Value"], core_rows, aligns=["left", "left"])

        if extra_rows:
            flow.heading("Artifact metadata")
            flow.table(["Field", "Value"], extra_rows, aligns=["left", "left"])

        return flow.figs

    # Summary page filters & card
    filters = [
        f"{display_type}: {name}",
        f"Generated: {generated_str}",
        f"Status: {status} | Owner: {owner}",
    ]
    if input_ref and input_ref != "unknown":
        filters.append(f"Input: {input_ref}")

    field_count = len(core_rows) + len(extra_rows)
    card = Summary(
        label="Metadata",
        headline=f"{display_type} '{name}' snapshot ({generated_date}).",
        stats=[("Size", size_str), ("Created", created_date), ("Fields", str(field_count))],
        hero=(status.capitalize(), "status"),
        needs_action=bool(health_tags),
        size="half_height",
    )

    report = Report(
        title=f"{display_type}: {name}",
        name=f"auto_{type_slug}_{name}",
        summary=f"Auto-generated artifact report for {display_type} '{name}' ({generated_date}).",
        filters=filters,
    )
    report.add(Section(pages=[metadata_pages], frames={}, summary=card, about=[str(name)]))
    return report


def publish_auto_report(artifact, report_store=None, generated_at: Optional[datetime] = None) -> str:
    """Build an auto report, upload it to ReportStore, and link it on the artifact.

    Args:
        artifact (Artifact): The Workbench artifact to report on.
        report_store (Optional[ReportStoreCore]): Store to upload to (defaults to ``ReportStore()``).
        generated_at (Optional[datetime]): Override report generation timestamp (Defaults to now UTC).

    Returns:
        str: Normalized ReportStore location (e.g. ``"/auto/models/abalone_regression"``).
    """
    if report_store is None:
        from workbench.api.report_store import ReportStore

        report_store = ReportStore()

    type_slug, display_type = artifact_type_info(artifact)
    location = auto_report_location(type_slug, artifact.name)
    report = build_auto_report(artifact, generated_at=generated_at)

    stored_location = report_store.upsert(
        location,
        report,
        metadata={
            "kind": "auto",
            "artifact_type": type_slug,
            "artifact_label": display_type,
            "artifact": artifact.name,
        },
        publish_frames=False,
    )
    artifact.add_report(stored_location)
    log.info(f"Published auto report for {display_type} '{artifact.name}' -> {stored_location}")
    return stored_location
