"""Flask routes for serving PDF reports from ReportStore in the Workbench Dashboard."""

import io
import logging
from pathlib import Path
from urllib.parse import quote

from flask import Response, request

from workbench.core.report_store_core import ReportStoreCore
from workbench.utils.dashboard_utils import DEFAULT_REPORT_LINK_ORIGIN, dashboard_url

log = logging.getLogger("workbench")

REPORT_ROUTE_PREFIX = "/report"


def _rewrite_report_urls(pdf_bytes: bytes, configured_base: str | None, request_base: str) -> bytes:
    """Rewrite internal Dashboard ``/report/...`` PDF links to the active Dashboard origin.

    Stored PDFs carry either the configured ``DASHBOARD_URL`` (so downloaded/shared PDFs open on
    the deployed Dashboard) or ``DEFAULT_REPORT_LINK_ORIGIN`` when ``DASHBOARD_URL`` was unset at
    generation time. When served from the Dashboard, rewrite any matching ``/URI`` link
    annotations on the fly to the active request origin (e.g. ``https://factory-dev...`` or
    ``http://localhost:8000``).
    """
    new_prefix = f"{request_base.rstrip('/')}{REPORT_ROUTE_PREFIX}/"
    old_prefixes = []
    for base in (configured_base, DEFAULT_REPORT_LINK_ORIGIN):
        if base:
            prefix = f"{base.rstrip('/')}{REPORT_ROUTE_PREFIX}/"
            if prefix != new_prefix and prefix not in old_prefixes:
                old_prefixes.append(prefix)
    if not old_prefixes:
        return pdf_bytes

    try:
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import NameObject, TextStringObject

        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
        changed = False
        for page in writer.pages:
            for ref in page.get("/Annots") or []:
                annot = ref.get_object()
                action = annot.get("/A")
                if action is None:
                    continue
                action_obj = action.get_object()
                uri = action_obj.get("/URI")
                if isinstance(uri, str):
                    for old_prefix in old_prefixes:
                        if uri.startswith(old_prefix):
                            action_obj[NameObject("/URI")] = TextStringObject(new_prefix + uri[len(old_prefix) :])
                            changed = True
                            break
        if not changed:
            return pdf_bytes
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()
    except Exception as e:
        log.debug(f"Could not rewrite PDF report URLs: {e}")
        return pdf_bytes


def report_url(location: str, download: bool = False) -> str:
    """Build the Dashboard URL path for a ReportStore logical location.

    Args:
        location (str): Logical ReportStore path (e.g. ``"/models/abalone_regression/auto/model_performance"``).
        download (bool): Append ``?download=1`` to hint an attachment download (Defaults to False).

    Returns:
        str: URL path such as ``"/report/models/abalone_regression/auto/model_performance"``.
    """
    normalized = ReportStoreCore._normalize_location(location)
    encoded = quote(normalized.lstrip("/"), safe="/")
    suffix = "?download=1" if download else ""
    return f"{REPORT_ROUTE_PREFIX}/{encoded}{suffix}"


def _request_origin() -> str:
    """Resolve the public origin of the active request, honoring reverse-proxy headers (ALB/CloudFront)."""
    scheme = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip() or request.scheme
    host = request.headers.get("X-Forwarded-Host", "").split(",")[0].strip() or request.host
    return f"{scheme}://{host}"


def register_report_routes(server, report_store: ReportStoreCore | None = None):
    """Register ``GET /report/<path:location>`` on a Flask server to stream PDFs from ReportStore.

    Args:
        server: Flask app instance (e.g. ``dash_app.server``).
        report_store (Optional[ReportStoreCore]): Optional store instance (primarily for testing).
            When omitted, :class:`workbench.api.ReportStore` is instantiated lazily on first request.
    """
    store_holder = {"store": report_store}

    def _get_store() -> ReportStoreCore:
        if store_holder["store"] is None:
            from workbench.api.report_store import ReportStore

            store_holder["store"] = ReportStore()
        return store_holder["store"]

    @server.route(f"{REPORT_ROUTE_PREFIX}/<path:location>", methods=["GET"])
    def serve_report(location: str):
        try:
            normalized = ReportStoreCore._normalize_location(f"/{location}")
        except ValueError:
            return Response("Invalid report location", status=400, mimetype="text/plain")

        try:
            pdf_bytes = _get_store().get(normalized)
        except Exception as e:
            log.error(f"Error serving report '{normalized}': {e}")
            return Response("Failed to retrieve report", status=500, mimetype="text/plain")

        if pdf_bytes is None:
            return Response(f"Report not found: {normalized}", status=404, mimetype="text/plain")

        pdf_bytes = _rewrite_report_urls(pdf_bytes, dashboard_url(), _request_origin())

        download = request.args.get("download", "").lower() in {"1", "true", "yes"}
        disposition = "attachment" if download else "inline"
        filename = f"{Path(normalized).name}.pdf"

        return Response(
            pdf_bytes,
            status=200,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f'{disposition}; filename="{filename}"',
                "Cache-Control": "no-cache",
            },
        )
