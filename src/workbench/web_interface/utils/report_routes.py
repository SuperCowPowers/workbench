"""Flask routes for serving PDF reports from ReportStore in the Workbench Dashboard."""

import logging
from pathlib import Path
from urllib.parse import quote

from flask import Response, request

from workbench.core.report_store_core import ReportStoreCore

log = logging.getLogger("workbench")

REPORT_ROUTE_PREFIX = "/report"


def report_url(location: str, download: bool = False) -> str:
    """Build the Dashboard URL path for a ReportStore logical location.

    Args:
        location (str): Logical ReportStore path (e.g. ``"/auto/models/abalone_regression"``).
        download (bool): Append ``?download=1`` to hint an attachment download (Defaults to False).

    Returns:
        str: URL path such as ``"/report/auto/models/abalone_regression"``.
    """
    normalized = ReportStoreCore._normalize_location(location)
    encoded = quote(normalized.lstrip("/"), safe="/")
    suffix = "?download=1" if download else ""
    return f"{REPORT_ROUTE_PREFIX}/{encoded}{suffix}"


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
