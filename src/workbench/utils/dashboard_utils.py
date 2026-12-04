"""Dashboard URL helpers.

The dashboard base URL comes from the `DASHBOARD_URL` config value. It is not
discoverable from AWS: the CDK stack only records the load balancer's DNS name,
and deployments usually sit behind a friendly domain that nothing in the stack
knows about.
"""

import webbrowser
from typing import Optional
from urllib.parse import quote

# Workbench Imports
from workbench.utils.config_manager import ConfigManager

# Artifact type -> dashboard page
PAGE_FOR_TYPE = {
    "data_source": "data_sources",
    "feature_set": "feature_sets",
    "model": "models",
    "endpoint": "endpoints",
    "pipeline": "ml_pipelines",
}


def dashboard_url() -> Optional[str]:
    """The configured dashboard base URL, or None if not set.

    Returns:
        Optional[str]: Base URL without a trailing slash.
    """
    url = ConfigManager().get_config("DASHBOARD_URL")
    return url.rstrip("/") if url else None


def artifact_url(artifact_type: str, name: str) -> Optional[str]:
    """Build a deep link to an artifact's dashboard page.

    Args:
        artifact_type (str): One of data_source, feature_set, model, endpoint, pipeline.
        name (str): The artifact name.

    Returns:
        Optional[str]: The URL, or None if DASHBOARD_URL is unset or the type is unknown.
    """
    base = dashboard_url()
    page = PAGE_FOR_TYPE.get(artifact_type)
    if not base or not page:
        return None
    return f"{base}/{page}?name={quote(name, safe='')}"


# Sentinel origin stamped into PDF /URI links when DASHBOARD_URL is unset at
# generation time. The Dashboard's `/report/<path>` route rewrites this origin
# (as well as any configured DASHBOARD_URL) to the active request host on the fly.
DEFAULT_REPORT_LINK_ORIGIN = "https://workbench.dashboard"


def report_dashboard_url(location: str, fallback_origin: Optional[str] = None) -> Optional[str]:
    """Build a full Dashboard URL for a ReportStore logical location.

    Args:
        location (str): Logical ReportStore path (e.g. ``"/feature_sets/aqsol_features/auto/data_quality"``).
        fallback_origin (Optional[str]): Optional fallback origin (such as
            ``DEFAULT_REPORT_LINK_ORIGIN``) used when ``DASHBOARD_URL`` is unset so
            the Dashboard's ``/report/...`` route can rewrite the link to the active host.

    Returns:
        Optional[str]: Full URL (e.g. ``"https://.../report/feature_sets/aqsol_features/auto/data_quality"``),
            or None if both ``DASHBOARD_URL`` and ``fallback_origin`` are unset.
    """
    base = dashboard_url() or (fallback_origin.rstrip("/") if fallback_origin else None)
    if not base or not location:
        return None
    cleaned = location.strip().strip("/")
    if cleaned.lower().endswith(".pdf"):
        cleaned = cleaned[:-4].rstrip("/")
    if not cleaned:
        return None
    return f"{base}/report/{quote(cleaned, safe='/')}"


def open_page(page: str = "") -> Optional[str]:
    """Open a dashboard page in the browser (e.g. "contests", "models", "" for main).

    Args:
        page (str): Dashboard page path, without a leading slash.

    Returns:
        Optional[str]: The URL opened, or None if DASHBOARD_URL is unset.
    """
    base = dashboard_url()
    if not base:
        return None
    url = f"{base}/{page}" if page else base
    webbrowser.open(url)
    return url


def open_artifact(artifact_type: str, name: str) -> Optional[str]:
    """Open an artifact's dashboard page in the default browser.

    Args:
        artifact_type (str): One of data_source, feature_set, model, endpoint, pipeline.
        name (str): The artifact name.

    Returns:
        Optional[str]: The URL opened, or None if DASHBOARD_URL is unset.
    """
    url = artifact_url(artifact_type, name)
    if url:
        webbrowser.open(url)
    return url
