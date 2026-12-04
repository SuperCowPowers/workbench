"""Tests for Dashboard PDF serving routes, reports_to_markdown, and artifact detail plugins."""

from datetime import datetime, timezone
import io
from unittest.mock import MagicMock

from botocore.exceptions import ClientError
from flask import Flask
import pytest

from workbench.core.report_store_core import ReportStoreCore
from workbench.utils.markdown_utils import report_display_label, reports_to_markdown
from workbench.web_interface.utils.report_routes import register_report_routes, report_url

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


class _MiniS3Client:
    def __init__(self):
        self.objects: dict[str, dict] = {}

    def put_object(self, Bucket, Key, Body, ContentType="", ContentDisposition="", Metadata=None):
        self.objects[Key] = {
            "Body": Body,
            "ContentType": ContentType,
            "Metadata": dict(Metadata or {}),
            "LastModified": datetime(2026, 12, 2, 19, 0, 0, tzinfo=timezone.utc),
        }

    def get_object(self, Bucket, Key):
        entry = self.objects.get(Key)
        if entry is None:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, "GetObject")
        return {
            "Body": io.BytesIO(entry["Body"]),
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "LastModified": entry["LastModified"],
            "Metadata": dict(entry["Metadata"]),
        }


class _MiniSession:
    def __init__(self, client):
        self._client = client

    def client(self, service_name: str):
        assert service_name == "s3"
        return self._client


@pytest.fixture
def flask_client():
    store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_MiniSession(_MiniS3Client()))
    store.upsert("/auto/models/cmax_xgb", SAMPLE_PDF)
    store.upsert("/harmony/cmax/cmax model", SAMPLE_PDF)

    app = Flask(__name__)
    register_report_routes(app, report_store=store)
    return app.test_client()


def test_report_url_helper():
    assert report_url("/auto/models/cmax_xgb") == "/report/auto/models/cmax_xgb"
    assert report_url("harmony/cmax/my report.pdf") == "/report/harmony/cmax/my%20report"
    assert report_url("/auto/models/cmax_xgb", download=True) == "/report/auto/models/cmax_xgb?download=1"


def test_serve_report_inline_and_download(flask_client):
    resp = flask_client.get("/report/auto/models/cmax_xgb")
    assert resp.status_code == 200
    assert resp.mimetype == "application/pdf"
    assert resp.headers["Content-Disposition"] == 'inline; filename="cmax_xgb.pdf"'
    assert resp.data == SAMPLE_PDF

    # Trailing .pdf and URL-encoded space both resolve cleanly
    resp_pdf = flask_client.get("/report/harmony/cmax/cmax%20model.pdf")
    assert resp_pdf.status_code == 200
    assert resp_pdf.data == SAMPLE_PDF

    # Force download via ?download=1
    resp_dl = flask_client.get("/report/auto/models/cmax_xgb?download=1")
    assert resp_dl.status_code == 200
    assert resp_dl.headers["Content-Disposition"] == 'attachment; filename="cmax_xgb.pdf"'


def test_serve_report_not_found_and_invalid_paths(flask_client):
    assert flask_client.get("/report/does/not/exist").status_code == 404
    assert flask_client.get("/report/.pdf").status_code == 400
    assert flask_client.get("/report/harmony/%2e%2e/secret").status_code == 400


def test_serve_report_rewrites_dashboard_urls_for_local_host(monkeypatch, tmp_path):
    from pypdf import PdfReader
    from workbench.reports import InputInfo, Paginator, Report, Section, Summary

    monkeypatch.setattr(
        "workbench.web_interface.utils.report_routes.dashboard_url",
        lambda: "https://workbench-dashboard.com",
    )

    def page(report):
        flow = Paginator(report, "Metrics", "Smoke test.")
        flow.tiles([("R2", "0.91")])
        return flow.figs

    rep = Report(
        "Model Perf",
        summary="Smoke.",
        input_info=InputInfo(
            kind="FeatureSet",
            name="aqsol_features",
            report_label="Auto Data Quality",
            report_url="https://workbench-dashboard.com/report/auto/feature_sets/aqsol_features",
        ),
    ).add(Section(pages=[page], summary=Summary("Metrics", "Good.", [("R2", "0.91")])))
    pdf_path = tmp_path / "model.pdf"
    rep.save(pdf_path, publish=False)

    store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_MiniSession(_MiniS3Client()))
    store.upsert("/auto/models/aqsol-regression", pdf_path)

    app = Flask(__name__)
    register_report_routes(app, report_store=store)
    resp = app.test_client().get("/report/auto/models/aqsol-regression")
    assert resp.status_code == 200

    reader = PdfReader(io.BytesIO(resp.data))
    uris = [
        str(ref.get_object()["/A"].get_object()["/URI"])
        for ref in (reader.pages[0].get("/Annots") or [])
        if "/A" in ref.get_object() and "/URI" in ref.get_object()["/A"].get_object()
    ]
    assert uris == ["http://localhost/report/auto/feature_sets/aqsol_features"]

    # Also verify sentinel fallback origin rewrites cleanly when DASHBOARD_URL is unset
    from workbench.utils.dashboard_utils import DEFAULT_REPORT_LINK_ORIGIN

    monkeypatch.setattr("workbench.web_interface.utils.report_routes.dashboard_url", lambda: None)
    rep_fallback = Report(
        "Model Perf Fallback",
        summary="Smoke.",
        input_info=InputInfo(
            kind="FeatureSet",
            name="aqsol_features",
            report_label="Auto Data Quality",
            report_url=f"{DEFAULT_REPORT_LINK_ORIGIN}/report/feature_sets/aqsol_features/auto/data_quality",
        ),
    ).add(Section(pages=[page], summary=Summary("Metrics", "Good.", [("R2", "0.91")])))
    pdf_fb = tmp_path / "model_fb.pdf"
    rep_fallback.save(pdf_fb, publish=False)
    store.upsert("/models/aqsol-fallback/auto/model_performance", pdf_fb)

    resp_fb = app.test_client().get(
        "/report/models/aqsol-fallback/auto/model_performance",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "factory-dev.cfx.info.ideayabio.com"},
    )
    assert resp_fb.status_code == 200
    reader_fb = PdfReader(io.BytesIO(resp_fb.data))
    uris_fb = [
        str(ref.get_object()["/A"].get_object()["/URI"])
        for ref in (reader_fb.pages[0].get("/Annots") or [])
        if "/A" in ref.get_object() and "/URI" in ref.get_object()["/A"].get_object()
    ]
    assert uris_fb == [
        "https://factory-dev.cfx.info.ideayabio.com/report/feature_sets/aqsol_features/auto/data_quality"
    ]


def test_report_display_label_and_markdown_rendering():
    assert reports_to_markdown(None) == ""
    assert reports_to_markdown([]) == ""

    # Canonical Option 2 paths
    assert report_display_label("/data_sources/aqsol_data/auto/data_quality") == "Auto Data Quality"
    assert report_display_label("/feature_sets/aqsol_features/auto/data_quality") == "Auto Data Quality"
    assert report_display_label("/models/cmax_xgb/auto/model_performance") == "Auto Model Performance"
    assert report_display_label("/models/cmax_xgb/auto/report") == "Auto Report"
    assert report_display_label("/models/cmax_xgb/custom/cmax_model") == "cmax_model"
    assert report_display_label("/shared/percent_f_model/percent_f_data_quality") == "percent_f_data_quality"

    # Legacy /auto/... paths still render cleanly
    assert report_display_label("/auto/data_sources/aqsol_data") == "Auto Data Quality"
    assert report_display_label("/auto/feature_sets/aqsol_features") == "Auto Data Quality"
    assert report_display_label("/auto/models/cmax_xgb") == "Auto Model Performance"
    assert report_display_label("/auto/other/foo") == "Auto Report"
    assert report_display_label("/harmony/cmax/cmax_model") == "cmax_model"

    # Disambiguate colliding basenames (skipping literal "custom" folder)
    colliding = ["/models/m1/custom/summary", "/models/m2/custom/summary"]
    assert report_display_label("/models/m1/custom/summary", colliding) == "m1 / summary"
    assert report_display_label("/models/m2/custom/summary", colliding) == "m2 / summary"

    md = reports_to_markdown(["/models/cmax_xgb/auto/model_performance", "/models/cmax_xgb/custom/cmax_model.pdf"])
    assert "**Reports:**" in md
    assert (
        "[Auto Model Performance](/report/models/cmax_xgb/auto/model_performance "
        '"/models/cmax_xgb/auto/model_performance")'
    ) in md
    assert '[cmax_model](/report/models/cmax_xgb/custom/cmax_model "/models/cmax_xgb/custom/cmax_model")' in md

    # Special characters in paths are URL-encoded and brackets in labels escaped
    tricky = reports_to_markdown(["/custom/my [v1] (draft)"])
    assert r"\[v1\]" in tricky
    assert "/report/custom/my%20%5Bv1%5D%20%28draft%29" in tricky


@pytest.fixture
def stub_param_store(monkeypatch):
    """Stub ParameterStore so UI plugins (ThemeManager/ModelSummary) import offline without AWS."""
    import workbench.api
    import workbench.api.parameter_store

    fake_ps = MagicMock(get=MagicMock(return_value=None))
    monkeypatch.setattr(workbench.api, "ParameterStore", lambda: fake_ps)
    monkeypatch.setattr(workbench.api.parameter_store, "ParameterStore", lambda: fake_ps)
    return fake_ps


def test_data_details_renders_reports_for_data_source_and_feature_set(stub_param_store):
    from workbench.web_interface.components.plugins.data_details import DataDetails

    plugin = DataDetails()
    container = plugin.create_component("ds-test")
    assert container.children[1].link_target == "_blank"

    base_details = {
        "num_rows": 100,
        "num_columns": 4,
        "created": "2026-12-01",
        "modified": "2026-12-02",
        "workbench_tags": "abalone",
        "input": "s3://bucket/abalone.csv",
        "column_stats": {},
    }

    # No reports -> no Reports section
    md_empty = plugin.data_details_markdown(dict(base_details))
    assert "**Reports:**" not in md_empty

    # DataSource with reports in details
    ds_details = {**base_details, "workbench_reports": ["/auto/data_sources/abalone_data"]}
    md_ds = plugin.data_details_markdown(ds_details)
    assert "(/report/auto/data_sources/abalone_data " in md_ds

    # FeatureSet with its own reports passed via update_properties
    fs_stub = MagicMock()
    fs_stub.name = "abalone_features"
    fs_stub.get_reports.return_value = ["/auto/feature_sets/abalone_features", "/harmony/abalone/dq"]
    fs_stub.details.return_value = dict(base_details)
    _header, md_fs = plugin.update_properties(fs_stub)
    assert "(/report/auto/feature_sets/abalone_features " in md_fs
    assert "(/report/harmony/abalone/dq " in md_fs


def test_endpoint_details_renders_reports_and_allows_html(stub_param_store):
    from workbench.web_interface.components.plugins.endpoint_details import EndpointDetails

    plugin = EndpointDetails()
    container = plugin.create_component("ep-test")
    md_component = container.children[1]
    assert md_component.dangerously_allow_html is True
    assert md_component.link_target == "_blank"

    ep_stub = MagicMock()
    ep_stub.name = "abalone-regression"
    ep_stub.details.return_value = {
        "health_tags": [],
        "input": "abalone_regression",
        "status": "InService",
        "instance": "ml.t2.medium",
        "variant": "AllTraffic",
        "workbench_reports": ["/harmony/abalone/endpoint_eval"],
    }
    header, md = plugin.update_properties(ep_stub)
    assert header == "abalone-regression"
    assert "**Reports:**" in md
    assert '[endpoint_eval](/report/harmony/abalone/endpoint_eval "/harmony/abalone/endpoint_eval")' in md


def test_model_summary_renders_reports(stub_param_store):
    from workbench.web_interface.components.plugins.model_details import ModelSummary

    summary_plugin = ModelSummary()
    container = summary_plugin.create_component("model-test")
    assert container.children[1].link_target == "_blank"
    summary_plugin.params = stub_param_store

    model_stub = MagicMock()
    model_stub.name = "cmax_xgb"
    model_stub.summary.return_value = {
        "health_tags": [],
        "input": "cmax_features",
        "workbench_registered_endpoints": ["cmax-xgb"],
        "workbench_model_type": "regressor",
        "workbench_model_target": "log_cmax",
        "workbench_model_features": ["mw", "logp"],
        "workbench_tags": "pk::cmax",
        "workbench_reports": ["/auto/models/cmax_xgb", "/harmony/cmax/cmax_model"],
    }

    header, md = summary_plugin.update_properties(model_stub)
    assert header == "cmax_xgb"
    assert "**Reports:**" in md
    assert "(/report/auto/models/cmax_xgb " in md
    assert "(/report/harmony/cmax/cmax_model " in md
