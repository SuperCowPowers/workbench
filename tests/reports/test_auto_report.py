"""Tests for Artifact report metadata (workbench_reports) and starter Auto Reports."""

from datetime import datetime, timezone
import io

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from workbench.core.artifact import Artifact  # noqa: E402
from workbench.core.artifacts.model_core import ModelCore  # noqa: E402
from workbench.core.report_store_core import ReportStoreCore  # noqa: E402
from workbench.reports.auto_report import (  # noqa: E402
    artifact_type_info,
    auto_report_location,
    build_auto_report,
    publish_auto_report,
)
from workbench.utils.aws_utils import aws_tags_to_dict, dict_to_aws_tags  # noqa: E402

CLEAN = {"overlaps": [], "glyphs": []}


class _MiniS3Client:
    """Minimal in-memory S3 client for end-to-end ReportStoreCore testing."""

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
        entry = self.objects[Key]
        return {
            "Body": io.BytesIO(entry["Body"]),
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "LastModified": entry["LastModified"],
            "Metadata": dict(entry["Metadata"]),
        }

    def head_object(self, Bucket, Key):
        entry = self.objects[Key]
        return {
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


class _StubArtifact(Artifact):
    """In-memory Artifact stub for exercising Artifact report metadata and auto reports."""

    def __init__(self, name: str, meta: dict | None = None, size_mb: float = 1.25, aws_arn: str | None = None):
        super().__init__(name)
        self._meta = dict(meta or {"workbench_status": "ready", "workbench_owner": "briford"})
        self._size = size_mb
        self._arn = aws_arn

    def exists(self) -> bool:
        return True

    def workbench_meta(self) -> dict:
        return dict(self._meta)

    def upsert_workbench_meta(self, new_meta: dict):
        self._meta.update(new_meta)

    def refresh_meta(self):
        pass

    def onboard(self) -> bool:
        return True

    def details(self) -> dict:
        return self.summary()

    def size(self) -> float:
        return self._size

    def created(self) -> datetime:
        return datetime(2026, 11, 15, 9, 30, 0, tzinfo=timezone.utc)

    def modified(self) -> datetime:
        return datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)

    def hash(self) -> str:
        return "abc123"

    def delete(self):
        pass

    def summary(self) -> dict:
        base = super().summary()
        if self._arn:
            base["aws_arn"] = self._arn
        return base


class _StubDataSource(_StubArtifact):
    pass


class _StubFeatureSet(_StubArtifact):
    pass


class _StubModel(_StubArtifact):
    pass


class _StubEndpoint(_StubArtifact):
    pass


# Subclasses whose names match real Workbench artifact prefixes for artifact_type_info()
class DataSourceStub(_StubArtifact):
    pass


class FeatureSetStub(_StubArtifact):
    pass


class ModelStub(_StubArtifact):
    pass


class EndpointStub(_StubArtifact):
    pass


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def test_artifact_report_metadata_crud_and_normalization():
    art = ModelStub("cmax_xgb")
    assert art.get_reports() == []

    art.add_report("harmony/cmax/cmax_model.pdf")
    art.add_report("/harmony/cmax/cmax_model")  # duplicate after normalization
    art.add_report("/auto/models/cmax_xgb")
    assert art.get_reports() == ["/harmony/cmax/cmax_model", "/auto/models/cmax_xgb"]
    assert "workbench_reports" in repr(art)

    art.remove_report("harmony/cmax/cmax_model.PDF")
    assert art.get_reports() == ["/auto/models/cmax_xgb"]
    art.remove_report("/does/not/exist")  # no-op
    assert art.get_reports() == ["/auto/models/cmax_xgb"]

    art.set_reports(["/a/one", "/b/two.pdf", "a/one"])
    assert art.get_reports() == ["/a/one", "/b/two"]

    for bad in ("", "/", ".pdf", "/escape/../bad"):
        with pytest.raises(ValueError):
            art.add_report(bad)


def test_workbench_reports_survives_aws_tag_round_trip():
    reports = [
        "/auto/models/mouse_oral_cmax_xgb_v2",
        "/harmony/cmax/mouse_oral_cmax_model_report",
        "/harmony/pk_panel/mouse_pk_panel_evaluation",
    ]
    tags = dict_to_aws_tags({"workbench_reports": reports})
    restored = aws_tags_to_dict(tags)
    assert restored["workbench_reports"] == reports


def test_artifact_type_info_and_locations():
    assert artifact_type_info(DataSourceStub("ds1")) == ("data_sources", "DataSource")
    assert artifact_type_info(FeatureSetStub("fs1")) == ("feature_sets", "FeatureSet")
    assert artifact_type_info(ModelStub("m1")) == ("models", "Model")
    assert artifact_type_info(EndpointStub("ep1")) == ("endpoints", "Endpoint")
    assert artifact_type_info(_StubArtifact("custom")) == ("_stubartifacts", "_StubArtifact")

    assert auto_report_location("models", "cmax_xgb") == "/auto/models/cmax_xgb"


@pytest.mark.parametrize(
    ("cls", "name", "extra_meta"),
    [
        (
            DataSourceStub,
            "abalone_data",
            {"workbench_tags": "public::abalone", "workbench_input": "s3://bucket/abalone.csv"},
        ),
        (
            FeatureSetStub,
            "abalone_features",
            {"workbench_tags": "abalone", "workbench_input": "abalone_data"},
        ),
        (
            ModelStub,
            "abalone_regression",
            {
                "workbench_tags": "regression::xgb",
                "workbench_input": "abalone_features",
                "workbench_model_type": "regressor",
                "workbench_model_target": "class_number_of_rings",
                "workbench_model_features": [f"feat_{i}" for i in range(18)],
                "workbench_registered_endpoints": ["abalone-regression"],
                "hyperparameters": {"max_depth": 6, "eta": 0.1, "n_estimators": 200},
                "workbench_health_tags": "metrics_needed",
            },
        ),
        (
            EndpointStub,
            "abalone-regression",
            {"workbench_input": "abalone_regression", "workbench_tags": "prod"},
        ),
    ],
)
def test_build_auto_report_lints_clean_for_all_artifact_types(cls, name, extra_meta, tmp_path):
    meta = {"workbench_status": "ready", "workbench_owner": "briford", **extra_meta}
    arn = f"arn:aws:sagemaker:us-west-2:123456789012:resource/{name}"
    art = cls(name, meta=meta, size_mb=4.5, aws_arn=arn)
    generated = datetime(2026, 12, 2, 19, 0, 0, tzinfo=timezone.utc)

    report = build_auto_report(art, generated_at=generated)
    out_pdf = tmp_path / f"{name}.pdf"
    assert report.save(out_pdf, publish=False) == CLEAN

    text = _pdf_text(out_pdf.read_bytes())
    assert name in text
    assert "2026-12-02" in text
    assert "briford" in text


def test_publish_auto_report_stores_pdf_and_registers_on_artifact():
    fake_s3 = _MiniS3Client()
    store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_MiniSession(fake_s3))

    model = ModelStub(
        "cmax_xgb",
        meta={
            "workbench_status": "ready",
            "workbench_owner": "briford",
            "workbench_input": "cmax_features",
            "workbench_model_type": "regressor",
            "workbench_reports": ["/harmony/cmax/cmax_model"],
        },
    )

    loc = publish_auto_report(model, report_store=store, generated_at=datetime(2026, 12, 2, 19, 0, tzinfo=timezone.utc))
    assert loc == "/auto/models/cmax_xgb"
    assert store.check(loc)

    # Linked alongside existing custom reports, without duplicating on repeat run
    assert model.get_reports() == ["/harmony/cmax/cmax_model", "/auto/models/cmax_xgb"]
    publish_auto_report(model, report_store=store)
    assert model.get_reports() == ["/harmony/cmax/cmax_model", "/auto/models/cmax_xgb"]

    # S3 object metadata & readable PDF
    meta = store.metadata(loc)
    assert meta["metadata"]["kind"] == "auto"
    assert meta["metadata"]["artifact_type"] == "models"
    assert meta["metadata"]["artifact"] == "cmax_xgb"

    pdf_bytes = store.get(loc)
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")
    assert "cmax_xgb" in _pdf_text(pdf_bytes)


def test_model_copy_skips_workbench_reports():
    assert "workbench_reports" in ModelCore._COPY_META_SKIP
