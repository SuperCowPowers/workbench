"""Tests for Artifact report metadata (workbench_reports) and Auto Reports.

- DataSource / FeatureSet -> Auto Data Quality
- Model -> Auto Model Performance
- Endpoint -> None
"""

from datetime import datetime, timezone
import io

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from workbench.core.artifact import Artifact  # noqa: E402
from workbench.core.artifacts.model_core import ModelCore  # noqa: E402
from workbench.core.model_types import ModelType  # noqa: E402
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
    """In-memory Artifact stub for exercising report metadata and auto reports."""

    def __init__(self, name: str, meta: dict | None = None):
        super().__init__(name)
        self._meta = dict(meta or {"workbench_status": "ready", "workbench_owner": "briford"})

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
        return 1.25

    def created(self) -> datetime:
        return datetime(2026, 11, 15, 9, 30, 0, tzinfo=timezone.utc)

    def modified(self) -> datetime:
        return datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)

    def hash(self) -> str:
        return "abc123"

    def delete(self):
        pass


class DataSourceStub(_StubArtifact):
    def __init__(self, name: str, df: pd.DataFrame | None = None, sample_df: pd.DataFrame | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self._df = df
        self._sample_df = sample_df

    def pull_dataframe(self, limit: int = 100_000) -> pd.DataFrame | None:
        return self._df.head(limit) if self._df is not None else None

    def sample(self) -> pd.DataFrame | None:
        return self._sample_df if self._sample_df is not None else self._df


class FeatureSetStub(_StubArtifact):
    def __init__(self, name: str, df: pd.DataFrame | None = None, id_column: str = "id", **kwargs):
        super().__init__(name, **kwargs)
        self._df = df
        self.id_column = id_column

    def pull_dataframe(self, limit: int = 100_000) -> pd.DataFrame | None:
        return self._df.head(limit) if self._df is not None else None

    def sample(self) -> pd.DataFrame | None:
        return self._df


class ModelStub(_StubArtifact):
    def __init__(
        self,
        name: str,
        model_type: ModelType = ModelType.REGRESSOR,
        target: str | list[str] | None = "solubility",
        preds: dict[str, pd.DataFrame] | None = None,
        metrics: pd.DataFrame | None = None,
        cm: pd.DataFrame | None = None,
        default_run: str | None = "full_cross_fold",
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.model_type = model_type
        self._target = target
        self._preds = preds or {}
        self._metrics = metrics
        self._cm = cm
        self._default_run = default_run

    def target(self):
        return self._target

    def default_inference_run(self):
        return self._default_run

    def get_inference_predictions(self, capture_name: str = "default"):
        return self._preds.get(capture_name)

    def get_inference_metrics(self, capture_name: str = "default"):
        return self._metrics

    def confusion_matrix(self, capture_name: str = "default"):
        return self._cm


class EndpointStub(_StubArtifact):
    pass


def _sample_data_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "id": [f"cmpd_{i}" for i in range(n)],
            "mw": rng.normal(320, 45, n),
            "logp": rng.normal(2.1, 0.8, n),
            "solubility": rng.normal(-3.0, 1.2, n),
        }
    )
    df.loc[[2, 7], "logp"] = np.nan
    return df


def _sample_pred_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    y = rng.normal(-3.0, 1.4, n)
    pred = y + rng.normal(0, 0.35, n)
    return pd.DataFrame({"id": [f"cmpd_{i}" for i in range(n)], "solubility": y, "prediction": pred})


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _pdf_uris(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    uris: list[str] = []
    for page in reader.pages:
        for ref in page.get("/Annots") or []:
            action = ref.get_object().get("/A")
            if action is not None:
                uri = action.get_object().get("/URI")
                if uri:
                    uris.append(str(uri))
    return uris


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

    assert auto_report_location("data_sources", "aqsol_data") == "/data_sources/aqsol_data/auto/data_quality"
    assert auto_report_location("feature_sets", "aqsol_features") == "/feature_sets/aqsol_features/auto/data_quality"
    assert auto_report_location("models", "cmax_xgb") == "/models/cmax_xgb/auto/model_performance"
    assert auto_report_location("other", "foo") == "/other/foo/auto/report"


@pytest.mark.parametrize(("cls", "name"), [(DataSourceStub, "aqsol_data"), (FeatureSetStub, "aqsol_features")])
def test_auto_data_quality_for_data_source_and_feature_set(cls, name, tmp_path):
    df = _sample_data_df()
    # Add AWS Feature Store bookkeeping columns to confirm they are stripped before analysis
    df["write_time"] = "2026-12-01T00:00:00Z"
    df["is_deleted"] = False
    art = cls(name, df=df, meta={"workbench_status": "ready", "workbench_target": "solubility"})
    generated = datetime(2026, 12, 2, 20, 0, 0, tzinfo=timezone.utc)

    report = build_auto_report(art, generated_at=generated)
    assert report is not None
    assert report.title == f"Auto Data Quality: {name}"
    assert "quality_readiness_probes" in report.frames or any("target" in f.lower() for f in report.filters)

    out_pdf = tmp_path / f"{name}.pdf"
    assert report.save(out_pdf, publish=False) == CLEAN
    text = _pdf_text(out_pdf.read_bytes())
    assert f"Auto Data Quality: {name}" in text
    assert "Data quality" in text
    assert "Target: solubility" in text
    assert "write_time" not in text


def test_auto_model_performance_for_regressor(tmp_path):
    model = ModelStub("aqsol-regression", preds={"full_cross_fold": _sample_pred_df()})
    report = build_auto_report(model, generated_at=datetime(2026, 12, 2, 20, 0, 0, tzinfo=timezone.utc))
    assert report is not None
    assert report.title == "Auto Model Performance: aqsol-regression"

    out_pdf = tmp_path / "aqsol_perf.pdf"
    assert report.save(out_pdf, publish=False) == CLEAN
    text = _pdf_text(out_pdf.read_bytes())
    assert "Auto Model Performance: aqsol-regression" in text
    assert "solubility" in text


def test_auto_model_performance_falls_back_to_training_predictions(tmp_path):
    # Right after training, default_inference_run() may be None while training OOF preds exist
    model = ModelStub("fresh-model", default_run=None, preds={"training": _sample_pred_df()})
    report = build_auto_report(model)
    assert report is not None
    assert report.save(tmp_path / "fresh.pdf", publish=False) == CLEAN


def test_auto_model_performance_for_classifier(tmp_path):
    metrics = pd.DataFrame({"class": ["low", "high"], "precision": [0.85, 0.91], "recall": [0.88, 0.89]})
    cm = pd.DataFrame([[44, 6], [5, 45]], index=["low", "high"], columns=["low", "high"])
    model = ModelStub(
        "aqsol-class",
        model_type=ModelType.CLASSIFIER,
        target="solubility_class",
        metrics=metrics,
        cm=cm,
    )
    report = build_auto_report(model)
    assert report is not None
    assert report.title == "Auto Model Performance: aqsol-class"
    assert report.save(tmp_path / "cls.pdf", publish=False) == CLEAN


def test_endpoint_and_unscorable_artifacts_produce_no_auto_report():
    fake_s3 = _MiniS3Client()
    store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_MiniSession(fake_s3))

    # Endpoints have no auto report for now
    ep = EndpointStub("aqsol-regression")
    assert build_auto_report(ep) is None
    assert publish_auto_report(ep, report_store=store) is None
    assert ep.get_reports() == []
    assert fake_s3.objects == {}

    # Unsupervised/transformer models or models with no predictions produce None
    transformer = ModelStub("mol-descriptors", model_type=ModelType.TRANSFORMER, target=None)
    assert build_auto_report(transformer) is None

    empty_model = ModelStub("unscored-model", preds={})
    assert build_auto_report(empty_model) is None

    # Internal SageMaker Feature Store backing tables are skipped (FeatureSet owns the report)
    backing_ds = DataSourceStub("cl_mouse_iv_arm_f1_1796328849", df=_sample_data_df())
    backing_ds.database = "sagemaker_featurestore"
    assert build_auto_report(backing_ds) is None


def test_publish_auto_report_stores_pdf_and_registers_on_artifact():
    fake_s3 = _MiniS3Client()
    store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_MiniSession(fake_s3))

    model = ModelStub(
        "cmax_xgb",
        preds={"full_cross_fold": _sample_pred_df()},
        meta={"workbench_status": "ready", "workbench_reports": ["/models/cmax_xgb/custom/cmax_model"]},
    )

    loc = publish_auto_report(
        model, report_store=store, generated_at=datetime(2026, 12, 2, 20, 0, 0, tzinfo=timezone.utc)
    )
    assert loc == "/models/cmax_xgb/auto/model_performance"
    assert store.check(loc)

    # Linked alongside existing custom reports, without duplicating on repeat run
    assert model.get_reports() == ["/models/cmax_xgb/custom/cmax_model", "/models/cmax_xgb/auto/model_performance"]
    publish_auto_report(model, report_store=store)
    assert model.get_reports() == ["/models/cmax_xgb/custom/cmax_model", "/models/cmax_xgb/auto/model_performance"]

    meta = store.metadata(loc)
    assert meta["metadata"]["kind"] == "auto"
    assert meta["metadata"]["artifact_type"] == "models"
    assert meta["metadata"]["artifact"] == "cmax_xgb"

    pdf_bytes = store.get(loc)
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")
    assert "Auto Model Performance: cmax_xgb" in _pdf_text(pdf_bytes)


def test_model_copy_skips_workbench_reports():
    assert "workbench_reports" in ModelCore._COPY_META_SKIP


def test_input_provenance_panel_and_pdf_hyperlinks(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "workbench.utils.dashboard_utils.dashboard_url",
        lambda: "https://workbench-dashboard.com",
    )

    # 1. Model with FeatureSet input -> hyperlink to FeatureSet's Auto Data Quality report
    model_fs = ModelStub(
        "aqsol-regression",
        preds={"full_cross_fold": _sample_pred_df()},
        meta={"workbench_status": "ready", "workbench_input": "aqsol_features"},
    )
    rep_m = build_auto_report(model_fs)
    pdf_m = tmp_path / "model_fs.pdf"
    assert rep_m.save(pdf_m, publish=False) == CLEAN
    assert _pdf_uris(pdf_m.read_bytes()) == [
        "https://workbench-dashboard.com/report/feature_sets/aqsol_features/auto/data_quality"
    ]
    assert "Open Auto Data Quality" in _pdf_text(pdf_m.read_bytes())

    # 2. Model with DataFrame input -> metadata only, no external URI
    model_df = ModelStub(
        "adhoc-model",
        preds={"full_cross_fold": _sample_pred_df()},
        meta={"workbench_status": "ready", "workbench_input": "DataFrame"},
    )
    rep_mdf = build_auto_report(model_df)
    pdf_mdf = tmp_path / "model_df.pdf"
    assert rep_mdf.save(pdf_mdf, publish=False) == CLEAN
    assert _pdf_uris(pdf_mdf.read_bytes()) == []
    assert "Pandas DataFrame" in _pdf_text(pdf_mdf.read_bytes())

    # 3. FeatureSet with DataSource input -> hyperlink to DataSource's Auto Data Quality report
    fs_ds = FeatureSetStub(
        "aqsol_features",
        df=_sample_data_df(),
        meta={"workbench_status": "ready", "workbench_input": "aqsol_data"},
    )
    rep_fs = build_auto_report(fs_ds)
    pdf_fs = tmp_path / "fs_ds.pdf"
    assert rep_fs.save(pdf_fs, publish=False) == CLEAN
    assert _pdf_uris(pdf_fs.read_bytes()) == [
        "https://workbench-dashboard.com/report/data_sources/aqsol_data/auto/data_quality"
    ]

    # 4. DataSource with long S3 URI input -> pulls full DataFrame (not tiny sample), shows df.info()-style lines
    s3_uri = "s3://sandbox-sageworks-artifacts/incoming-data/pharmacokinetics/aqsol_curated_v2.parquet"
    full_df = _sample_data_df(150)
    ds_s3 = DataSourceStub(
        "aqsol_data",
        df=full_df,
        sample_df=full_df.head(10),
        meta={"workbench_status": "ready", "workbench_input": s3_uri},
    )
    rep_ds = build_auto_report(ds_s3)
    pdf_ds = tmp_path / "ds_s3.pdf"
    assert rep_ds.save(pdf_ds, publish=False) == CLEAN
    assert _pdf_uris(pdf_ds.read_bytes()) == []
    ds_text = _pdf_text(pdf_ds.read_bytes())
    assert "S3 FILE" in ds_text
    assert "150 rows x 4 columns" in ds_text
    assert "Dtypes:" in ds_text
    assert "Columns:" in ds_text
