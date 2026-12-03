"""Unit tests for ReportStoreCore (offline with an in-memory S3 mock) and Report integration."""

from datetime import datetime, timezone
import io

from botocore.exceptions import ClientError
import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402
from pypdf import PdfReader  # noqa: E402

from workbench.core.report_store_core import ReportStoreCore  # noqa: E402
from workbench.reports import Paginator, Report, Section, Summary  # noqa: E402

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


class _FakeS3Paginator:
    def __init__(self, client, page_size: int = 2):
        self._client = client
        self._page_size = page_size

    def paginate(self, Bucket: str, Prefix: str = ""):
        matching = [
            {
                "Key": key,
                "Size": len(entry["Body"]),
                "LastModified": entry["LastModified"],
            }
            for key, entry in sorted(self._client.objects.items())
            if entry["Bucket"] == Bucket and key.startswith(Prefix)
        ]
        if not matching:
            yield {}
            return
        for i in range(0, len(matching), self._page_size):
            yield {"Contents": matching[i : i + self._page_size]}


class _FakeS3Client:
    """Minimal in-memory boto3 S3 client covering the calls ReportStoreCore makes."""

    def __init__(self, page_size: int = 2):
        self.objects: dict[str, dict] = {}
        self.page_size = page_size
        self.delete_batches: list[list[str]] = []

    @staticmethod
    def _not_found(op: str) -> ClientError:
        return ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not Found"}}, op)

    def put_object(self, Bucket, Key, Body, ContentType="", ContentDisposition="", Metadata=None):
        self.objects[Key] = {
            "Bucket": Bucket,
            "Body": Body,
            "ContentType": ContentType,
            "ContentDisposition": ContentDisposition,
            "Metadata": dict(Metadata or {}),
            "LastModified": datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc),
        }

    def get_object(self, Bucket, Key):
        entry = self.objects.get(Key)
        if not entry or entry["Bucket"] != Bucket:
            raise self._not_found("GetObject")
        return {
            "Body": io.BytesIO(entry["Body"]),
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "LastModified": entry["LastModified"],
            "Metadata": dict(entry["Metadata"]),
        }

    def head_object(self, Bucket, Key):
        entry = self.objects.get(Key)
        if not entry or entry["Bucket"] != Bucket:
            raise self._not_found("HeadObject")
        return {
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "LastModified": entry["LastModified"],
            "Metadata": dict(entry["Metadata"]),
        }

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)

    def delete_objects(self, Bucket, Delete):
        keys = [item["Key"] for item in Delete.get("Objects", [])]
        self.delete_batches.append(keys)
        deleted = []
        for k in keys:
            if k in self.objects:
                del self.objects[k]
                deleted.append({"Key": k})
        return {"Deleted": deleted}

    def get_paginator(self, operation_name: str):
        assert operation_name == "list_objects_v2"
        return _FakeS3Paginator(self, page_size=self.page_size)

    def generate_presigned_url(self, ClientMethod, Params, ExpiresIn=3600):
        return f"https://example.invalid/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"


class _FakeSession:
    def __init__(self, s3_client):
        self._s3 = s3_client

    def client(self, service_name: str):
        assert service_name == "s3"
        return self._s3


@pytest.fixture
def fake_s3():
    return _FakeS3Client()


@pytest.fixture
def store(fake_s3):
    return ReportStoreCore(s3_bucket="test-bucket", boto3_session=_FakeSession(fake_s3))


def test_location_normalization_and_s3_uri(store):
    assert store.s3_uri("/harmony/cmax/my_report") == "s3://test-bucket/reports/harmony/cmax/my_report.pdf"
    assert store.s3_uri("harmony/cmax/my_report.pdf") == "s3://test-bucket/reports/harmony/cmax/my_report.pdf"
    assert store.s3_uri("///harmony//cmax/my_report.PDF/") == "s3://test-bucket/reports/harmony/cmax/my_report.pdf"

    for bad in ("", "   ", "/", ".pdf", "/harmony/../secret", None):
        with pytest.raises(ValueError):
            store.s3_uri(bad)


def test_path_prefix_scoping_avoids_sibling_collision(fake_s3):
    root_store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_FakeSession(fake_s3))
    root_store.upsert("/harmony/cmax", SAMPLE_PDF)
    root_store.upsert("/harmony_v2/cmax", SAMPLE_PDF)

    scoped = ReportStoreCore(path_prefix="/harmony", s3_bucket="test-bucket", boto3_session=_FakeSession(fake_s3))
    assert scoped.path_prefix == "reports/harmony/"
    assert scoped.list() == ["/cmax"]
    assert scoped.check("/cmax")
    assert scoped.s3_uri("/cmax") == "s3://test-bucket/reports/harmony/cmax.pdf"

    with pytest.raises(ValueError):
        ReportStoreCore(path_prefix="../escape", s3_bucket="test-bucket", boto3_session=_FakeSession(fake_s3))


def test_upsert_put_and_get_bytes(store, fake_s3):
    loc = store.upsert("/harmony/reports/blah/foo/my_report", SAMPLE_PDF, metadata={"Title": "My Report", "skip": None})
    assert loc == "/harmony/reports/blah/foo/my_report"
    assert store.check(loc)
    assert store.get(loc) == SAMPLE_PDF

    # put is an alias for upsert
    loc2 = store.put("harmony/other.pdf", SAMPLE_PDF)
    assert loc2 == "/harmony/other"
    assert store.get("/harmony/other") == SAMPLE_PDF

    # S3 headers and sanitized metadata
    raw = fake_s3.objects["reports/harmony/reports/blah/foo/my_report.pdf"]
    assert raw["ContentType"] == "application/pdf"
    assert raw["ContentDisposition"] == 'inline; filename="my_report.pdf"'
    assert raw["Metadata"] == {"title": "My Report"}


def test_upsert_from_file_and_get_to_disk(store, tmp_path):
    src = tmp_path / "source.pdf"
    src.write_bytes(SAMPLE_PDF)

    loc = store.upsert("/local/from_path", src)
    assert loc == "/local/from_path"

    # Download to explicit file path (including non-existent parent dir)
    out_file = tmp_path / "nested" / "downloaded.pdf"
    written = store.get(loc, dest_path=out_file)
    assert written == out_file
    assert out_file.read_bytes() == SAMPLE_PDF

    # Download into an existing directory
    out_dir = tmp_path / "downloads"
    out_dir.mkdir()
    written_in_dir = store.get(loc, dest_path=out_dir)
    assert written_in_dir == out_dir / "from_path.pdf"
    assert written_in_dir.read_bytes() == SAMPLE_PDF


def test_upsert_from_report_object(store):
    def overview(report):
        flow = Paginator(report, "Artifact overview", "Quick sanity check.")
        flow.tiles([("Rows", "42"), ("Columns", "7")])
        return flow.figs

    card = Summary("Overview", "Smoke test section.", [("Rows", "42")], hero=("42", "rows"))
    report = Report("Abalone Auto Report", summary="Initial smoke-test report.").add(
        Section(pages=[overview], summary=card)
    )

    loc = store.upsert("/auto/models/abalone", report, publish_frames=False)
    assert loc == "/auto/models/abalone"

    pdf_bytes = store.get(loc)
    assert pdf_bytes is not None and pdf_bytes.startswith(b"%PDF-")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 2

    meta = store.metadata(loc)
    assert meta["metadata"]["title"] == "Abalone Auto Report"
    assert meta["metadata"]["summary"] == "Initial smoke-test report."


def test_upsert_input_validation(store, tmp_path):
    with pytest.raises(ValueError):
        store.upsert("/bad/empty", b"")
    with pytest.raises(FileNotFoundError):
        store.upsert("/bad/missing", tmp_path / "does_not_exist.pdf")
    with pytest.raises(IsADirectoryError):
        store.upsert("/bad/dir", tmp_path)
    with pytest.raises(TypeError):
        store.upsert("/bad/type", 12345)


def test_missing_report_returns_none_or_false(store):
    assert store.check("/does/not/exist") is False
    assert store.get("/does/not/exist") is None
    assert store.last_modified("/does/not/exist") is None
    assert store.metadata("/does/not/exist") is None
    assert store.presigned_url("/does/not/exist") is None


def test_non_404_client_error_is_reraised(fake_s3):
    class _DeniedS3(_FakeS3Client):
        def head_object(self, Bucket, Key):
            raise ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject")

        def get_object(self, Bucket, Key):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "Denied"}}, "GetObject")

    denied_store = ReportStoreCore(s3_bucket="test-bucket", boto3_session=_FakeSession(_DeniedS3()))
    with pytest.raises(ClientError):
        denied_store.check("/secret/report")
    with pytest.raises(ClientError):
        denied_store.get("/secret/report")


def test_list_summary_details_pagination_and_repr(store, fake_s3):
    # Empty store
    assert store.list() == []
    assert store.summary().empty
    assert "No reports found" in repr(store)

    # Insert 5 reports (page_size=2 exercises multi-page pagination) + a non-PDF placeholder
    paths = ["/auto/models/m1", "/auto/models/m2", "/harmony/cmax/r1", "/harmony/ppb/r2", "/misc/r3"]
    for p in paths:
        store.upsert(p, SAMPLE_PDF)
    fake_s3.objects["reports/harmony/"] = {
        "Bucket": "test-bucket",
        "Body": b"",
        "ContentType": "",
        "ContentDisposition": "",
        "Metadata": {},
        "LastModified": datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc),
    }

    assert store.list() == sorted(paths)
    assert store.list(prefix="/harmony") == ["/harmony/cmax/r1", "/harmony/ppb/r2"]
    assert store.list(prefix="auto/models") == ["/auto/models/m1", "/auto/models/m2"]

    details_df = store.details()
    assert list(details_df.columns) == ["location", "s3_file", "size", "modified"]
    assert len(details_df) == 5

    summary_df = store.summary(prefix="/harmony")
    assert list(summary_df.columns) == ["location", "size (MB)", "modified"]
    assert len(summary_df) == 2

    text = repr(store)
    assert "/harmony/cmax/r1" in text
    assert "MB" in text


def test_presigned_url_and_metadata(store):
    store.upsert("/harmony/cmax/r1", SAMPLE_PDF, metadata={"author": "briford"})
    assert store.last_modified("/harmony/cmax/r1") is not None
    meta = store.metadata("/harmony/cmax/r1")
    assert meta["location"] == "/harmony/cmax/r1"
    assert meta["size"] == len(SAMPLE_PDF)
    assert meta["metadata"] == {"author": "briford"}

    url = store.presigned_url("/harmony/cmax/r1", expires_in=600)
    assert url is not None and "reports/harmony/cmax/r1.pdf" in url and "expires=600" in url


def test_delete_and_delete_recursive(store, fake_s3):
    for i in range(4):
        store.upsert(f"/testing/batch/r_{i}", SAMPLE_PDF)
    store.upsert("/keep/important", SAMPLE_PDF)

    store.delete("/testing/batch/r_0")
    assert not store.check("/testing/batch/r_0")
    # Deleting a non-existent report is a safe no-op
    store.delete("/testing/batch/r_0")

    store.delete_recursive("/testing/batch")
    assert store.list(prefix="/testing") == []
    assert store.check("/keep/important")

    # Safety guards against wiping the root
    for bad in ("", "/", "   ", "/../foo"):
        with pytest.raises(ValueError):
            store.delete_recursive(bad)


def test_show_pdf_and_repl_show_cross_platform(monkeypatch, tmp_path):
    from workbench.utils import repl_utils

    launched = []

    # macOS -> open
    monkeypatch.setattr(repl_utils.sys, "platform", "darwin")
    monkeypatch.setattr(repl_utils.subprocess, "Popen", lambda cmd: launched.append(("popen", cmd)))
    p1 = repl_utils.show(SAMPLE_PDF)
    assert p1.is_file() and p1.read_bytes() == SAMPLE_PDF
    assert launched[-1] == ("popen", ["open", str(p1.resolve())])
    p1.unlink(missing_ok=True)

    # Windows -> os.startfile
    monkeypatch.setattr(repl_utils.sys, "platform", "win32")
    monkeypatch.setattr(repl_utils.os, "startfile", lambda p: launched.append(("startfile", p)), raising=False)
    pdf_file = tmp_path / "demo.pdf"
    pdf_file.write_bytes(SAMPLE_PDF)
    p2 = repl_utils.show(str(pdf_file))
    assert p2 == pdf_file
    assert launched[-1] == ("startfile", str(pdf_file.resolve()))

    # Linux with xdg-open -> xdg-open
    monkeypatch.setattr(repl_utils.sys, "platform", "linux")
    monkeypatch.setattr(repl_utils.shutil, "which", lambda name: "/usr/bin/xdg-open" if name == "xdg-open" else None)
    p3 = repl_utils.show(pdf_file)
    assert p3 == pdf_file
    assert launched[-1] == ("popen", ["xdg-open", str(pdf_file.resolve())])

    # Linux without xdg-open -> webbrowser.open(file://...)
    monkeypatch.setattr(repl_utils.shutil, "which", lambda name: None)
    monkeypatch.setattr(repl_utils.webbrowser, "open", lambda uri: launched.append(("browser", uri)))
    repl_utils.show(pdf_file)
    assert launched[-1] == ("browser", pdf_file.resolve().as_uri())

    # SMILES string still routes to vis.show
    from workbench.utils.chem_utils import vis

    mol_calls = []
    monkeypatch.setattr(vis, "show", lambda *a, **kw: mol_calls.append((a, kw)))
    repl_utils.show("CCO", "ethanol")
    assert mol_calls == [(("CCO", "ethanol"), {})]
