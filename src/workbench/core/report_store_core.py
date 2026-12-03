"""ReportStoreCore: Endpoint-safe storage of PDF reports in AWS S3.

This is the lightweight core class. The orchestration-side wrapper is
:class:`workbench.api.ReportStore`, which subclasses this one and supplies a
``ConfigManager``-loaded bucket + ``AWSAccountClamp`` refreshable session.
"""

from datetime import datetime
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Optional, Union
from urllib.parse import urlparse

from botocore.exceptions import ClientError
import pandas as pd

# Workbench Imports
from workbench.core.cloud_platform.aws.boto_session import get_boto3_session
from workbench.core.parameter_store_core import ParameterStoreCore

_NOT_FOUND_CODES = {"NoSuchKey", "404", "NotFound", "NoSuchBucket"}
_MAX_METADATA_VALUE_LEN = 512


class ReportStoreCore:
    """ReportStoreCore: Endpoint-safe storage of PDF reports in AWS S3.

    Mirrors :class:`workbench.core.df_store_core.DFStoreCore` for PDF reports,
    rooted under ``s3://<WORKBENCH_BUCKET>/reports/``. Logical locations omit
    the ``.pdf`` suffix (it is appended on S3 and stripped on read/list).

    Common Usage:
        ```python
        report_store = ReportStoreCore()

        # Store a PDF from a local path, bytes, or a workbench.reports.Report
        report_store.upsert("/harmony/cmax/cmax_model", "cmax_model.pdf")

        # List and inspect reports
        report_store.list(prefix="/harmony")
        report_store.summary()

        # Retrieve bytes or download to disk
        pdf_bytes = report_store.get("/harmony/cmax/cmax_model")
        report_store.get("/harmony/cmax/cmax_model", dest_path="/tmp/cmax_model.pdf")

        # Delete a report
        report_store.delete("/harmony/cmax/cmax_model")
        ```
    """

    def __init__(
        self,
        path_prefix: Union[str, None] = None,
        s3_bucket: Union[str, None] = None,
        boto3_session=None,
    ):
        """ReportStoreCore Init Method

        Args:
            path_prefix (Union[str, None], optional): Sub-prefix under ``reports/`` (Defaults to None).
            s3_bucket (Union[str, None], optional): S3 bucket to use (Defaults to None, uses Workbench bucket).
            boto3_session (optional): Boto3 session to use (Defaults to None, uses Workbench session).
        """
        self.log = logging.getLogger("workbench")

        # Set up path prefix (always ends with a single trailing slash)
        self._base_prefix = "reports/"
        self.path_prefix = self._build_path_prefix(path_prefix)

        # Resolve bucket: explicit arg > env var > parameter store
        self.workbench_bucket = (
            s3_bucket or os.getenv("WORKBENCH_BUCKET") or ParameterStoreCore().get("/workbench/config/workbench_bucket")
        )
        if not self.workbench_bucket:
            raise ValueError(
                "S3 bucket not found. Set WORKBENCH_BUCKET ENV or '/workbench/config/workbench_bucket' Parameter Store."
            )

        # Set up boto3 session and S3 client
        self.boto3_session = boto3_session or get_boto3_session()
        self.s3_client = self.boto3_session.client("s3")

    def _build_path_prefix(self, path_prefix: Union[str, None]) -> str:
        """Build a normalized S3 prefix rooted at ``reports/`` with a trailing slash."""
        if not path_prefix:
            return self._base_prefix
        cleaned = re.sub(r"/+", "/", path_prefix.strip()).strip("/")
        if ".." in cleaned.split("/"):
            raise ValueError(f"Invalid path_prefix (path traversal not allowed): {path_prefix!r}")
        if not cleaned:
            return self._base_prefix
        return f"{self._base_prefix}{cleaned}/"

    @staticmethod
    def _normalize_location(location: str) -> str:
        """Normalize a logical report location to ``/namespace/name`` (without ``.pdf``)."""
        if not isinstance(location, str) or not location.strip():
            raise ValueError("Report location must be a non-empty string.")
        cleaned = re.sub(r"/+", "/", location.strip()).strip("/")
        if cleaned.lower().endswith(".pdf"):
            cleaned = cleaned[:-4].rstrip("/")
        if not cleaned or ".." in cleaned.split("/"):
            raise ValueError(f"Invalid report location: {location!r}")
        return f"/{cleaned}"

    @staticmethod
    def _normalize_prefix(prefix: Optional[str]) -> Optional[str]:
        """Normalize an optional list/summary filter prefix to start with ``/``."""
        if not prefix:
            return None
        cleaned = re.sub(r"/+", "/", prefix.strip())
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned

    @staticmethod
    def _is_not_found(err: ClientError) -> bool:
        """Return True when a boto3 ClientError represents a missing S3 key/bucket."""
        return err.response.get("Error", {}).get("Code") in _NOT_FOUND_CODES

    @staticmethod
    def _sanitize_metadata(metadata: Optional[dict]) -> dict[str, str]:
        """Convert user metadata into S3-compatible ASCII string key/value pairs."""
        if not metadata:
            return {}
        clean: dict[str, str] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            k = re.sub(r"[^a-z0-9_-]+", "_", str(key).strip().lower()).strip("_")
            if not k:
                continue
            v = str(value).encode("ascii", "replace").decode("ascii").strip()
            if len(v) > _MAX_METADATA_VALUE_LEN:
                v = v[: _MAX_METADATA_VALUE_LEN - 3] + "..."
            clean[k] = v
        return clean

    def _generate_s3_key(self, location: str) -> str:
        """Generate the S3 object key for a logical report location."""
        normalized = self._normalize_location(location)
        return f"{self.path_prefix}{normalized.lstrip('/')}.pdf"

    def s3_uri(self, location: str) -> str:
        """Return the full ``s3://`` URI for a logical report location."""
        return f"s3://{self.workbench_bucket}/{self._generate_s3_key(location)}"

    # Parity with DFStoreCore
    _generate_s3_uri = s3_uri

    @staticmethod
    def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
        """Parse an S3 URI into ``(bucket, key)``."""
        parsed = urlparse(s3_uri)
        if parsed.scheme != "s3":
            raise ValueError(f"Invalid S3 URI: {s3_uri}")
        return parsed.netloc, parsed.path.lstrip("/")

    def _coerce_pdf_bytes(self, report, publish_frames: bool = True) -> tuple[bytes, dict]:
        """Extract PDF bytes and any inferred metadata from bytes, a file path, or a Report."""
        inferred_meta: dict = {}

        if isinstance(report, (bytes, bytearray, memoryview)):
            pdf_bytes = bytes(report)
        elif isinstance(report, (str, os.PathLike)):
            path = Path(report)
            if not path.exists():
                raise FileNotFoundError(f"Report file not found: {path}")
            if not path.is_file():
                raise IsADirectoryError(f"Expected a PDF file path, got a directory: {path}")
            pdf_bytes = path.read_bytes()
        elif hasattr(report, "save") and hasattr(report, "build"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_pdf = Path(tmp_dir) / "report.pdf"
                report.save(tmp_pdf, overwrite=True, publish=publish_frames)
                pdf_bytes = tmp_pdf.read_bytes()
            if getattr(report, "title", None):
                inferred_meta["title"] = report.title
            if getattr(report, "summary", None):
                inferred_meta["summary"] = report.summary
        else:
            raise TypeError(
                "report must be PDF bytes, a path to a PDF file, or a workbench.reports.Report object "
                f"(got {type(report).__name__})"
            )

        if not pdf_bytes:
            raise ValueError("Cannot store an empty report.")
        if not pdf_bytes.startswith(b"%PDF-"):
            self.log.warning("Report content does not start with a PDF header (%PDF-).")

        return pdf_bytes, inferred_meta

    def upsert(
        self,
        location: str,
        report,
        metadata: Optional[dict] = None,
        publish_frames: bool = True,
    ) -> str:
        """Insert or update a PDF report in AWS S3.

        Args:
            location (str): Logical location (e.g. ``"/harmony/cmax/cmax_model"``).
            report (Union[bytes, str, Path, Report]): PDF bytes, path to a local PDF file,
                or a :class:`workbench.reports.Report` instance.
            metadata (Optional[dict]): Optional S3 user metadata (e.g. ``title``, ``author``,
                ``artifact``). Merged over any metadata inferred from a ``Report`` object.
            publish_frames (bool): When ``report`` is a ``Report`` instance, whether to also
                publish its backing detail frames to ``DFStore`` (Defaults to True).

        Returns:
            str: The normalized logical location stored (e.g. ``"/harmony/cmax/cmax_model"``).
        """
        normalized = self._normalize_location(location)
        key = f"{self.path_prefix}{normalized.lstrip('/')}.pdf"
        pdf_bytes, inferred_meta = self._coerce_pdf_bytes(report, publish_frames=publish_frames)

        merged_meta = {**inferred_meta, **(metadata or {})}
        clean_meta = self._sanitize_metadata(merged_meta)
        filename = f"{Path(normalized).name}.pdf"

        try:
            self.s3_client.put_object(
                Bucket=self.workbench_bucket,
                Key=key,
                Body=pdf_bytes,
                ContentType="application/pdf",
                ContentDisposition=f'inline; filename="{filename}"',
                Metadata=clean_meta,
            )
            self.log.info(f"Report stored at s3://{self.workbench_bucket}/{key}")
            return normalized
        except Exception as e:
            self.log.error(f"Failed to store report at '{normalized}': {e}")
            raise

    # Convenient alias matching S3 / object-store vocabulary
    put = upsert

    def get(self, location: str, dest_path: Optional[Union[str, Path]] = None) -> Union[bytes, Path, None]:
        """Retrieve a PDF report from AWS S3.

        Args:
            location (str): Logical location of the report.
            dest_path (Optional[Union[str, Path]]): If provided, write the PDF to this file
                (or into this directory using the report's basename) and return the written
                :class:`Path`. If ``None`` (default), return raw PDF ``bytes``.

        Returns:
            Union[bytes, Path, None]: PDF bytes, written ``Path``, or ``None`` if not found.
        """
        normalized = self._normalize_location(location)
        key = f"{self.path_prefix}{normalized.lstrip('/')}.pdf"

        try:
            response = self.s3_client.get_object(Bucket=self.workbench_bucket, Key=key)
            pdf_bytes = response["Body"].read()
        except ClientError as e:
            if self._is_not_found(e):
                self.log.info(f"Report '{normalized}' not found in ReportStore...")
                return None
            raise

        if dest_path is None:
            return pdf_bytes

        dest = Path(dest_path)
        if dest.is_dir() or str(dest_path).endswith(("/", os.sep)):
            dest.mkdir(parents=True, exist_ok=True)
            dest = dest / f"{Path(normalized).name}.pdf"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(pdf_bytes)
        return dest

    def check(self, location: str) -> bool:
        """Check if a report exists at the specified location.

        Args:
            location (str): Logical location of the report.

        Returns:
            bool: True if the report exists, False otherwise.
        """
        key = self._generate_s3_key(location)
        try:
            self.s3_client.head_object(Bucket=self.workbench_bucket, Key=key)
            return True
        except ClientError as e:
            if self._is_not_found(e):
                return False
            raise

    def last_modified(self, location: str) -> Union[datetime, None]:
        """Return the last modified datetime of a report, or None if not found."""
        key = self._generate_s3_key(location)
        try:
            response = self.s3_client.head_object(Bucket=self.workbench_bucket, Key=key)
            return response["LastModified"]
        except ClientError as e:
            if self._is_not_found(e):
                return None
            raise

    def metadata(self, location: str) -> Union[dict, None]:
        """Return object metadata (size, modified, s3_file, custom S3 metadata) for a report."""
        normalized = self._normalize_location(location)
        key = f"{self.path_prefix}{normalized.lstrip('/')}.pdf"
        try:
            response = self.s3_client.head_object(Bucket=self.workbench_bucket, Key=key)
            return {
                "location": normalized,
                "s3_file": f"s3://{self.workbench_bucket}/{key}",
                "size": response["ContentLength"],
                "modified": response["LastModified"],
                "content_type": response.get("ContentType", "application/pdf"),
                "metadata": response.get("Metadata", {}),
            }
        except ClientError as e:
            if self._is_not_found(e):
                return None
            raise

    def presigned_url(self, location: str, expires_in: int = 3600, inline: bool = True) -> Optional[str]:
        """Generate a presigned S3 URL for viewing or downloading a report.

        Args:
            location (str): Logical location of the report.
            expires_in (int): URL lifetime in seconds (Defaults to 3600).
            inline (bool): If True, hint the browser to render inline; else download as attachment.

        Returns:
            Optional[str]: Presigned URL, or None if the report does not exist.
        """
        normalized = self._normalize_location(location)
        if not self.check(normalized):
            return None
        key = f"{self.path_prefix}{normalized.lstrip('/')}.pdf"
        filename = f"{Path(normalized).name}.pdf"
        disposition = "inline" if inline else "attachment"
        return self.s3_client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.workbench_bucket,
                "Key": key,
                "ResponseContentType": "application/pdf",
                "ResponseContentDisposition": f'{disposition}; filename="{filename}"',
            },
            ExpiresIn=expires_in,
        )

    def details(self, prefix: Optional[str] = None) -> pd.DataFrame:
        """Return detailed metadata for all reports in the store (optionally under ``prefix``)."""
        norm_prefix = self._normalize_prefix(prefix)
        s3_prefix = f"{self.path_prefix}{norm_prefix.lstrip('/')}" if norm_prefix else self.path_prefix

        try:
            paginator = self.s3_client.get_paginator("list_objects_v2")
            data = []
            for page in paginator.paginate(Bucket=self.workbench_bucket, Prefix=s3_prefix):
                for obj in page.get("Contents", []):
                    full_key = obj["Key"]
                    if not full_key.lower().endswith(".pdf"):
                        continue
                    rel = full_key[len(self.path_prefix) :] if full_key.startswith(self.path_prefix) else full_key
                    location = f"/{rel[:-4]}"
                    if norm_prefix and not location.startswith(norm_prefix):
                        continue
                    s3_file = f"s3://{self.workbench_bucket}/{full_key}"
                    data.append([location, s3_file, obj["Size"], obj["LastModified"]])

            if not data:
                return pd.DataFrame(columns=["location", "s3_file", "size", "modified"])

            return pd.DataFrame(data, columns=["location", "s3_file", "size", "modified"])
        except Exception as e:
            self.log.error(f"Failed to list report details: {e}")
            return pd.DataFrame(columns=["location", "s3_file", "size", "modified"])

    def summary(self, prefix: Optional[str] = None) -> pd.DataFrame:
        """Return a nicely formatted summary of report locations, sizes (in MB), and modified dates."""
        df = self.details(prefix=prefix)
        if df.empty:
            return pd.DataFrame(columns=["location", "size (MB)", "modified"])

        return pd.DataFrame(
            {
                "location": df["location"],
                "size (MB)": (df["size"] / (1024 * 1024)).round(2),
                "modified": pd.to_datetime(df["modified"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    def list(self, prefix: Optional[str] = None) -> list[str]:
        """List all report locations in the store, optionally filtered by prefix.

        Args:
            prefix (Optional[str]): Only include reports whose location starts with this prefix.

        Returns:
            list[str]: Logical report locations (e.g. ``["/harmony/cmax/cmax_model"]``).
        """
        df = self.details(prefix=prefix)
        return df["location"].tolist()

    def delete(self, location: str):
        """Delete a single report from AWS S3.

        Args:
            location (str): Logical location of the report to delete.
        """
        normalized = self._normalize_location(location)
        if not self.check(normalized):
            self.log.info(f"Report '{normalized}' does not exist in ReportStore...")
            return

        key = f"{self.path_prefix}{normalized.lstrip('/')}.pdf"
        try:
            self.s3_client.delete_object(Bucket=self.workbench_bucket, Key=key)
            self.log.info(f"Report '{normalized}' deleted successfully from S3.")
        except Exception as e:
            self.log.error(f"Failed to delete report '{normalized}': {e}")
            raise

    def delete_recursive(self, location: str):
        """Recursively delete all reports under the specified namespace prefix in AWS S3.

        Args:
            location (str): Namespace prefix to delete (must be non-empty and not the store root ``"/"``).
        """
        if not isinstance(location, str) or not location.strip():
            raise ValueError("Refusing delete_recursive with an empty location.")
        cleaned = re.sub(r"/+", "/", location.strip()).strip("/")
        if not cleaned or ".." in cleaned.split("/"):
            raise ValueError(f"Refusing delete_recursive on invalid/root location: {location!r}")

        s3_prefix = f"{self.path_prefix}{cleaned}/"

        try:
            paginator = self.s3_client.get_paginator("list_objects_v2")
            keys = []
            for page in paginator.paginate(Bucket=self.workbench_bucket, Prefix=s3_prefix):
                for obj in page.get("Contents", []):
                    keys.append({"Key": obj["Key"]})

            if not keys:
                self.log.info(f"No reports found under '{s3_prefix}' to delete.")
                return

            # S3 delete_objects supports at most 1,000 keys per request
            for i in range(0, len(keys), 1000):
                batch = keys[i : i + 1000]
                response = self.s3_client.delete_objects(Bucket=self.workbench_bucket, Delete={"Objects": batch})
                for deleted in response.get("Deleted", []):
                    self.log.info(f"Deleted: {deleted['Key']}")
        except Exception as e:
            self.log.error(f"Failed to delete reports recursively at '{location}': {e}")
            raise

    def __repr__(self) -> str:
        """Return a formatted string representation of the ReportStore contents."""
        summary_df = self.summary()
        if summary_df.empty:
            return f"{self.__class__.__name__}: No reports found in the store."

        max_location_len = summary_df["location"].str.len().max() + 2
        summary_df["location"] = summary_df["location"].str.ljust(max_location_len)
        summary_df["size (MB)"] = summary_df["size (MB)"].apply(lambda x: f"{x:.2f} MB")
        summary_df["modified"] = summary_df["modified"].apply(lambda x: f" ({x})")
        return summary_df.to_string(index=False, header=False)
