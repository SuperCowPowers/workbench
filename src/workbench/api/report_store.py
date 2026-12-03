"""ReportStore: Fast/efficient storage of PDF reports in AWS S3"""

import logging
from typing import Union

# Workbench Imports
from workbench.core.report_store_core import ReportStoreCore
from workbench.utils.config_manager import ConfigManager
from workbench.core.cloud_platform.aws.aws_account_clamp import AWSAccountClamp


class ReportStore(ReportStoreCore):
    """ReportStore: Storage and retrieval of PDF reports in AWS S3.

    Orchestration-side wrapper around :class:`ReportStoreCore`. Pulls the
    workbench bucket from :class:`ConfigManager` and a refreshable boto3
    session from :class:`AWSAccountClamp`. Rooted at ``s3://<WORKBENCH_BUCKET>/reports/``.

    Common Usage:
        ```python
        from workbench.api import ReportStore

        report_store = ReportStore()

        # List reports (optionally under a namespace prefix)
        report_store.list()
        report_store.list(prefix="/harmony")

        # Store a report from a local PDF path, bytes, or a Report object
        report_store.upsert("/harmony/cmax/cmax_model", "cmax_model.pdf")

        # Retrieve PDF bytes or download to disk
        pdf_bytes = report_store.get("/harmony/cmax/cmax_model")
        report_store.get("/harmony/cmax/cmax_model", dest_path="/tmp/cmax_model.pdf")

        # Delete a report
        report_store.delete("/harmony/cmax/cmax_model")
        ```
    """

    def __init__(self, path_prefix: Union[str, None] = None):
        """ReportStore Init Method

        Args:
            path_prefix (Union[str, None], optional): Add a path prefix under ``reports/`` (Defaults to None)
        """
        bucket = ConfigManager().get_config("WORKBENCH_BUCKET")
        session = AWSAccountClamp().boto3_session
        super().__init__(path_prefix=path_prefix, s3_bucket=bucket, boto3_session=session)
        self.log = logging.getLogger("workbench")


if __name__ == "__main__":
    """Exercise the ReportStore Class"""
    report_store = ReportStore()

    print("Summary of ReportStore:")
    print(report_store.summary())

    sample_pdf = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
    loc = report_store.upsert("/testing/sample_report", sample_pdf, metadata={"title": "Sample Report"})
    print(f"Stored at: {loc} ({report_store.s3_uri(loc)})")
    print("Exists?", report_store.check(loc))
    print("Metadata:", report_store.metadata(loc))
    print("Bytes retrieved:", len(report_store.get(loc)))
    print("ReportStore repr:\n", report_store)

    report_store.delete(loc)
    print("Exists after delete?", report_store.check(loc))
