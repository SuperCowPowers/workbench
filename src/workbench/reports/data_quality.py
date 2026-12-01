"""Data quality report for a DataFrame: run data_quality + ModelReadiness and write the PDF"""

from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from workbench.reports import sections
from workbench.reports.report import Report
from workbench.utils.pandas_utils import data_quality


def data_quality_report(
    df: pd.DataFrame,
    path: Union[str, Path],
    title: str = "Data quality",
    key: Union[str, List[str], None] = None,
    target: Optional[str] = None,
    replicate_key: Union[str, List[str], None] = None,
    log_scale: Optional[bool] = None,
    features: Optional[List[str]] = None,
    smiles_col: Optional[str] = "smiles",
    metadata_cols: Optional[List[str]] = None,
    readiness: bool = True,
    summary: Optional[str] = None,
    filters: Optional[List[str]] = None,
    overwrite: bool = False,
    publish: bool = True,
) -> Report:
    """Run ``data_quality`` (with noise floor and model readiness) and write a PDF report.

    Args:
        df (pd.DataFrame): Input DataFrame (from a DataSource, FeatureSet, or table).
        path (Union[str, Path]): Where to write the PDF.
        title (str): Report and section title. Defaults to ``"Data quality"``.
        key (Union[str, List[str], None]): Column(s) identifying each row.
        target (Optional[str]): Regression target column for target health, noise floor,
            and model readiness.
        replicate_key (Union[str, List[str], None]): Column(s) naming what the target measures.
        log_scale (Optional[bool]): Evaluate noise floor and model readiness on log10 values.
        features (Optional[List[str]]): Feature columns for ``model_readiness``.
        smiles_col (Optional[str]): SMILES column for fingerprints and chemical similarity.
        metadata_cols (Optional[str]): Extra metadata columns to check for residual shifts.
        readiness (bool): Whether to run ``model_readiness``. Defaults to True.
        summary (Optional[str]): Optional summary sentence for Page 1.
        filters (Optional[List[str]]): Optional scope/filter bullets for Page 1.
        overwrite (bool): Replace an existing PDF. Defaults to False.
        publish (bool): Publish detail frames to the DataFrame Store. Defaults to True.

    Returns:
        Report: The saved report.
    """
    dq = data_quality(
        df,
        key=key,
        target=target,
        replicate_key=replicate_key,
        log_scale=log_scale,
        features=features,
        smiles_col=smiles_col,
        metadata_cols=metadata_cols,
        readiness=readiness,
    )
    report = Report(title, summary=summary, filters=filters)
    report.add(sections.data_quality(dq, title=title))
    report.save(path, overwrite=overwrite, publish=publish)
    return report
