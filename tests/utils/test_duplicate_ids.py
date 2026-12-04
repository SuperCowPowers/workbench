"""Unit tests for non-unique id_column handling in FeatureSet prep and cross-fold inference merges."""

import logging
import pandas as pd
import pytest

from workbench.core.artifacts.endpoint_core import EndpointCore
from workbench.utils.feature_prep import ensure_id_column


@pytest.fixture
def workbench_warnings(caplog):
    """Capture warnings from the `workbench` logger (which sets propagate=False)."""
    logger = logging.getLogger("workbench")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="workbench")
    yield caplog
    logger.removeHandler(caplog.handler)


def test_ensure_id_column_unique_no_warning(workbench_warnings):
    df = pd.DataFrame({"mol_id": ["A", "B", "C"], "val": [1.0, 2.0, 3.0]})
    out_df, id_col = ensure_id_column(df, "mol_id")

    assert id_col == "mol_id"
    assert len(out_df) == 3
    assert not workbench_warnings.records


def test_ensure_id_column_duplicates_warns(workbench_warnings):
    df = pd.DataFrame({"udm_mol_bat_id": ["IDC-1", "IDC-1", "IDC-1", "IDC-2", "IDC-2", "IDC-3"], "auc": range(6)})
    out_df, id_col = ensure_id_column(df, "udm_mol_bat_id")

    assert id_col == "udm_mol_bat_id"
    assert len(out_df) == 6
    warnings = [r.message for r in workbench_warnings.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "udm_mol_bat_id" in warnings[0]
    assert "2 duplicated IDs" in warnings[0]
    assert "6 rows, 3 unique" in warnings[0]


def test_merge_fs_columns_unique_ids(workbench_warnings):
    oof = pd.DataFrame({"id": ["A", "B", "C"], "target": [1.0, 2.0, 3.0], "prediction": [1.1, 1.9, 3.2]})
    fs_df = pd.DataFrame({"id": ["A", "B", "C"], "smiles": ["C", "CC", "CCC"], "prj": ["P1", "P2", "P3"]})

    merged = EndpointCore._merge_fs_columns(oof, fs_df, "id", ["smiles", "prj"], fs_name="test_fs")

    assert len(merged) == 3
    assert merged["smiles"].tolist() == ["C", "CC", "CCC"]
    assert merged["prj"].tolist() == ["P1", "P2", "P3"]
    assert not workbench_warnings.records


def test_merge_fs_columns_duplicate_ids_constant_meta(workbench_warnings):
    # Simulates IDC-23090-1 appearing multiple times with identical smiles & datasource
    oof = pd.DataFrame(
        {
            "udm_mol_bat_id": ["IDC-1", "IDC-1", "IDC-1", "IDC-2"],
            "auc": [100.0, 200.0, 300.0, 400.0],
            "prediction": [110.0, 210.0, 290.0, 390.0],
        }
    )
    fs_df = pd.DataFrame(
        {
            "udm_mol_bat_id": ["IDC-1", "IDC-1", "IDC-1", "IDC-2"],
            "smiles": ["CCO", "CCO", "CCO", "CCC"],
            "udm_asy_datasource": ["SHE", "SHE", "SHE", "CRO"],
        }
    )

    merged = EndpointCore._merge_fs_columns(
        oof, fs_df, "udm_mol_bat_id", ["smiles", "udm_asy_datasource"], fs_name="auc_mouse_f1"
    )

    # Must stay 4 rows (not 3^2 + 1 = 10)
    assert len(merged) == 4
    assert merged["smiles"].tolist() == ["CCO", "CCO", "CCO", "CCC"]
    assert merged["udm_asy_datasource"].tolist() == ["SHE", "SHE", "SHE", "CRO"]
    warnings = [r.message for r in workbench_warnings.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "constant per ID" in warnings[0]


def test_merge_fs_columns_duplicate_ids_varying_meta(workbench_warnings):
    oof = pd.DataFrame(
        {
            "udm_mol_bat_id": ["IDC-1", "IDC-1", "IDC-2"],
            "auc": [100.0, 200.0, 300.0],
            "prediction": [110.0, 190.0, 310.0],
        }
    )
    fs_df = pd.DataFrame(
        {
            "udm_mol_bat_id": ["IDC-1", "IDC-1", "IDC-2"],
            "smiles": ["CCO", "CCO", "CCC"],
            "udm_prj_code": ["C2", "C5", "C1"],
        }
    )

    merged = EndpointCore._merge_fs_columns(
        oof, fs_df, "udm_mol_bat_id", ["smiles", "udm_prj_code"], fs_name="auc_mouse_f1"
    )

    assert len(merged) == 3
    assert merged["smiles"].tolist() == ["CCO", "CCO", "CCC"]
    assert merged["udm_prj_code"].tolist() == ["C2", "C2", "C1"]
    warnings = [r.message for r in workbench_warnings.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "['udm_prj_code']" in warnings[0]


def test_merge_fs_columns_empty_fs_df():
    oof = pd.DataFrame({"id": ["A", "B"], "target": [1.0, 2.0], "prediction": [1.1, 2.1]})
    fs_df = pd.DataFrame({"id": pd.Series(dtype="object"), "smiles": pd.Series(dtype="object")})

    merged = EndpointCore._merge_fs_columns(oof, fs_df, "id", ["smiles"])
    assert len(merged) == 2
    assert merged["smiles"].isna().all()
