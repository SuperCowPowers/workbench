"""Tests for residual_analysis, upgraded performance charts, and high-residual HTG report sections."""

import numpy as np
import pandas as pd
import pytest

from workbench.algorithms.models.residual_analysis import ResidualAnalysis, residual_analysis
from workbench.reports import Report, sections
from workbench.utils.plots import performance as perf_plots


def _synthetic_smiles_predictions() -> pd.DataFrame:
    """Build a synthetic molecular dataset exercising all residual diagnostic categories."""
    rows = []

    # 1. Smooth well-behaved alkanol / carboxylic acid backbone (30 rows)
    base_smiles = [
        "CCCCO",
        "CCCCCO",
        "CCCCCCO",
        "CCCCCCCO",
        "CCCCCCCCO",
        "CCCC(=O)O",
        "CCCCC(=O)O",
        "CCCCCC(=O)O",
        "CCCCCCC(=O)O",
        "CCCCCCCC(=O)O",
        "CCCCN",
        "CCCCCN",
        "CCCCCCN",
        "CCCCCCCN",
        "CCCCCCCCN",
        "CCCOC",
        "CCCCOC",
        "CCCCCOC",
        "CCCCCCOC",
        "CCCCCCCOC",
        "CC(C)CCO",
        "CC(C)CCCO",
        "CC(C)CCCCO",
        "CC(C)CC(=O)O",
        "CC(C)CCC(=O)O",
        "CCC(C)CCO",
        "CCC(C)CCCO",
        "CCCC(C)CCO",
        "CCCC(C)CCCO",
        "CCCCC(C)CCO",
    ]
    rng = np.random.default_rng(7)
    for i, smi in enumerate(base_smiles):
        y = -1.5 - 0.12 * (i % 10) + float(rng.normal(0.0, 0.08))
        pred = y + float(rng.normal(0.0, 0.12))
        rows.append(
            {
                "id": f"smooth_{i:02d}",
                "smiles": smi,
                "solubility": y,
                "prediction": pred,
                "confidence": 0.85,
                "series": "aliphatic",
            }
        )

    # 2. Tight benzene-derivative pocket where one compound is a label/neighborhood outlier
    aryl_pocket = [
        ("aryl_01", "c1ccc(cc1)CCO", -1.20, -1.18, 0.88),
        ("aryl_02", "c1ccc(cc1)CCCO", -1.25, -1.22, 0.86),
        ("aryl_03", "c1ccc(cc1)CCCCO", -1.30, -1.28, 0.87),
        ("aryl_04", "Cc1ccc(cc1)CCO", -1.22, -1.24, 0.85),
        ("aryl_05", "Cc1ccc(cc1)CCCO", -1.27, -1.25, 0.85),
        ("aryl_06", "CCc1ccc(cc1)CCO", -1.28, -1.26, 0.84),
        # Outlier: measured value jumps massively away from tight pocket, while model predicts pocket value
        ("aryl_outlier", "CCc1ccc(cc1)CCCO", -5.80, -1.30, 0.80),
    ]
    for cid, smi, y, pred, conf in aryl_pocket:
        rows.append(
            {
                "id": cid,
                "smiles": smi,
                "solubility": y,
                "prediction": pred,
                "confidence": conf,
                "series": "aryl",
            }
        )

    # 3. Duplicate structure with conflicting measured target values
    rows.append(
        {
            "id": "dup_a",
            "smiles": "c1ccc(cc1)C(=O)O",
            "solubility": -1.10,
            "prediction": -2.80,
            "confidence": 0.72,
            "series": "aryl",
        }
    )
    rows.append(
        {
            "id": "dup_b",
            "smiles": "c1ccc(cc1)C(=O)O",
            "solubility": -4.60,
            "prediction": -2.80,
            "confidence": 0.72,
            "series": "aryl",
        }
    )

    # 4. Isolated OOD structure far from aliphatic/simple aryl space with high error
    rows.append(
        {
            "id": "ood_01",
            "smiles": "FC(F)(F)S(=O)(=O)N1CCN(CC1)c2nc(Br)ccn2",
            "solubility": -7.20,
            "prediction": -2.10,
            "confidence": 0.25,
            "series": "exotic",
        }
    )

    return pd.DataFrame(rows)


def _synthetic_feature_predictions(n: int = 80) -> pd.DataFrame:
    """Build a numeric-feature dataset without SMILES."""
    rng = np.random.default_rng(42)
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.0, 1.0, size=n)
    f3 = rng.normal(0.0, 1.0, size=n)
    y = 2.0 * f1 - 1.5 * f2 + 0.5 * f3 + rng.normal(0.0, 0.25, size=n)
    pred = 2.0 * f1 - 1.5 * f2 + 0.5 * f3 + rng.normal(0.0, 0.25, size=n)

    # Inject an isolated OOD high-residual point
    f1[0], f2[0], f3[0] = 8.0, -7.5, 6.5
    y[0] = 25.0
    pred[0] = 10.0

    # Inject a duplicate feature vector with conflicting targets
    f1[1], f2[1], f3[1] = f1[2], f2[2], f3[2]
    y[1] = y[2] + 8.0
    pred[1] = y[2]

    # Inject a steep neighbor target jump
    f1[3], f2[3], f3[3] = f1[4] + 0.01, f2[4] + 0.01, f3[4]
    y[3] = y[4] - 7.0
    pred[3] = y[4]

    return pd.DataFrame(
        {
            "id": [f"row_{i:03d}" for i in range(n)],
            "f1": f1,
            "f2": f2,
            "f3": f3,
            "y": y,
            "prediction": pred,
        }
    )


def test_residual_analysis_returns_none_without_smiles_or_features():
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "prediction": [1.1, 1.9, 3.2]})
    assert residual_analysis(df, "y") is None


def test_residual_analysis_smiles_identifies_categories_and_confidence():
    df = _synthetic_smiles_predictions()
    analysis = residual_analysis(df, "solubility", prediction="prediction", key="id", smiles_col="smiles")

    assert isinstance(analysis, ResidualAnalysis)
    assert analysis.n_rows == len(df)
    assert analysis.n_high >= 3
    assert "Fingerprint" in analysis.space_label
    assert not analysis.high_residuals.empty

    cats = set(analysis.high_residuals["category"])
    # Duplicate conflict and isolated OOD should be detected
    assert "duplicate_conflict" in cats
    assert "isolated_ood" in cats
    # Aryl outlier should be flagged as either htg_cliff or neighbor_outlier
    aryl_row = analysis.rows.loc[analysis.rows["id"] == "aryl_outlier"].iloc[0]
    assert aryl_row["category"] in ("htg_cliff", "neighbor_outlier")

    # Confidence summary should be populated because 'confidence' column exists
    assert analysis.summary["median_conf_high"] is not None
    assert analysis.summary["median_conf_ok"] is not None
    assert "UQ confidence" in analysis.summary_text()


def test_residual_analysis_feature_space():
    df = _synthetic_feature_predictions()
    analysis = residual_analysis(
        df, "y", prediction="prediction", key="id", smiles_col=None, features=["f1", "f2", "f3"]
    )

    assert isinstance(analysis, ResidualAnalysis)
    assert analysis.n_high >= 3
    assert "Feature space" in analysis.space_label
    cats = set(analysis.high_residuals["category"])
    assert "duplicate_conflict" in cats
    assert analysis.summary["htg_enrichment"] is not None


@pytest.mark.parametrize("log", [False, True])
def test_performance_section_with_smiles_renders_cleanly_without_overlaps(tmp_path, log):
    df = _synthetic_smiles_predictions()
    if log:
        # Convert to strictly positive scale for log fold-error mode
        df["solubility"] = np.power(10.0, df["solubility"] + 8.0)
        df["prediction"] = np.power(10.0, df["prediction"] + 8.0)

    section = sections.performance(
        df,
        "solubility",
        prediction="prediction",
        key="id",
        smiles_col="smiles",
        log=log,
        unit="uM" if log else "logS",
    )

    # Backwards-compatible frames + new residual diagnostic frames
    assert "performance_rows" in section.frames
    assert "performance_breakout" in section.frames
    assert "performance_high_residuals" in section.frames
    assert "performance_neighborhood" in section.frames

    expected_err = "log10_fold" if log else "error"
    assert list(section.frames["performance_rows"].columns) == ["id", "solubility", "prediction", expected_err]

    report = Report(title=f"Performance test (log={log})", name=f"perf_test_{log}")
    report.add(section)
    audit = report.save(tmp_path / f"perf_{log}.pdf", publish=False)

    assert audit == {"overlaps": [], "glyphs": []}


def test_pred_vs_actual_with_group_and_details():
    """Verify pred_vs_actual works cleanly with groups= coloring and with show_details toggled."""
    import matplotlib.pyplot as plt

    df = _synthetic_smiles_predictions()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    perf_plots.pred_vs_actual(df["solubility"], df["prediction"], groups=df["series"], ax=axes[0])
    perf_plots.pred_vs_actual(df["solubility"], df["prediction"], show_details=False, ax=axes[1])
    perf_plots.residuals(df["solubility"], df["prediction"], ax=axes[2])
    plt.close(fig)
