"""Unit tests for ModelReadiness and its integration into data_quality."""

import numpy as np
import pandas as pd
import pytest

from workbench.algorithms.models.model_readiness import ModelReadiness, model_readiness
from workbench.utils.pandas_utils import data_quality


def _synthetic_tabular(n: int = 160, noise: float = 0.25, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    y = 2.5 * x1 - 1.5 * x2 + 0.8 * x1 * x2 + rng.normal(0, noise, n)
    return pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(n)],
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "source": rng.choice(["A", "B", "C"], size=n),
            "target": y,
        }
    )


def _synthetic_smiles(n: int = 90, seed: int = 7) -> pd.DataFrame:
    """Simple alkyl/alkoxy/halo series whose target tracks chain length + logP."""
    rng = np.random.default_rng(seed)
    scaffolds = ["c1ccccc1", "c1ccncc1", "C1CCCCC1"]
    substituents = ["", "O", "N", "F", "Cl", "C(=O)O", "OC", "C#N"]
    smiles, targets = [], []
    for i in range(n):
        sc = scaffolds[i % len(scaffolds)]
        chain = "C" * ((i // len(scaffolds)) % 6)
        sub = substituents[(i // 11) % len(substituents)]
        smi = f"{chain}{sc}{sub}"
        smiles.append(smi)
        # Predictable target: decreases with chain length, shifts with scaffold/polar sub
        y = -0.6 * len(chain) + (0.8 if sub in ("O", "N", "C(=O)O") else -0.3) + rng.normal(0, 0.15)
        targets.append(y)
    return pd.DataFrame({"id": [f"m{i}" for i in range(n)], "smiles": smiles, "solubility": targets})


def test_clean_tabular_reports_strong_signal_and_few_suspects():
    df = _synthetic_tabular(n=180, noise=0.2)
    mr = model_readiness(df, target="target", key="id", features=["x1", "x2", "x3"], n_scrambles=3)

    assert isinstance(mr, ModelReadiness)
    assert mr.n_rows == 180
    assert mr.feature_source == "features"
    assert not mr.has_chemical_similarity
    assert mr.xgb_r2 > 0.80
    assert mr.ridge_r2 > 0.70
    assert mr.knn_r2 > 0.70
    assert mr.xgb_r2 > mr.y_scramble_max + 0.5
    assert mr.local_r2_ceiling > 0.60
    assert len(mr.probes) == 4
    assert len(mr.learning_curve) == 4
    assert len(mr.suspects) <= 3
    assert "strong signal" in mr.verdict
    assert "5-fold cheap models" in mr.summary_text()


def test_noise_collapse_flags_signal_and_local_noise():
    rng = np.random.default_rng(1)
    df = _synthetic_tabular(n=150, noise=0.2)
    df["target"] = rng.normal(0, 5.0, len(df))
    mr = model_readiness(df, target="target", key="id", features=["x1", "x2", "x3"], n_scrambles=3)

    checks = mr.findings.set_index("check")
    assert checks.loc["signal", "severity"] == "warn"
    assert checks.loc["local_noise", "severity"] == "warn"
    assert mr.has_warnings
    assert "collapses" in mr.verdict


def test_label_corruption_flags_label_suspects():
    df = _synthetic_tabular(n=200, noise=0.15, seed=3)
    # Corrupt 6 well-separated interior points (radius < 1.2 so each has tight, consistent neighbors)
    interior = df[df["x1"] ** 2 + df["x2"] ** 2 + df["x3"] ** 2 < 1.5].index[:6]
    df.loc[interior, "target"] += 15.0
    corrupted_ids = set(df.loc[interior, "id"])

    mr = model_readiness(df, target="target", key="id", features=["x1", "x2", "x3"], n_scrambles=3)
    flagged_ids = set(mr.suspects["id"])
    assert len(corrupted_ids & flagged_ids) >= 5
    assert "label_suspect" in set(mr.findings["check"])


def test_power10_unit_mixup_flags_unit_suspects():
    df = _synthetic_tabular(n=200, noise=0.1, seed=5)
    # Positive percent-like target in [10, 95]
    z = (df["target"] - df["target"].mean()) / df["target"].std()
    df["pct_f"] = (100.0 / (1.0 + np.exp(-z))).clip(10.0, 95.0)
    unit_rows = np.arange(0, 120, 15)  # 8 rows (4%) entered as 0-1 fractions
    df.loc[unit_rows, "pct_f"] /= 100.0
    unit_ids = set(df.loc[unit_rows, "id"])

    mr = model_readiness(df, target="pct_f", key="id", features=["x1", "x2", "x3"], log_scale=False, n_scrambles=3)
    flagged_unit = set(mr.rows[mr.rows["category"] == "unit_suspect"]["id"])
    assert mr.power10_counts.get("10^-2", 0) >= 5
    assert len(unit_ids & flagged_unit) >= 5
    assert "unit_suspect" in set(mr.findings["check"])


def test_metadata_shift_detects_group_protocol_bias():
    df = _synthetic_tabular(n=200, noise=0.2, seed=9)
    df.loc[df["source"] == "C", "target"] += 4.0
    # A target-derived bin column should be ignored by auto metadata scan
    df["target_class"] = pd.qcut(df["target"], 3, labels=["low", "med", "high"])

    mr = model_readiness(df, target="target", key="id", features=["x1", "x2", "x3"], n_scrambles=3)
    assert not mr.metadata_shifts.empty
    assert "target_class" not in set(mr.metadata_shifts["column"])
    top = mr.metadata_shifts.iloc[0]
    assert top["column"] == "source"
    assert top["worst_group"] == "C"
    assert top["eta2"] > 0.15
    assert "metadata_shift" in set(mr.findings["check"])


def test_smiles_only_dataframe_uses_fingerprints_and_chem_similarity():
    df = _synthetic_smiles(n=90)
    mr = model_readiness(df, target="solubility", key="id", n_scrambles=2)

    assert mr.feature_source == "smiles"
    assert mr.has_chemical_similarity
    assert 0.0 <= mr.median_similarity <= 1.0
    assert mr.xgb_r2 > 0.4


def test_data_quality_attaches_readiness_when_features_or_smiles_given():
    df = _synthetic_tabular(n=100, noise=0.2)
    dq_with = data_quality(df, key="id", target="target", features=["x1", "x2", "x3"])
    dq_off = data_quality(df, key="id", target="target", features=["x1", "x2", "x3"], readiness=False)
    dq_plain = data_quality(df, key="id", target="target")

    assert dq_with.readiness is not None
    assert dq_with.readiness.xgb_r2 > 0.7
    assert dq_off.readiness is None
    assert dq_plain.readiness is None  # no features and no smiles column -> tabular checks only


def test_model_readiness_validation_errors():
    df = _synthetic_tabular(n=15)
    with pytest.raises(ValueError, match="not found"):
        model_readiness(df, target="missing_col", key="id", features=["x1"])
    with pytest.raises(ValueError, match="at least"):
        model_readiness(df, target="target", key="id", features=["x1"])
    df_big = pd.DataFrame({"id": [f"c{i}" for i in range(40)], "target": np.arange(40.0)})
    with pytest.raises(ValueError, match="features"):
        model_readiness(df_big, target="target", key="id")


def test_model_readiness_grouped_cv_and_variogram():
    """Repeated compounds use GroupKFold (no leakage) and variogram tightens with similarity."""
    rng = np.random.default_rng(11)
    n_cmpd = 45
    x1 = rng.normal(0, 1, n_cmpd)
    x2 = rng.normal(0, 1, n_cmpd)
    # Pure random target per compound (no feature signal), repeated 3x per compound:
    # row-level CV would leak compound identity (R² ~ 0.9), while grouped CV must stay near <= 0.
    cmpd_y = rng.normal(0, 10, n_cmpd)
    rows = []
    for i in range(n_cmpd):
        for arm in range(3):
            rows.append(
                {
                    "arm_id": f"c{i}_a{arm}",
                    "compound": f"c{i}",
                    "x1": x1[i],
                    "x2": x2[i],
                    "target": cmpd_y[i] + rng.normal(0, 0.2),
                }
            )
    df_noise = pd.DataFrame(rows)
    mr_grouped = model_readiness(
        df_noise, target="target", key="arm_id", replicate_key="compound", features=["x1", "x2"], n_scrambles=2
    )
    assert mr_grouped.grouped_by == ["compound"]
    assert "grouped CV" in mr_grouped.summary_text()
    assert mr_grouped.xgb_r2 < 0.2  # no compound leakage across folds

    # Smooth signal: variogram SD at highest similarity bin should be clearly lower than at lowest bin
    df_smooth = _synthetic_tabular(n=120, noise=0.2, seed=9)
    mr_smooth = model_readiness(df_smooth, target="target", key="id", features=["x1", "x2", "x3"], n_scrambles=2)
    vg = mr_smooth.variogram
    assert not vg.empty
    assert {"bin", "sim_mid", "n_pairs", "sd", "mad_sd", "implied_r2"}.issubset(vg.columns)
    assert vg.iloc[-1]["sd"] < vg.iloc[0]["sd"]
