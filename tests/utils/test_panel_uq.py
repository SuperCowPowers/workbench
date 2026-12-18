"""Tests for generic multi-head panel UQ in workbench.utils.panel_uq."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from workbench.utils.panel_uq import (
    QUANTILE_NAMES,
    QUANTILE_PROBS,
    ConformalBandCalibrator,
    assign_confidence_tiers,
    blend_panel_bands,
    curve_confidence,
    dose_scaled_draws,
    evaluate_selective_uq,
    fit_conformal_calibrator,
    fit_parameter_scale,
    fit_residual_copula,
    predict_blended_uq,
    predict_panel_uq,
    propagate_function_uq,
    sample_correlated_quantiles,
    summarize_band_uq,
)
from workbench.utils.pk_utils import CL_TO_L_PER_H, DEFAULT_KA, bateman_concentration, bateman_from_exposure


def _make_quantile_row(means: dict, stds: dict, suffix: str = "_prediction") -> pd.Series:
    """Build a synthetic Workbench prediction row with exact Gaussian quantiles."""
    z = norm.ppf(QUANTILE_PROBS)
    data = {}
    for h, mu in means.items():
        sd = stds[h]
        data[f"{h}{suffix}"] = mu
        for qn, zi in zip(QUANTILE_NAMES, z):
            data[f"{h}_{qn}"] = mu + sd * zi
    return pd.Series(data)


def test_fit_residual_copula_recovers_correlation_and_is_psd():
    """Correlated OOF residuals produce an accurate PSD Gaussian copula matrix."""
    rng = np.random.default_rng(0)
    n = 500
    cov = np.array([[1.0, 0.7, -0.4], [0.7, 1.0, -0.2], [-0.4, -0.2, 1.0]])
    err = rng.multivariate_normal(np.zeros(3), cov, size=n)
    oof = pd.DataFrame(
        {
            "a_obs": np.zeros(n),
            "a_prediction": err[:, 0],
            "b_obs": np.zeros(n),
            "b_prediction": err[:, 1],
            "c_obs": 10.0 ** np.ones(n),
            "c_prediction": 10.0 ** (1.0 + 0.2 * err[:, 2]),
        }
    )
    sigma = fit_residual_copula(oof, ["a", "b", "c"], log_heads={"a", "b"})
    assert sigma.shape == (3, 3)
    assert np.allclose(np.diag(sigma), 1.0)
    assert np.linalg.eigvalsh(sigma).min() > 0
    assert sigma[0, 1] == pytest.approx(0.7, abs=0.10)
    assert sigma[0, 2] == pytest.approx(-0.4, abs=0.10)

    assert np.allclose(fit_residual_copula(oof.head(3), ["a", "b", "c"], log_heads={"a", "b"}), np.eye(3))


def test_sample_correlated_quantiles_preserves_correlation_and_bounds():
    """Correlated draws preserve cross-head correlation and respect physical bounds."""
    row = _make_quantile_row({"x": 0.0, "y": 50.0}, {"x": 1.0, "y": 30.0}, suffix="_pred")
    corr = np.array([[1.0, 0.8], [0.8, 1.0]])
    draws = sample_correlated_quantiles(
        row, ["x", "y"], corr, n_samples=4000, seed=7, scale=1.3, log_heads={"x"}, bounds={"y": (1.0, 100.0)}
    )
    assert np.corrcoef(draws["x"], draws["y"])[0, 1] > 0.65
    assert draws["y"].min() >= 1.0
    assert draws["y"].max() <= 100.0


def test_parameter_space_bands_remain_monotone_post_peak():
    """Even with wide CL uncertainty and scale > 1, the upper 80% Bateman band never rises at late times."""
    # Mirrors IDC-11275 where CL has a wide Q10-Q90 spread and scale_80 > 1.3
    row = _make_quantile_row(
        {"log_vss": np.log10(0.57), "log_cl": np.log10(1.8), "f": 60.0},
        {"log_vss": 0.09, "log_cl": 0.60, "f": 22.0},
        suffix="_pred",
    )
    t = np.linspace(10.0, 120.0, 50)
    cal = ConformalBandCalibrator(
        heads=("log_vss", "log_cl", "f"),
        corr=np.eye(3),
        scale_50=1.1,
        scale_80=1.5,
        log_heads=("log_vss", "log_cl"),
        bounds={"f": (0.5, 150.0)},
    )

    def m1_fn(d):
        cl, vss = 10.0 ** d["log_cl"], 10.0 ** d["log_vss"]
        ke = CL_TO_L_PER_H * cl / vss
        f_dose = (300.0 * d["f"] / 100.0)[:, None]
        return 1000.0 * bateman_concentration(t[None, :], f_dose, vss[:, None], ke[:, None], DEFAULT_KA)

    band = cal.predict_band(row, m1_fn, n_samples=500, seed=42)
    # Upper 80% bound must be monotonically non-increasing after peak (t >= 10 h)
    assert np.all(np.diff(band["cal_hi_80"]) <= 1e-6)
    assert np.all(band["cal_lo_80"] <= band["cal_lo_50"])
    assert np.all(band["cal_hi_50"] <= band["cal_hi_80"])


def test_propagate_exposure_and_conformal_roundtrip():
    """Exposure-panel propagation, fit_parameter_scale bisection, and JSON roundtrip work cleanly."""
    row = _make_quantile_row(
        {"cmax": 500.0, "log_tmax": 0.0, "log_thalf": 0.6},
        {"cmax": 80.0, "log_tmax": 0.15, "log_thalf": 0.15},
        suffix="_pred",
    )
    t = np.array([0.5, 1.0, 4.0, 12.0, 24.0])

    def m2_fn(d):
        return bateman_from_exposure(
            t[None, :], (10.0 ** d["log_tmax"])[:, None], (10.0 ** d["log_thalf"])[:, None], cmax=d["cmax"][:, None]
        )

    raw = propagate_function_uq(
        row,
        ["cmax", "log_tmax", "log_thalf"],
        np.eye(3),
        m2_fn,
        log_heads={"log_tmax", "log_thalf"},
        bounds={"cmax": (1.0, None)},
    )
    assert raw["pt"].shape == (5,)
    assert np.all(raw["lo_80"] <= raw["lo_50"])
    assert np.all(raw["hi_50"] <= raw["hi_80"])

    # Bisection finds exact scale for a monotone coverage curve
    scale = fit_parameter_scale(lambda s: min(1.0, 0.4 * s), target=0.80, lo=0.5, hi=3.0)
    assert scale == pytest.approx(2.0, abs=0.02)

    cal = ConformalBandCalibrator(
        heads=("a", "b"),
        corr=np.array([[1.0, 0.3], [0.3, 1.0]]),
        scale_50=1.05,
        scale_80=1.25,
        log_heads=("a",),
        bounds={"b": (0.5, 150.0)},
        metadata={"panel": "demo"},
    )
    restored = ConformalBandCalibrator.from_dict(cal.to_dict())
    assert restored.heads == ("a", "b")
    assert restored.log_heads == ("a",)
    assert restored.bounds == {"b": (0.5, 150.0)}
    assert np.allclose(restored.corr, cal.corr)
    assert restored.scale_80 == pytest.approx(1.25)
    assert restored.metadata["panel"] == "demo"


def test_logit_head_scaling_prevents_lower_tail_collapse():
    """Bounded percentage heads stretched in logit space stay strictly inside (0, 100)."""
    row = _make_quantile_row({"f_pct": 50.0}, {"f_pct": 30.0}, suffix="_pred")
    draws_lin = sample_correlated_quantiles(row, ["f_pct"], np.eye(1), n_samples=2000, seed=0, scale=1.8)
    draws_logit = sample_correlated_quantiles(
        row, ["f_pct"], np.eye(1), n_samples=2000, seed=0, scale=1.8, logit_heads={"f_pct": (0.0, 100.0)}
    )
    # Linear stretching crashes below 0 and above 100; logit stretching stays strictly inside (0, 100)
    assert draws_lin["f_pct"].min() < 0.0
    assert draws_lin["f_pct"].max() > 100.0
    assert draws_logit["f_pct"].min() > 0.0
    assert draws_logit["f_pct"].max() < 100.0

    # Roundtrip serialization of logit_heads
    cal = ConformalBandCalibrator(heads=("f_pct",), corr=np.eye(1), logit_heads={"f_pct": (0.0, 100.0)})
    restored = ConformalBandCalibrator.from_dict(cal.to_dict())
    assert restored.logit_heads == {"f_pct": (0.0, 100.0)}


def test_summarize_band_uq_ignores_vanishing_tail():
    """Active-window UQ width ignores vanishing tails clipped to floor (no fake 1.0x confidence)."""
    # Peak at 1000 with +/-3x band on first 3 points, then 17 points deep below 1% floor
    pt = np.array([1000.0, 500.0, 100.0] + [1e-6] * 17)
    lo80 = np.array([1000.0 / 3, 500.0 / 3, 100.0 / 3] + [1e-6] * 17)
    hi80 = np.array([1000.0 * 3, 500.0 * 3, 100.0 * 3] + [1e-6] * 17)
    summary = summarize_band_uq({"pt": pt, "cal_lo_80": lo80, "cal_hi_80": hi80, "cal_lo_50": lo80, "cal_hi_50": hi80})
    assert summary["fold_half_width_80"] == pytest.approx(3.0, rel=1e-3)
    assert summary["active_fraction"] == pytest.approx(3.0 / 20.0)


def test_blend_panel_bands_weights_sharper_panel_and_tracks_disagreement():
    """Inverse-variance blending leans on the tighter panel and widens when panels disagree."""
    t_len = 10
    pt_a = np.full(t_len, 100.0)
    pt_b = np.full(t_len, 400.0)  # 4x disagreement
    band_a = {"pt": pt_a, "lo_50": pt_a / 1.5, "hi_50": pt_a * 1.5, "lo_80": pt_a / 2.0, "hi_80": pt_a * 2.0}
    band_b = {"pt": pt_b, "lo_50": pt_b / 3.0, "hi_50": pt_b * 3.0, "lo_80": pt_b / 6.0, "hi_80": pt_b * 6.0}

    blended = blend_panel_bands({"m1": band_b, "m2": band_a})
    # Sharper panel (m2) gets higher weight, so blended point is closer to 100 than 400
    assert blended["weights"]["m2"] > blended["weights"]["m1"]
    assert blended["pt"][0] < 200.0
    assert blended["fold_disagreement"] > 1.2
    assert blended["fold_total_hw80"] > blended["log10_within_hw80"]
    assert np.all(blended["lo_80"] <= blended["lo_50"])
    assert np.all(blended["hi_50"] <= blended["hi_80"])

    # When two identical bands are blended, disagreement is 1.0x
    same = blend_panel_bands({"a": band_a, "b": band_a})
    assert same["fold_disagreement"] == pytest.approx(1.0, abs=1e-6)
    assert same["weights"]["a"] == pytest.approx(0.5)


def test_assign_confidence_tiers_and_selective_uq():
    """Confidence tiering respects thresholds, quantiles, and hard_fail; selective UQ tracks error drop."""
    scores = pd.Series([1.5, 2.0, 3.0, 5.0, 8.0, 12.0], index=list("abcdef"))
    hard_fail = pd.Series([True, False, False, False, False, False], index=scores.index)

    tiers = assign_confidence_tiers(scores, thresholds=(2.5, 6.0), hard_fail=hard_fail)
    # Row 'a' has low UQ (1.5) but hard_fail=True -> forced to 'low'
    assert tiers["a"] == "low"
    assert tiers["b"] == "high"
    assert tiers["c"] == "medium"
    assert tiers["d"] == "medium"
    assert tiers["e"] == "low"

    # Quantile-based tiering
    q_tiers = assign_confidence_tiers(scores, quantiles=(0.35, 0.70))
    assert set(q_tiers) == {"high", "medium", "low"}

    # Selective UQ evaluation on monotone error vs UQ
    fe = pd.Series([1.1, 1.3, 1.8, 2.5, 4.0, 6.0])
    sel = evaluate_selective_uq(fe, scores, coverages=(0.33, 0.67, 1.0))
    assert sel["gmfe"].iloc[0] < sel["gmfe"].iloc[-1]
    assert sel["pct_within_2x"].iloc[0] > sel["pct_within_2x"].iloc[-1]
    assert sel.attrs["spearman_rho"] == pytest.approx(1.0)


def test_fit_conformal_calibrator():
    """fit_conformal_calibrator combines copula fitting and 50%/80% bisection cleanly."""
    rng = np.random.default_rng(1)
    n = 40
    oof = pd.DataFrame(
        {
            "a_obs": np.zeros(n),
            "a_prediction": rng.normal(size=n),
            "b_obs": np.zeros(n),
            "b_prediction": rng.normal(size=n),
        }
    )

    def factory(_corr, band):
        slope = 0.5 if band == "50" else 0.4
        return lambda s: min(1.0, slope * s)

    cal = fit_conformal_calibrator(oof, ["a", "b"], factory, log_heads=("a",), metadata={"panel": "test"})
    assert cal.scale_50 == pytest.approx(1.0, abs=0.03)
    assert cal.scale_80 == pytest.approx(2.0, abs=0.03)
    assert cal.metadata["panel"] == "test"


def test_curve_confidence_monotonic_and_respects_hard_fail():
    """curve_confidence maps fold half-width to [0, 1] with ref_fold -> 0.5 and hard_fail -> 0.0."""
    assert curve_confidence(1.0) == pytest.approx(1.0)
    assert curve_confidence(5.0, ref_fold=5.0) == pytest.approx(0.5)
    assert curve_confidence(25.0, ref_fold=5.0) == pytest.approx(0.25)
    assert curve_confidence(np.nan) == 0.0
    assert curve_confidence(2.0, hard_fail=True) == 0.0

    s = pd.Series([1.0, 2.0, 5.0, 10.0, np.nan], index=list("abcde"))
    fail = pd.Series([False, True, False, False, False], index=s.index)
    out = curve_confidence(s, ref_fold=5.0, hard_fail=fail)
    assert isinstance(out, pd.Series)
    assert out["a"] == pytest.approx(1.0)
    assert out["b"] == 0.0
    assert out["c"] == pytest.approx(0.5)
    assert out["c"] > out["d"] > 0.0
    assert out["e"] == 0.0

    # summarize_band_uq and blend_panel_bands expose continuous confidence directly
    pt = np.full(6, 100.0)
    band = {"pt": pt, "lo_50": pt / 1.5, "hi_50": pt * 1.5, "lo_80": pt / 5.0, "hi_80": pt * 5.0}
    assert summarize_band_uq(band)["confidence"] == pytest.approx(0.5, rel=1e-3)
    assert blend_panel_bands({"m1": band, "m2": band})["confidence"] == pytest.approx(0.5, rel=1e-3)


def test_calibrator_endpoint_persistence_and_batch_inference():
    """save_to_endpoint/load_from_endpoint roundtrip and batch predict_panel_uq/predict_blended_uq work end-to-end."""

    class _DummyEndpoint:
        def __init__(self):
            self._meta = {}

        def upsert_workbench_meta(self, payload):
            self._meta.update(payload)

        def workbench_meta(self):
            return dict(self._meta)

    ep = _DummyEndpoint()
    cal = ConformalBandCalibrator(
        heads=("cmax", "log_tmax", "log_thalf"),
        corr=np.eye(3),
        scale_50=1.0,
        scale_80=1.15,
        log_heads=("log_tmax", "log_thalf"),
    )
    cal.save_to_endpoint(ep)
    restored = ConformalBandCalibrator.load_from_endpoint(ep)
    assert restored.scale_80 == pytest.approx(1.15)
    with pytest.raises(KeyError):
        ConformalBandCalibrator.load_from_endpoint(ep, key="missing_key")

    rows = pd.DataFrame(
        [
            _make_quantile_row(
                {"cmax": 500.0, "log_tmax": 0.0, "log_thalf": 0.6},
                {"cmax": 60.0, "log_tmax": 0.1, "log_thalf": 0.1},
                suffix="_pred",
            ),
            _make_quantile_row(
                {"cmax": 500.0, "log_tmax": 0.0, "log_thalf": 0.6},
                {"cmax": 250.0, "log_tmax": 0.3, "log_thalf": 0.3},
                suffix="_pred",
            ),
        ],
        index=["tight", "wide"],
    )
    t = np.array([0.5, 1.0, 4.0, 12.0])

    def factory(_row):
        return lambda d: bateman_from_exposure(
            t[None, :],
            (10.0 ** d["log_tmax"])[:, None],
            (10.0 ** d["log_thalf"])[:, None],
            cmax=np.maximum(d["cmax"], 1.0)[:, None],
        )

    out = predict_panel_uq(rows, restored, factory, n_samples=200, seed=42)
    assert list(out.index) == ["tight", "wide"]
    assert out.loc["tight", "confidence"] > out.loc["wide", "confidence"]
    assert 0.0 < out.loc["wide", "confidence"] < out.loc["tight", "confidence"] <= 1.0

    bl = predict_blended_uq(
        rows, {"m2a": restored, "m2b": restored}, {"m2a": factory, "m2b": factory}, n_samples=200, seed=42
    )
    assert bl.loc["tight", "fold_disagreement"] == pytest.approx(1.0, abs=1e-6)
    assert bl.loc["tight", "confidence"] > bl.loc["wide", "confidence"]


def test_dose_scaled_draws_widens_only_when_extrapolating_from_ref_dose():
    """dose_scaled_draws adds zero spread at ref_dose/point calls and widens smoothly with |log(dose/ref)|."""
    base = np.full(1000, 100.0)

    # Exact identity at ref_dose
    at_ref = dose_scaled_draws(base, dose=5.0, ref_dose=5.0, exponent=0.80, exponent_std=0.15)
    assert np.allclose(at_ref, base)

    # Deterministic scaling when exponent_std=0 or on length-1 point evaluations
    det = dose_scaled_draws(base, dose=50.0, ref_dose=5.0, exponent=0.80, exponent_std=0.0)
    assert np.allclose(det, 100.0 * (10.0**0.80))
    pt = dose_scaled_draws(np.array([100.0]), dose=50.0, ref_dose=5.0, exponent=0.80, exponent_std=0.15)
    assert pt[0] == pytest.approx(100.0 * (10.0**0.80))

    # Log10 spread grows monotonically as dose moves away from ref_dose (5 -> 30 -> 300 mg/kg)
    s_30 = np.std(np.log10(dose_scaled_draws(base, dose=30.0, ref_dose=5.0, exponent=0.80, exponent_std=0.15, seed=7)))
    s_300 = np.std(
        np.log10(dose_scaled_draws(base, dose=300.0, ref_dose=5.0, exponent=0.80, exponent_std=0.15, seed=7))
    )
    assert 0.0 < s_30 < s_300
    assert s_300 == pytest.approx(0.15 * np.log10(60.0), rel=0.1)
