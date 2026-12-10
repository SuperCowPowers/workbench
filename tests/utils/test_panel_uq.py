"""Tests for generic multi-head panel UQ in workbench.utils.panel_uq."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from workbench.utils.panel_uq import (
    QUANTILE_NAMES,
    QUANTILE_PROBS,
    ConformalBandCalibrator,
    fit_parameter_scale,
    fit_residual_copula,
    propagate_function_uq,
    sample_correlated_quantiles,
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
