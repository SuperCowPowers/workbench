"""Tests for the PK curve math in pk_utils."""

import numpy as np
import pandas as pd
import pytest

from workbench.utils.pk_utils import (
    HARD_CHECKS,
    auc_u_error_terms,
    bateman_concentration,
    bateman_from_exposure,
    bateman_tmax,
    bateman_unit_peak,
    bateman_unit_peak_auc,
    curve_fold_error,
    detect_multi_dose,
    eccs_class,
    exposure,
    nca,
    nca_parameters,
    pk_curve_quality,
    pk_summary_quality,
    plausibility_flags,
    solve_ka_ke,
    unbound_concentration,
)

PARAMS = pd.DataFrame(
    {
        "cl_ml_min_kg": [20.0, 5.0, 60.0],
        "vss_l_kg": [2.0, 0.5, 8.0],
        "f_percent": [10.0, 80.0, 40.0],
        "fu_percent": [1.0, 20.0, 5.0],
    },
    index=["a", "b", "c"],
)


def test_bateman_broadcasts_like_the_scalar_form():
    """Array inputs, including a ka == ke element, match the per-compound scalar calls."""
    t = np.linspace(0, 24, 50)
    ke = np.array([0.5, 1.0, 2.0])
    stacked = bateman_concentration(t[None, :], 1.0, 1.0, ke[:, None], 1.0)
    for row, k in zip(stacked, ke):
        assert row == pytest.approx(bateman_concentration(t, 1.0, 1.0, k, 1.0))
    assert bateman_tmax(ke, 1.0)[1] == pytest.approx(1.0)


def test_auc_u_matches_the_integrated_curve():
    """auc_u = fu·F·Dose/CL must equal the area under the unbound curve."""
    t = np.linspace(0, 400, 400_000)
    area = np.trapezoid(unbound_concentration(PARAMS, t, dose=10.0), t, axis=1)
    assert area == pytest.approx(exposure(PARAMS, dose=10.0)["auc_u"].to_numpy(), rel=1e-4)


def test_cmax_u_is_the_curve_peak():
    t = np.linspace(0, 48, 200_000)
    curves = unbound_concentration(PARAMS, t)
    summary = exposure(PARAMS)
    assert curves.max(axis=1) == pytest.approx(summary["cmax_u"].to_numpy(), rel=1e-6)
    assert t[curves.argmax(axis=1)] == pytest.approx(summary["tmax"].to_numpy(), rel=1e-3)


def test_auc_u_ignores_vss_and_ka():
    wider = PARAMS.assign(vss_l_kg=PARAMS["vss_l_kg"] * 3)
    assert exposure(wider, ka=0.2)["auc_u"].to_numpy() == pytest.approx(exposure(PARAMS)["auc_u"].to_numpy())


def test_curve_fold_error_is_one_for_identical_curves():
    assert curve_fold_error(PARAMS, PARAMS).to_numpy() == pytest.approx(1.0)


def test_curve_fold_error_reads_an_amplitude_shift():
    """Doubling F scales the curve, so the gap is 2x wherever both curves clear the floor.

    Only the sliver where the doubled curve is above the floor and the measured one is not
    reads less, so the score lands just under 2.
    """
    doubled = PARAMS.assign(f_percent=PARAMS["f_percent"] * 2)
    assert curve_fold_error(PARAMS, doubled).to_numpy() == pytest.approx(2.0, rel=0.05)
    assert (curve_fold_error(PARAMS, doubled) <= 2.0).all()


def test_curve_fold_error_caps_a_vanishing_prediction_at_the_floor():
    """A week-long measured half-life against a sub-hour prediction costs at most 1/floor."""
    slow = pd.DataFrame({"cl_ml_min_kg": [0.2], "vss_l_kg": [3.0], "f_percent": [40.0], "fu_percent": [10.0]})
    fast = slow.assign(cl_ml_min_kg=[40.0])
    for max_hours in (None, 24):
        score = curve_fold_error(slow, fast, max_hours=max_hours).iloc[0]
        assert 5 < score <= 100


def test_curve_fold_error_is_symmetric_in_a_rescaled_curve():
    """Over- and under-predicting by the same factor score the same."""
    assert curve_fold_error(PARAMS, PARAMS.assign(f_percent=PARAMS["f_percent"] * 3)).to_numpy() == pytest.approx(
        curve_fold_error(PARAMS.assign(f_percent=PARAMS["f_percent"] * 3), PARAMS).to_numpy(), rel=0.05
    )


def test_curve_fold_error_is_nan_for_a_nonpositive_prediction():
    broken = PARAMS.assign(f_percent=[10.0, -5.0, 40.0])
    result = curve_fold_error(PARAMS, broken)
    assert np.isnan(result["b"]) and not result.drop("b").isna().any()


def test_auc_u_error_terms_sum_to_the_auc_u_log_ratio():
    predicted = PARAMS.assign(cl_ml_min_kg=[24.0, 5.0, 30.0], f_percent=[25.0, 60.0, 40.0], vss_l_kg=[9.0, 1.0, 2.0])
    terms = auc_u_error_terms(PARAMS, predicted)
    ratio = exposure(predicted)["auc_u"] / exposure(PARAMS)["auc_u"]
    assert terms["auc_u"].to_numpy() == pytest.approx(np.log10(ratio).to_numpy())
    assert terms[["fu", "f", "cl"]].sum(axis=1).to_numpy() == pytest.approx(terms["auc_u"].to_numpy())
    assert terms.loc["c", "cl"] == pytest.approx(np.log10(2.0))


def test_plausibility_flags():
    rows = pd.DataFrame(
        {
            "cl_ml_min_kg": [20.0, 0.0, 20.0, 20.0, 80.0, 20.0, 20.0],
            "vss_l_kg": [2.0, 2.0, 0.01, 150.0, 2.0, 2.0, 2.0],
            "f_percent": [50.0, 50.0, 50.0, 50.0, 60.0, 120.0, 0.0],
            "fu_percent": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        },
        index=["ok", "zero_cl", "tiny_vss", "huge_vss", "first_pass", "f_over", "zero_f"],
    )
    flags = plausibility_flags(rows)
    assert not flags.loc["ok"].any()
    assert flags.loc["zero_cl", "cl_nonpositive"]
    assert flags.loc["tiny_vss", "vss_below_plasma"]
    assert flags.loc["huge_vss", "vss_high"] and not flags.loc["huge_vss", HARD_CHECKS].any()
    assert flags.loc["first_pass", "f_above_hepatic_ceiling"] and not flags.loc["first_pass", HARD_CHECKS].any()
    assert flags.loc["f_over", "f_above_hepatic_ceiling"] and not flags.loc["f_over", HARD_CHECKS].any()
    assert flags.loc["zero_f", "f_nonpositive"]


def _curve(curve_id, t, c, route="PO", blq=None):
    blq = np.zeros(len(t), dtype=bool) if blq is None else blq
    return pd.DataFrame({"curve_id": curve_id, "time_h": t, "conc": c, "blq": blq, "route": route})


def test_nca_recovers_a_bateman_curve():
    """Densely sampled one-compartment oral curve: NCA returns the analytic summaries."""
    ke, ka, f_dose, volume = 0.2, 1.5, 10.0, 2.0
    t = np.concatenate([np.linspace(0.05, 4, 80), np.linspace(4.5, 36, 64)])
    result = nca(_curve("a", t, bateman_concentration(t, f_dose, volume, ke, ka))).loc["a"]
    # the tie rule extends the fit toward the absorption phase, so the slope is close, not exact
    assert result["lambda_z"] == pytest.approx(ke, rel=1e-2)
    assert result["half_life"] == pytest.approx(np.log(2) / ke, rel=1e-2)
    assert result["auc_inf"] == pytest.approx(f_dose / (volume * ke), rel=1e-3)
    assert result["mrt"] == pytest.approx(1 / ke + 1 / ka, rel=1e-2)
    assert result["tmax"] == pytest.approx(bateman_tmax(ke, ka), abs=0.05)
    assert result["extrap_percent"] < 1.0


def test_nca_iv_curve_is_exact_with_back_extrapolated_c0():
    """Mono-exponential IV decline: C0 and the log-down trapezoids recover the analytic areas."""
    t = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    c = 100.0 * np.exp(-0.3 * t)
    result = nca(_curve("iv", t, c, route="IV")).loc["iv"]
    assert result["auc_last"] == pytest.approx((100.0 - c[-1]) / 0.3)
    assert result["auc_inf"] == pytest.approx(100.0 / 0.3)
    assert result["mrt"] == pytest.approx(1 / 0.3)
    assert result["cmax"] == pytest.approx(c[0]) and result["tmax"] == 0.25
    # with no route, the curve starts at its first sample
    assert nca(_curve("iv", t, c), route=None).loc["iv", "auc_inf"] == pytest.approx(c[0] / 0.3)
    assert result["lambda_z"] == pytest.approx(0.3)
    assert result["lambda_z_n"] == 5  # every sample after Cmax


def test_nca_blq_rule():
    """Leading BLQ counts as zero; embedded and trailing BLQ are dropped."""
    t = np.array([0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0])
    c = np.array([0.0, 50.0, 80.0, 40.0, 0.0, 10.0, 5.0, 0.0])
    with_blq = nca(_curve("x", t, c, blq=c == 0)).loc["x"]
    keep = [0, 1, 2, 3, 5, 6]
    without = nca(_curve("x", t[keep], c[keep], blq=(c == 0)[keep])).loc["x"]
    assert with_blq["n_blq"] == 3
    assert with_blq["tlast"] == 12.0 and with_blq["clast"] == 5.0
    assert with_blq["auc_last"] == pytest.approx(without["auc_last"])
    # the leading zero contributes the 0.5 -> 1.0 triangle and nothing before it
    from_first_quantifiable = nca(_curve("x", t[keep][1:], c[keep][1:]), route=None).loc["x", "auc_last"]
    assert with_blq["auc_last"] == pytest.approx(from_first_quantifiable + 0.5 * 50.0 / 2)


def test_nca_returns_nan_rather_than_guessing():
    """No quantifiable sample, too short a tail, or a rising tail leave the dependent columns NaN."""
    curves = pd.concat(
        [
            _curve("all_blq", [1.0, 2.0], [0.0, 0.0], blq=[True, True]),
            _curve("short", [1.0, 2.0, 4.0], [10.0, 20.0, 5.0]),
            _curve("rising", [1.0, 2.0, 4.0, 8.0, 12.0], [20.0, 1.0, 2.0, 3.0, 4.0]),
        ]
    )
    result = nca(curves)
    assert result.loc["all_blq", ["cmax", "auc_last"]].isna().all()
    assert result.loc["all_blq", "n_blq"] == 2
    assert result.loc["short", "auc_last"] > 0
    assert result.loc[["short", "rising"], ["lambda_z", "auc_inf", "half_life", "mrt"]].isna().all().all()


def test_nca_parameters_recover_the_generating_values():
    """IV and PO curves simulated from known CL, Vss and F, in nM, come back in reporting units."""
    cl, vss, f, mol_wt = 30.0, 2.0, 40.0, 400.0  # mL/min/kg, L/kg, %, g/mol
    ke = 0.06 * cl / vss
    to_nm = 1e6 / mol_wt  # mg/L -> nM
    t = np.concatenate([np.linspace(0.05, 2, 40), np.linspace(2.25, 12, 40)])
    iv_dose, po_dose = 1.0, 10.0
    curves = pd.concat(
        [
            _curve("iv", t, to_nm * iv_dose / vss * np.exp(-ke * t), route="IV"),
            _curve("po", t, to_nm * bateman_concentration(t, po_dose * f / 100, vss, ke, 3.0)),
            _curve("orphan", t, to_nm * bateman_concentration(t, po_dose * f / 100, vss, ke, 3.0)),
        ]
    )
    arms = pd.DataFrame(
        {
            "route": ["IV", "PO", "PO"],
            "dose_mg_per_kg": [iv_dose, po_dose, po_dose],
            "compound_id": ["m1", "m1", "m2"],
            "mol_wt": mol_wt,
        },
        index=pd.Index(["iv", "po", "orphan"], name="curve_id"),
    )
    params = nca_parameters(nca(curves), arms, mol_wt="mol_wt")
    assert params.loc["iv", "cl_ml_min_kg"] == pytest.approx(cl, rel=1e-3)
    assert params.loc["iv", "vss_l_kg"] == pytest.approx(vss, rel=1e-3)
    assert params.loc["iv", "vz_l_kg"] == pytest.approx(vss, rel=1e-3)
    assert params.loc["po", "f_percent"] == pytest.approx(f, rel=1e-2)
    assert params.loc["po", "auc_inf_ng_h_ml"] == pytest.approx(1000 * po_dose * f / 100 / (0.06 * cl), rel=1e-2)
    # IV curves carry no F, extravascular curves no CL, and a PO curve with no IV partner no F
    assert np.isnan(params.loc["iv", "f_percent"]) and np.isnan(params.loc["po", "cl_ml_min_kg"])
    assert np.isnan(params.loc["orphan", "f_percent"])


def test_solve_ka_ke_inverts_bateman_tmax():
    """solve_ka_ke recovers (ke, ka) to high accuracy across normal and clamped regimes."""
    ke_true = np.array([0.05, 0.25, 0.8])
    ka_true = np.array([1.5, 2.0, 4.0])
    tmax = bateman_tmax(ke_true, ka_true)
    t_half = np.log(2.0) / ke_true

    ke_hat, ka_hat = solve_ka_ke(tmax, t_half)
    assert ke_hat == pytest.approx(ke_true, rel=1e-9)
    assert ka_hat == pytest.approx(ka_true, rel=1e-6)
    assert bateman_tmax(ke_hat, ka_hat) == pytest.approx(tmax, rel=1e-9)

    # Scalar call and clamped infeasible regime (tmax >= t_half / ln(2))
    ke_c, ka_c = solve_ka_ke(3.0, 1.0)
    assert ke_c == pytest.approx(1.0 / 3.0)
    assert ka_c == pytest.approx(1.0 / 3.0)


def test_bateman_from_exposure_cmax_and_auc_anchors():
    """Cmax-anchored and AUC-anchored exposure curves hit exact peak, Tmax, and integral."""
    t = np.linspace(0.0, 120.0, 120_001)
    tmax, t_half, cmax = 1.5, 4.0, 500.0
    c_peak = bateman_from_exposure(t, tmax, t_half, cmax=cmax)
    assert c_peak.max() == pytest.approx(cmax, rel=1e-5)
    assert t[c_peak.argmax()] == pytest.approx(tmax, rel=1e-3)

    ke, ka = solve_ka_ke(tmax, t_half)
    expected_auc = cmax * bateman_unit_peak_auc(ke, ka, tmax)
    assert np.trapezoid(c_peak, t) == pytest.approx(expected_auc, rel=1e-3)

    # Area-anchored curve with the same AUC matches the Cmax-anchored curve identically
    c_auc = bateman_from_exposure(t, tmax, t_half, auc=expected_auc)
    assert c_auc == pytest.approx(c_peak, rel=1e-6)
    assert bateman_unit_peak(tmax, ke, ka, tmax) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        bateman_from_exposure(t, tmax, t_half)
    with pytest.raises(ValueError):
        bateman_from_exposure(t, tmax, t_half, cmax=cmax, auc=expected_auc)


def test_detect_multi_dose_identifies_bid_tid_and_filters_noise():
    """detect_multi_dose counts real BID/TID redoses while ignoring early absorption dips and LLOQ tail noise."""
    curves = pd.concat(
        [
            # Clean single-dose Bateman curve
            _curve("single", [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0], [500, 1000, 900, 400, 100, 30, 5]),
            # BID (q8h): sharp rebound at 8.5h after 8h trough
            _curve("bid_q8h", [0.5, 1.0, 4.0, 8.0, 8.5, 12.0, 24.0], [1000, 800, 200, 20, 900, 150, 5]),
            # TID (q8h): two redoses at 8h and 16h
            _curve("tid_q8h", [0.5, 4.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0], [2000, 600, 40, 800, 300, 45, 250, 20]),
            # Embedded BLQ followed by a second dose
            _curve(
                "blq_redose",
                [0.5, 4.0, 8.0, 9.0, 12.0],
                [1000, 200, 0.0, 800, 100],
                blq=[False, False, True, False, False],
            ),
            # Early absorption dip at 1h (< min_dose_interval_h) -> still 1 dose
            _curve("early_dip", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], [270, 200, 140, 2600, 1500, 180]),
            # Late LLOQ noise bump at 72h (0.02% of first peak < min_peak_fraction) -> still 1 dose
            _curve("lloq_noise", [0.5, 3.0, 12.0, 24.0, 48.0, 72.0], [250_000, 90_000, 2700, 120, 3.0, 45.0]),
            # LLOQ jitter after embedded BLQ (40 -> 1.8 -> BLQ -> 3.0, < 2x above last quant and < 15% Cmax) -> 1 dose
            _curve(
                "blq_jitter",
                [0.25, 1.0, 4.0, 8.0, 12.0, 24.0],
                [40.0, 25.0, 1.8, 0.0, 0.0, 3.0],
                blq=[False, False, False, True, True, False],
            ),
            # All BLQ -> 0 doses
            _curve("all_blq", [1.0, 2.0, 4.0], [0.0, 0.0, 0.0], blq=[True, True, True]),
        ]
    )
    res = detect_multi_dose(curves)

    assert res.loc["single", "num_doses"] == 1 and not res.loc["single", "is_multi_dose"]
    assert res.loc["early_dip", "num_doses"] == 1 and not res.loc["early_dip", "is_multi_dose"]
    assert res.loc["lloq_noise", "num_doses"] == 1 and not res.loc["lloq_noise", "is_multi_dose"]
    assert res.loc["blq_jitter", "num_doses"] == 1 and not res.loc["blq_jitter", "is_multi_dose"]
    assert res.loc["all_blq", "num_doses"] == 0 and not res.loc["all_blq", "is_multi_dose"]

    assert res.loc["bid_q8h", "num_doses"] == 2
    assert bool(res.loc["bid_q8h", "is_multi_dose"]) is True
    assert res.loc["bid_q8h", "first_redose_h"] == pytest.approx(8.0)
    assert res.loc["bid_q8h", "dose_interval_h"] == pytest.approx(8.0)
    assert res.loc["bid_q8h", "max_rebound_ratio"] == pytest.approx(45.0)

    assert res.loc["tid_q8h", "num_doses"] == 3
    assert res.loc["tid_q8h", "first_redose_h"] == pytest.approx(8.0)
    assert res.loc["tid_q8h", "dose_interval_h"] == pytest.approx(8.0)

    assert res.loc["blq_redose", "num_doses"] == 2
    assert np.isinf(res.loc["blq_redose", "max_rebound_ratio"])


def test_pk_curve_quality_scores_clean_noisy_and_multidose_curves():
    """pk_curve_quality gives 1.0 to clean single-dose, penalizes poor/sparse tails, and 0.0 to multi-dose/BLQ."""
    t_clean = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    c_clean = bateman_concentration(t_clean, 10.0, 2.0, 0.25, 2.0)
    curves = pd.concat(
        [
            _curve("clean", t_clean, c_clean),
            _curve("sparse", [0.5, 1.0, 2.0], [100.0, 200.0, 150.0]),
            _curve("bid", [0.5, 1.0, 4.0, 8.0, 8.5, 12.0, 24.0], [1000, 800, 200, 20, 900, 150, 5]),
            _curve("all_blq", [1.0, 2.0], [0.0, 0.0], blq=[True, True]),
        ]
    )
    q = pk_curve_quality(curves)
    assert q.loc["clean", "quality_score"] == pytest.approx(1.0)
    assert not q.loc["clean", "is_multi_dose"]
    assert not q.loc["clean", "sparse_curve"]

    # Sparse with no terminal fit gets penalized but stays in (0, 1)
    assert 0.0 < q.loc["sparse", "quality_score"] < 0.5
    assert bool(q.loc["sparse", "sparse_curve"]) is True
    assert bool(q.loc["sparse", "no_terminal_fit"]) is True

    # Multi-dose and all-BLQ are hard-disqualified to 0.0
    assert q.loc["bid", "quality_score"] == 0.0
    assert q.loc["bid", "num_doses"] == 2
    assert q.loc["all_blq", "quality_score"] == 0.0


def test_pk_summary_quality_flags_plausibility_f_over_100_and_replicate_spread():
    """pk_summary_quality scores clean rows 1.0, penalizes F>100% and replicate spread, and zeroes hard violations."""
    df = pd.DataFrame(
        {
            "mol": ["clean", "f_high", "hard_bad", "noisy", "noisy"],
            "cl_ml_min_kg": [15.0, 20.0, -5.0, 20.0, 20.0],
            "vss_l_kg": [2.0, 2.0, 2.0, 2.0, 2.0],
            "f_percent": [40.0, 180.0, 50.0, 30.0, 30.0],
            "cmax": [500.0, 500.0, 500.0, 100.0, 1000.0],  # 10x replicate spread on 'noisy'
        },
        index=["r0", "r1", "r2", "r3", "r4"],
    )
    q = pk_summary_quality(df, species="mouse", group_col="mol", target_col="cmax")
    assert q.loc["r0", "quality_score"] == pytest.approx(1.0)
    assert not q.loc["r0", "hard_violation"]

    assert bool(q.loc["r1", "f_over_100"]) is True
    assert 0.2 <= q.loc["r1", "quality_score"] <= 0.55

    assert bool(q.loc["r2", "hard_violation"]) is True
    assert q.loc["r2", "quality_score"] == 0.0

    assert bool(q.loc["r3", "high_replicate_spread"]) is True
    assert bool(q.loc["r4", "high_replicate_spread"]) is True
    assert 0.5 <= q.loc["r3", "quality_score"] < 0.85


def test_eccs_class_assigns_all_six_classes_and_handles_missing():
    """eccs_class maps ionization, permeability, and MW into ECCS classes 1A/1B/2/3A/3B/4."""
    df = pd.DataFrame(
        {
            "mw": [320.0, 520.0, 480.0, 300.0, 550.0, 450.0, np.nan],
            "caco2_pappab": [12.0, 12.0, 10.0, 1.5, 1.5, 2.0, 10.0],
            "pka_a1": [4.2, 4.5, np.nan, 4.0, 3.8, 10.0, 4.0],
            "pka_b1": [np.nan, 9.0, 8.8, np.nan, 8.5, np.nan, np.nan],
        },
        index=["c1a", "c1b", "c2", "c3a", "c3b", "c4", "missing_mw"],
    )
    res = eccs_class(df)
    assert res.loc["c1a", "ionization_state"] == "acid"
    assert res.loc["c1a", "eccs_class"] == "1A"
    assert bool(res.loc["c1a", "hepatic_metabolism_dominated"]) is True

    assert res.loc["c1b", "ionization_state"] == "zwitterion"
    assert res.loc["c1b", "eccs_class"] == "1B"
    assert res.loc["c1b", "primary_clearance"] == "hepatic_uptake"
    assert bool(res.loc["c1b", "hepatic_metabolism_dominated"]) is False

    assert res.loc["c2", "ionization_state"] == "base"
    assert res.loc["c2", "eccs_class"] == "2"
    assert bool(res.loc["c2", "hepatic_metabolism_dominated"]) is True

    assert res.loc["c3a", "eccs_class"] == "3A"
    assert res.loc["c3a", "primary_clearance"] == "renal"

    assert res.loc["c3b", "eccs_class"] == "3B"
    assert res.loc["c3b", "primary_clearance"] == "hepatic_uptake_or_renal"

    assert res.loc["c4", "ionization_state"] == "neutral"
    assert res.loc["c4", "eccs_class"] == "4"
    assert res.loc["c4", "primary_clearance"] == "renal"

    assert res.loc["missing_mw", "eccs_class"] is None
    assert bool(res.loc["missing_mw", "hepatic_metabolism_dominated"]) is False
