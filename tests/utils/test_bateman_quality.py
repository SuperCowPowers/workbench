"""Tests for Bateman PK data quality checks, implied ka inversion, ParameterStore config, plot, and report section."""

from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from workbench.reports import Report, sections  # noqa: E402
from workbench.utils.data_quality import bateman_quality, solve_implied_ka  # noqa: E402
from workbench.utils.pk_utils import CL_TO_L_PER_H, bateman_concentration, bateman_tmax  # noqa: E402
from workbench.utils.plots.data import bateman_manifold  # noqa: E402


def _exact_bateman_frame(n: int = 30, seed: int = 0) -> pd.DataFrame:
    """Synthetic PO PK summary frame generated exactly from the 1-compartment Bateman model."""
    rng = np.random.default_rng(seed)
    dose = rng.choice([3.0, 10.0, 30.0], size=n)  # mg/kg
    cl = rng.uniform(5.0, 30.0, size=n)  # mL/min/kg
    vss = rng.uniform(1.0, 6.0, size=n)  # L/kg
    f_pct = rng.uniform(15.0, 85.0, size=n)  # %

    cl_l_h = cl * CL_TO_L_PER_H
    ke = cl_l_h / vss
    ka = ke * rng.uniform(1.5, 5.0, size=n)  # normal (non-flip-flop) absorption, within ka_bounds
    t12 = np.log(2.0) / ke
    tmax = bateman_tmax(ke, ka)
    f_dose = dose * (f_pct / 100.0)
    cmax_mg_l = bateman_concentration(tmax, f_dose, vss, ke, ka)
    auc_mg_h_l = f_dose / cl_l_h

    return pd.DataFrame(
        {
            "arm_id": [f"a{i}" for i in range(n)],
            "compound_id": [f"c{i}" for i in range(n)],
            "route": ["PO"] * n,
            "dose_mg_per_kg": dose,
            "f_percent": f_pct,
            "cl_ml_min_kg": cl,
            "vss_l_kg": vss,
            "half_life": t12,
            "tmax": tmax,
            "cmax_ng_ml": cmax_mg_l * 1000.0,
            "auc_inf_ng_h_ml": auc_mg_h_l * 1000.0,
            "auc_last_ng_h_ml": auc_mg_h_l * 1000.0 * 0.92,
            "_true_ka": ka,
        }
    )


def test_solve_implied_ka_inverts_normal_equal_and_flip_flop():
    ke = np.array([0.2, 0.5, 1.2, 0.3])
    ka_true = np.array([1.5, 0.5, 0.25, 4.0])  # normal, equal (ka == ke), flip-flop (ka < ke), fast
    tmax = bateman_tmax(ke, ka_true)
    ka_est = solve_implied_ka(ke, tmax)
    assert np.allclose(ka_est, ka_true, rtol=1e-6)
    assert np.isnan(solve_implied_ka(0.2, -1.0))


def test_exact_bateman_rows_all_pass_and_recover_ka():
    df = _exact_bateman_frame(25)
    res = bateman_quality(df, key="arm_id")
    assert res.n_evaluated == 25
    assert res.n_ok == 25
    assert res.fit_rate == pytest.approx(1.0)
    assert res.flagged.empty
    assert np.allclose(res.rows["shape_ratio"], 1.0, atol=1e-6)
    assert np.allclose(res.rows["auc_ratio"], 1.0, atol=1e-6)
    # Implied ka recovers true ka exactly
    merged = df[["arm_id", "_true_ka"]].merge(res.rows[["arm_id", "implied_ka"]], on="arm_id")
    assert np.allclose(merged["implied_ka"], merged["_true_ka"], rtol=1e-5)


def test_bateman_flags_unit_impossible_multi_comp_prolonged_flip_flop_and_mass_balance():
    df = _exact_bateman_frame(20).drop(columns=["_true_ka"])
    # Row 0: hard bound (AUClast > AUCinf)
    df.loc[0, "auc_last_ng_h_ml"] = df.loc[0, "auc_inf_ng_h_ml"] * 1.5
    # Row 1: unit mismatch (Cmax 1000x off, e.g. ug/mL vs ng/mL)
    df.loc[1, "cmax_ng_ml"] *= 1000.0
    # Row 2: impossible shape (Cmax * Tmax / AUCinf > shape_tol/e = 0.644, not near a 100x/1000x unit factor)
    df.loc[2, "cmax_ng_ml"] = 0.80 * df.loc[2, "auc_inf_ng_h_ml"] / df.loc[2, "tmax"]
    # Row 3: mass balance mismatch (F inflated 3x at high dose, keeping PO shape exact)
    df.loc[3, "f_percent"] *= 3.0
    # Row 4: multi-compartment sharp peak (shape_ratio ~ 2.5x, while Cmax*Tmax/AUC stays <= 1/e)
    df.loc[4, "tmax"] = 0.05
    df.loc[4, "cmax_ng_ml"] = (
        2.5
        * df.loc[4, "auc_inf_ng_h_ml"]
        * (np.log(2) / df.loc[4, "half_life"])
        * np.exp(-(np.log(2) / df.loc[4, "half_life"]) * 0.05)
    )
    # Row 5: prolonged absorption / blunted peak (shape_ratio ~ 0.35x)
    df.loc[5, "cmax_ng_ml"] *= 0.35
    # Row 6: flip-flop kinetics (ka < ke => lambda_z * Tmax > 1, still exact Bateman shape)
    ke6 = (df.loc[6, "cl_ml_min_kg"] * CL_TO_L_PER_H) / df.loc[6, "vss_l_kg"]
    ka6 = ke6 * 0.25
    t6 = float(bateman_tmax(ke6, ka6))
    fd6 = df.loc[6, "dose_mg_per_kg"] * df.loc[6, "f_percent"] / 100.0
    df.loc[6, "tmax"] = t6
    df.loc[6, "cmax_ng_ml"] = float(bateman_concentration(t6, fd6, df.loc[6, "vss_l_kg"], ke6, ka6)) * 1000.0

    res = bateman_quality(df, key="arm_id")
    cats = res.rows.set_index("arm_id")["category"].to_dict()
    assert cats["a0"] == "hard_bound"
    assert cats["a1"] == "unit_mismatch"
    assert cats["a2"] == "impossible_shape"
    assert cats["a3"] == "mass_balance_mismatch"
    assert cats["a4"] == "multi_compartment"
    assert cats["a5"] == "prolonged_abs"
    assert cats["a6"] == "flip_flop"
    assert sum(v == "ok" for v in cats.values()) == 13
    assert res.has_warnings


def test_bateman_ka_modes_and_iv_pairing():
    df = _exact_bateman_frame(12).drop(columns=["_true_ka"])
    # Split CL/Vss onto separate IV rows to verify auto IV pairing
    iv = df[["compound_id", "cl_ml_min_kg", "vss_l_kg"]].copy()
    iv["arm_id"] = [f"iv_{i}" for i in range(len(iv))]
    iv["route"] = "IV"
    po = df.copy()
    po["cl_ml_min_kg"] = np.nan
    po["vss_l_kg"] = np.nan
    combined = pd.concat([po, iv], ignore_index=True)

    res = bateman_quality(combined, key="arm_id", compound_key="compound_id", ka="both", assumed_ka=1.0)
    assert res.iv_paired is True
    assert res.ka_mode == "both"
    assert res.assumed_ka == 1.0
    assert res.n_rows == 12
    assert res.rows["auc_ratio"].notna().all()
    assert "cmax_ratio_ka" in res.rows.columns and "tmax_ratio_ka" in res.rows.columns

    # Numeric ka override works directly
    res_num = bateman_quality(df, key="arm_id", ka=1.5)
    assert res_num.ka_mode == "assume" and res_num.assumed_ka == 1.5


def test_bateman_loads_named_parameter_store_config():
    df = _exact_bateman_frame(10).rename(
        columns={
            "arm_id": "udm_mol_bat_id",
            "cmax_ng_ml": "udm_asy_res_cmax_ng_per_ml",
            "tmax": "udm_asy_res_tmax_hr",
            "auc_inf_ng_h_ml": "udm_asy_res_aucinf_ng_h_per_ml",
            "half_life": "udm_asy_res_half_life_hr",
            "dose_mg_per_kg": "udm_asy_cnd_dose_mg_per_kg",
            "f_percent": "udm_asy_res_f_percent",
            "cl_ml_min_kg": "udm_asy_res_cl_ml_per_min_per_kg",
            "vss_l_kg": "udm_asy_res_vss_l_per_kg",
            "route": "udm_asy_cnd_route",
        }
    )
    stored_cfg = {
        "columns": {
            "cmax": "udm_asy_res_cmax_ng_per_ml",
            "tmax": "udm_asy_res_tmax_hr",
            "auc_inf": "udm_asy_res_aucinf_ng_h_per_ml",
            "half_life": "udm_asy_res_half_life_hr",
            "dose": "udm_asy_cnd_dose_mg_per_kg",
            "f_percent": "udm_asy_res_f_percent",
            "cl": "udm_asy_res_cl_ml_per_min_per_kg",
            "vss": "udm_asy_res_vss_l_per_kg",
            "route": "udm_asy_cnd_route",
        },
        "key": "udm_mol_bat_id",
        "ka": "infer",
    }
    with patch("workbench.api.ParameterStore") as mock_ps:
        mock_ps.return_value.get.return_value = stored_cfg
        res = bateman_quality(df, param_key="/harmony/data_quality/bateman_pk")
    assert res.n_evaluated == 10 and res.n_ok == 10


def test_bateman_manifold_plot_and_report_section_render_cleanly(tmp_path):
    df = _exact_bateman_frame(20).drop(columns=["_true_ka"])
    df.loc[0, "cmax_ng_ml"] *= 100.0  # unit mismatch
    df.loc[1, "cmax_ng_ml"] *= 0.35  # prolonged abs
    res = bateman_quality(df, key="arm_id")

    fig = bateman_manifold(res, title="Bateman")
    assert fig.axes[0].get_title(loc="left") == "Bateman"

    report = Report("Bateman test", summary="Checking Bateman PK consistency.")
    report.add(sections.bateman_quality(res, title="Bateman PK consistency", name="bateman"))
    lint = report.save(tmp_path / "bateman.pdf", publish=False)
    assert lint == {"overlaps": [], "glyphs": []}


def test_bateman_supraphysiological_f_tiers():
    df = _exact_bateman_frame(10).drop(columns=["_true_ka", "cl_ml_min_kg", "vss_l_kg"])
    # Row 0: plausible F > 100% under 1 mpk IV + higher PO dose -> info only, still ok on Bateman shape
    df.loc[0, "f_percent"] = 135.0
    # Row 1: extreme F > 200% -> warn finding + f_extreme flag, without breaking Bateman shape category
    df.loc[1, "f_percent"] = 350.0

    res = bateman_quality(df, key="arm_id")
    assert res.n_ok == 10
    by_check = res.findings.set_index("check")
    assert by_check.loc["f_above_100", "severity"] == "info"
    assert by_check.loc["f_above_100", "count"] == 1
    assert by_check.loc["f_extreme", "severity"] == "warn"
    assert by_check.loc["f_extreme", "count"] == 1
    assert list(res.rows.loc[res.rows["f_extreme"], "arm_id"]) == ["a1"]

    # Custom threshold (e.g. f_warn_pct=120) promotes Row 0 to f_extreme as well
    res_strict = bateman_quality(df, key="arm_id", f_warn_pct=120.0)
    assert res_strict.findings.set_index("check").loc["f_extreme", "count"] == 2
