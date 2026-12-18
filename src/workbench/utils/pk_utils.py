"""Pharmacokinetic curve math: the one-compartment oral (Bateman) model, the exposure
summaries used to score predicted PK parameters against measured ones, and
non-compartmental analysis (NCA) of measured concentration-time curves.

Parameter frames carry one row per compound and these columns:

    cl_ml_min_kg   total plasma clearance, mL/min/kg
    vss_l_kg        volume of distribution, L/kg
    f_percent      oral bioavailability, %
    fu_percent     plasma fraction unbound, % free

Dose is in mg/kg, so concentrations read in mg/L and AUC in mg·h/L. Fold-error
comparisons between two parameter frames do not depend on dose.
"""

import numpy as np
import pandas as pd

PK_PARAMS = ["cl_ml_min_kg", "vss_l_kg", "f_percent", "fu_percent"]

# mL/min/kg -> L/h/kg. CL and Vss are reported in units that do not agree.
CL_TO_L_PER_H = 0.06

# Absorption rate (1/h) assumed when none is measured. Nothing in an early ADMET package pins it down.
DEFAULT_KA = 1.0

# Hepatic blood flow, mL/min/kg (Davies & Morris 1993). Caps F for hepatically cleared compounds.
HEPATIC_BLOOD_FLOW = {"mouse": 90.0, "rat": 55.0, "monkey": 44.0, "dog": 31.0, "human": 21.0}

# Plausibility checks: HARD_CHECKS are impossible values, the rest are flags for review.
HARD_CHECKS = ["f_nonpositive", "fu_out_of_range", "cl_nonpositive", "vss_below_plasma"]

# Routes dosed straight into circulation: concentration at t=0 is not zero.
IV_ROUTES = {"IV"}

# Terminal-slope fits within this adjusted R² of the best one count as tied; the longest wins.
LAMBDA_Z_R2_TOLERANCE = 1e-4

# Precomputed lookup table for u = ln(r) / (r - 1), r = ka / ke > 1 (monotonically decreasing in r).
_R_GRID = 1.0 + np.geomspace(1e-6, 1e6, 2500)
_U_GRID = np.log(_R_GRID) / (_R_GRID - 1.0)
_U_ASC = _U_GRID[::-1]
_LOG_RM1_ASC = np.log(_R_GRID[::-1] - 1.0)

NCA_COLUMNS = [
    "n_points",
    "n_blq",
    "cmax",
    "tmax",
    "tlast",
    "clast",
    "auc_last",
    "auc_inf",
    "extrap_percent",
    "lambda_z",
    "lambda_z_n",
    "lambda_z_r2",
    "half_life",
    "aumc_inf",
    "mrt",
]

NCA_PARAM_COLUMNS = [
    "cmax_ng_ml",
    "auc_last_ng_h_ml",
    "auc_inf_ng_h_ml",
    "cl_ml_min_kg",
    "vss_l_kg",
    "vz_l_kg",
    "f_percent",
]

MULTI_DOSE_COLUMNS = [
    "num_doses",
    "is_multi_dose",
    "max_rebound_ratio",
    "first_redose_h",
    "dose_interval_h",
]

CURVE_QUALITY_COLUMNS = [
    "num_doses",
    "is_multi_dose",
    "n_quant",
    "sparse_curve",
    "no_terminal_fit",
    "high_extrap",
    "poor_terminal_r2",
    "quality_score",
]

SUMMARY_QUALITY_COLUMNS = [
    "hard_violation",
    "f_over_100",
    "f_above_hepatic_ceiling",
    "extreme_vss_or_thalf",
    "high_replicate_spread",
    "quality_score",
]

ECCS_COLUMNS = [
    "ionization_state",
    "eccs_class",
    "primary_clearance",
    "hepatic_metabolism_dominated",
]


def bateman_concentration(t, f_dose, volume, ke, ka):
    """Bateman one-compartment oral profile, mass units per volume unit. Broadcasts over all arguments."""
    t, ke, ka = np.asarray(t, dtype=float), np.asarray(ke, dtype=float), np.asarray(ka, dtype=float)
    # ka == ke is a removable singularity; the limit is the t*exp(-ke*t) form.
    with np.errstate(divide="ignore", invalid="ignore"):
        general = (f_dose * ka) / (volume * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))
    limit = (f_dose * ke / volume) * t * np.exp(-ke * t)
    return np.where(np.abs(ka - ke) < 1e-9, limit, general)[()]


def bateman_tmax(ke, ka):
    """Time of peak concentration. Broadcasts over both arguments."""
    ke, ka = np.asarray(ke, dtype=float), np.asarray(ka, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        general = np.log(ka / ke) / (ka - ke)
    return np.where(np.abs(ka - ke) < 1e-9, 1.0 / ke, general)[()]


def solve_ka_ke(tmax, t_half):
    """Solve oral (Tmax, terminal t½) for one-compartment Bateman rates (ke, ka), 1/h.

    Solves ``ke * tmax = ln(r) / (r - 1)`` for ``r = ka / ke > 1`` using a precomputed
    lookup table plus two Newton-Raphson steps (~1e-12 accuracy). Where ``tmax >= t_half / ln(2)``
    (outside the 1-compartment Bateman feasible region), clamps to the double-root limit
    ``ka = ke = 1 / tmax`` that still peaks at exact ``tmax``. Broadcasts over scalars or arrays.

    Args:
        tmax (float or array-like): Time to peak concentration, h.
        t_half (float or array-like): Terminal half-life, h.

    Returns:
        tuple: ``(ke, ka)`` in 1/h, matching the broadcast shape of ``tmax`` and ``t_half``.
    """
    tm = np.asarray(tmax, dtype=float)
    th = np.asarray(t_half, dtype=float)
    tm, th = np.broadcast_arrays(tm, th)
    ke = np.log(2.0) / th
    u = ke * tm
    clamped = u >= 1.0 - 1e-6
    u_safe = np.clip(u, _U_ASC[0], _U_ASC[-1])
    r = 1.0 + np.exp(np.interp(u_safe, _U_ASC, _LOG_RM1_ASC))
    for _ in range(2):
        g = np.log(r) - u_safe * (r - 1.0)
        dg = 1.0 / r - u_safe
        r = np.maximum(1.0 + 1e-9, r - g / dg)
    ke_out = np.where(clamped, 1.0 / tm, ke)[()]
    ka_out = np.where(clamped, 1.0 / tm, r * ke)[()]
    return ke_out, ka_out


def bateman_unit_peak(t, ke, ka, tmax):
    """Unit-peak Bateman shape S(t) normalized so S(tmax) = 1. Broadcasts over all arguments."""
    t = np.asarray(t, dtype=float)
    ke, ka, tmax = np.asarray(ke, dtype=float), np.asarray(ka, dtype=float), np.asarray(tmax, dtype=float)
    close = np.abs(ka - ke) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        peak = np.exp(-ke * tmax) - np.exp(-ka * tmax)
        general = (np.exp(-ke * t) - np.exp(-ka * t)) / peak
    limit = (t / tmax) * np.exp(1.0 - t / tmax)
    return np.where(close, limit, general)[()]


def bateman_unit_peak_auc(ke, ka, tmax):
    """Exact integral from 0 to infinity of ``bateman_unit_peak(t, ke, ka, tmax)``."""
    ke, ka, tmax = np.asarray(ke, dtype=float), np.asarray(ka, dtype=float), np.asarray(tmax, dtype=float)
    close = np.abs(ka - ke) < 1e-6
    return np.where(close, np.e * tmax, np.exp(ke * tmax) / ke)[()]


def bateman_from_exposure(t, tmax, t_half, cmax=None, auc=None):
    """Reconstruct a one-compartment oral curve C(t) from exposure summaries (Tmax, t½, Cmax or AUC).

    Solves ``(tmax, t_half) -> (ke, ka)`` for the unit-peak Bateman shape and scales amplitude
    to match either ``cmax`` (peak-anchored) or ``auc`` (area-anchored). Supply exactly one of
    ``cmax`` or ``auc``; output units match the supplied anchor (e.g., ng/mL if ``cmax`` is
    ng/mL or ``auc`` is ng·h/mL with ``t`` in hours).

    Args:
        t (float or array-like): Time points, h. Broadcasts with parameter arrays.
        tmax (float or array-like): Time to peak concentration, h.
        t_half (float or array-like): Terminal half-life, h.
        cmax (float or array-like, optional): Peak concentration anchor.
        auc (float or array-like, optional): Total area (AUCinf) anchor.

    Returns:
        np.ndarray or float: Concentration C(t) in the anchor's concentration units.
    """
    if (cmax is None) == (auc is None):
        raise ValueError("Specify exactly one of `cmax` or `auc` to anchor the Bateman curve.")
    ke, ka = solve_ka_ke(tmax, t_half)
    shape = bateman_unit_peak(t, ke, ka, tmax)
    if cmax is not None:
        return (np.asarray(cmax, dtype=float) * shape)[()]
    area = bateman_unit_peak_auc(ke, ka, tmax)
    return ((np.asarray(auc, dtype=float) / area) * shape)[()]


def elimination_rate(params: pd.DataFrame) -> np.ndarray:
    """Elimination rate constant ke = CL / Vss per compound, 1/h."""
    return CL_TO_L_PER_H * params["cl_ml_min_kg"].to_numpy(float) / params["vss_l_kg"].to_numpy(float)


def unbound_concentration(params: pd.DataFrame, t, dose: float = 1.0, ka: float = DEFAULT_KA) -> np.ndarray:
    """Unbound plasma concentration after a single oral dose.

    Args:
        params (pd.DataFrame): PK parameter frame (see module docstring).
        t (array-like): Hours. A 1-D grid shared by every compound, or one row per compound.
        dose (float): Oral dose, mg/kg. Defaults to 1.0.
        ka (float): Absorption rate constant, 1/h. Defaults to DEFAULT_KA.

    Returns:
        np.ndarray: Concentration in mg/L, one row per compound, one column per time point.
    """
    t = np.asarray(t, dtype=float)
    t = t[None, :] if t.ndim == 1 else t
    column = lambda name: params[name].to_numpy(float)[:, None]  # noqa: E731
    f_dose = dose * column("f_percent") / 100.0
    conc = bateman_concentration(t, f_dose, column("vss_l_kg"), elimination_rate(params)[:, None], ka)
    return column("fu_percent") / 100.0 * conc


def exposure(params: pd.DataFrame, dose: float = 1.0, ka: float = DEFAULT_KA) -> pd.DataFrame:
    """Unbound exposure summaries per compound after a single oral dose.

    `auc_u` is fu·F·Dose/CL and depends on neither ka nor Vss. `cmax_u` and `tmax` depend on
    ka, so they partly score the assumed absorption rate.

    Args:
        params (pd.DataFrame): PK parameter frame (see module docstring).
        dose (float): Oral dose, mg/kg. Defaults to 1.0.
        ka (float): Absorption rate constant, 1/h. Defaults to DEFAULT_KA.

    Returns:
        pd.DataFrame: auc_u (mg·h/L), half_life (h), tmax (h) and cmax_u (mg/L), indexed like `params`.
    """
    ke = elimination_rate(params)
    fu = params["fu_percent"].to_numpy(float) / 100.0
    f_dose = dose * params["f_percent"].to_numpy(float) / 100.0
    tmax = bateman_tmax(ke, ka)
    return pd.DataFrame(
        {
            "auc_u": fu * f_dose / (CL_TO_L_PER_H * params["cl_ml_min_kg"].to_numpy(float)),
            "half_life": np.log(2) / ke,
            "tmax": tmax,
            "cmax_u": fu * bateman_concentration(tmax, f_dose, params["vss_l_kg"].to_numpy(float), ke, ka),
        },
        index=params.index,
    )


def curve_fold_error(
    measured: pd.DataFrame,
    predicted: pd.DataFrame,
    ka: float = DEFAULT_KA,
    floor: float = 0.01,
    max_hours: float = None,
    n_points: int = 500,
) -> pd.Series:
    """Whole-curve agreement per compound: 10^mean|log10 Cu_pred(t) − log10 Cu_obs(t)|.

    Reads as an average fold error over the unbound curve. Both curves are clipped at a
    quantitation floor, `floor` × measured Cmax, the way an assay reports anything below
    its limit as not measurable, and the gap is averaged where either curve is above it.
    A predicted curve that vanishes while the measured one persists therefore costs at
    most 1/`floor`, rather than a log gap that grows without bound down the tail.

    Args:
        measured (pd.DataFrame): Measured PK parameter frame.
        predicted (pd.DataFrame): Predicted PK parameter frame, same index as `measured`.
        ka (float): Absorption rate constant shared by both curves, 1/h. Defaults to DEFAULT_KA.
        floor (float): Quantitation floor as a fraction of measured Cmax. Defaults to 0.01.
        max_hours (float, optional): Last time point, e.g. a study's last sample, h. Defaults to no cap.
        n_points (int): Time samples per compound. Defaults to 500.

    Returns:
        pd.Series: Fold error per compound (1.0 is a perfect overlay), indexed like `measured`;
            NaN where a predicted parameter is not positive.
    """
    valid = (predicted[PK_PARAMS] > 0).all(axis=1).to_numpy()

    # Ten half-lives of the slower process past each curve's peak puts both floors inside the grid
    with np.errstate(divide="ignore", invalid="ignore"):
        horizon = np.fmax(
            *(
                bateman_tmax(ke, ka) + 10 * np.log(2) / np.minimum(ke, ka)
                for ke in (elimination_rate(measured), elimination_rate(predicted))
            )
        )
    if max_hours is not None:
        horizon = np.minimum(horizon, max_hours)
    t = horizon[:, None] * np.linspace(0.0, 1.0, n_points)[None, :]

    obs = unbound_concentration(measured, t, ka=ka)
    pred = unbound_concentration(predicted, t, ka=ka)
    lloq = floor * unbound_concentration(measured, bateman_tmax(elimination_rate(measured), ka)[:, None], ka=ka)
    in_window = (obs >= lloq) | (pred >= lloq)
    gap = np.abs(np.log10(np.maximum(pred, lloq)) - np.log10(np.maximum(obs, lloq)))
    fold = 10 ** np.mean(gap, axis=1, where=in_window)
    return pd.Series(np.where(valid, fold, np.nan), index=measured.index)


def auc_u_error_terms(measured: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Split each compound's log10(AUCu_pred / AUCu_obs) into per-parameter contributions.

    AUCu = fu·F·Dose/CL is a product, so its log error is exactly the sum of the
    `fu`, `f` and `cl` columns. `cl` is negated: over-predicting clearance lowers AUCu.
    Vss and ka do not enter.

    Args:
        measured (pd.DataFrame): Measured PK parameter frame.
        predicted (pd.DataFrame): Predicted PK parameter frame, same index as `measured`.

    Returns:
        pd.DataFrame: log10 contributions `fu`, `f`, `cl` and their sum `auc_u`.
    """

    def log_ratio(name):
        return np.log10(predicted[name] / measured[name])

    terms = pd.DataFrame({"fu": log_ratio("fu_percent"), "f": log_ratio("f_percent"), "cl": -log_ratio("cl_ml_min_kg")})
    terms["auc_u"] = terms.sum(axis=1)
    return terms


def plausibility_flags(params: pd.DataFrame, species: str = "mouse") -> pd.DataFrame:
    """Physical-plausibility checks per compound; True marks a violation.

    Columns in HARD_CHECKS are impossible values (a defect in whatever produced them).
    The rest are flags for review:

    - `vss_high`: Vss above 100 L/kg, real for some lipophilic bases.
    - `half_life_out_of_range`: t½ outside 5 minutes to 1 week.
    - `f_above_hepatic_ceiling`: F above 100·(1 − CL/Q_h), the first-pass cap for a
      hepatically cleared compound. Renal and biliary clearance are legitimate exceptions.
      Measured F above 100% lands here too: dose-normalized F% from PO doses well above
      the IV dose inflates by CL_IV/CL_PO when clearance saturates.

    Args:
        params (pd.DataFrame): PK parameter frame (see module docstring).
        species (str): Key into HEPATIC_BLOOD_FLOW. Defaults to "mouse".

    Returns:
        pd.DataFrame: One boolean column per check, indexed like `params`.
    """
    cl, vss = params["cl_ml_min_kg"], params["vss_l_kg"]
    f, fu = params["f_percent"], params["fu_percent"]
    with np.errstate(divide="ignore", invalid="ignore"):
        half_life = np.log(2) * vss / (CL_TO_L_PER_H * cl)
    f_ceiling = 100.0 * (1.0 - cl / HEPATIC_BLOOD_FLOW[species])
    return pd.DataFrame(
        {
            "f_nonpositive": f <= 0,
            "fu_out_of_range": ~fu.between(0, 100, inclusive="right"),
            "cl_nonpositive": cl <= 0,
            "vss_below_plasma": vss < 0.04,
            "vss_high": vss > 100,
            "half_life_out_of_range": ~half_life.between(5 / 60, 7 * 24),
            "f_above_hepatic_ceiling": f > f_ceiling,
        },
        index=params.index,
    )


def _terminal_slope(t: np.ndarray, c: np.ndarray) -> tuple:
    """Best log-linear fit over the last 3+ points: (lambda_z, n points, adjusted R²), NaNs if none declines."""
    best = (np.nan, np.nan, np.nan)
    log_c = np.log(c)
    for n in range(3, len(t) + 1):
        x, y = t[-n:], log_c[-n:]
        slope, intercept = np.polyfit(x, y, 1)
        ss_tot = np.sum((y - y.mean()) ** 2)
        if slope >= 0 or ss_tot == 0:
            continue
        r2 = 1.0 - np.sum((y - (slope * x + intercept)) ** 2) / ss_tot
        adjusted = 1.0 - (1.0 - r2) * (n - 1) / (n - 2)
        if np.isnan(best[2]) or adjusted >= best[2] - LAMBDA_Z_R2_TOLERANCE:
            best = (-slope, n, adjusted)
    return best


def _nca_curve(t: np.ndarray, c: np.ndarray, blq: np.ndarray, start: str) -> dict:
    """NCA summaries for one curve; `t` is sorted and free of missing concentrations."""
    result = dict.fromkeys(NCA_COLUMNS, np.nan)
    result["n_points"], result["n_blq"] = len(t), int(blq.sum())
    quantifiable = np.flatnonzero(~blq)
    if len(quantifiable) == 0:
        return result

    # BLQ rule: zero before the first quantifiable sample, dropped when embedded or trailing
    keep = ~blq
    keep[: quantifiable[0]] = True
    c = np.where(blq, 0.0, c)
    t, c = t[keep], c[keep]
    peak = int(np.argmax(c))
    tlast, clast = t[-1], c[-1]
    result.update(cmax=c[peak], tmax=t[peak], tlast=tlast, clast=clast)
    terminal_t, terminal_c = t[peak + 1 :], c[peak + 1 :]

    # Concentration at t=0: zero for an extravascular dose, back-extrapolated C0 for an IV bolus
    if start is not None and t[0] > 0:
        c0 = 0.0
        if start == "iv":
            log_linear = len(c) > 1 and c[0] > c[1] > 0
            c0 = c[0] * (c[0] / c[1]) ** (t[0] / (t[1] - t[0])) if log_linear else c[0]
        t, c = np.insert(t, 0, 0.0), np.insert(c, 0, c0)

    # Linear-up / log-down trapezoids for AUC and its first moment
    t1, t2, c1, c2 = t[:-1], t[1:], c[:-1], c[1:]
    dt = t2 - t1
    declining = (c2 < c1) & (c2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(declining, np.log(c1 / c2), 1.0)
    auc = np.where(declining, (c1 - c2) * dt / log_ratio, dt * (c1 + c2) / 2.0)
    aumc = np.where(
        declining,
        (t1 * c1 - t2 * c2) * dt / log_ratio + (c1 - c2) * dt**2 / log_ratio**2,
        dt * (t1 * c1 + t2 * c2) / 2.0,
    )
    result["auc_last"] = auc.sum()

    # Terminal phase: samples after the peak
    lambda_z, n, r2 = _terminal_slope(terminal_t, terminal_c) if len(terminal_t) >= 3 else (np.nan,) * 3
    if np.isnan(lambda_z):
        return result
    auc_inf = result["auc_last"] + clast / lambda_z
    aumc_inf = aumc.sum() + clast * tlast / lambda_z + clast / lambda_z**2
    result.update(
        auc_inf=auc_inf,
        extrap_percent=100.0 * (clast / lambda_z) / auc_inf,
        lambda_z=lambda_z,
        lambda_z_n=n,
        lambda_z_r2=r2,
        half_life=np.log(2) / lambda_z,
        aumc_inf=aumc_inf,
        mrt=aumc_inf / auc_inf,
    )
    return result


def nca(
    curves: pd.DataFrame,
    curve: str = "curve_id",
    time: str = "time_h",
    conc: str = "conc",
    blq: str = "blq",
    route: str = "route",
) -> pd.DataFrame:
    """Non-compartmental analysis of measured concentration-time curves, one row per curve.

    Unit-agnostic: areas come back in the input's concentration × time units. Conventions
    are the Phoenix WinNonlin defaults:

    - AUC by linear-up / log-down trapezoids.
    - BLQ samples (flagged, or a non-positive concentration) count as zero before the first
      quantifiable sample and are dropped when embedded or trailing.
    - lambda_z is the log-linear fit over the last 3+ samples after Cmax with the best
      adjusted R², ties going to the longer fit. `lambda_z_r2` is that adjusted R².
    - A curve with no t=0 sample gets one: zero for an extravascular dose, and for an IV
      bolus C0 back-extrapolated log-linearly through the first two samples (the first
      sample's value when those two do not decline). `cmax` and `tmax` stay observed values.

    Summaries that cannot be computed are NaN: everything past the counts for a curve with
    no quantifiable sample, and everything derived from lambda_z when fewer than 3 samples
    follow Cmax or none of the fits declines.

    Args:
        curves (pd.DataFrame): One row per sample.
        curve (str): Column identifying the curve. Defaults to "curve_id".
        time (str): Sample time column. Defaults to "time_h".
        conc (str): Concentration column. Defaults to "conc".
        blq (str): Boolean below-quantitation column, or None for none. Defaults to "blq".
        route (str): Dosing route column, or None to start every curve at its first sample.
            Defaults to "route".

    Returns:
        pd.DataFrame: NCA_COLUMNS, indexed by `curve`.
    """
    curves = curves.dropna(subset=[time]).sort_values(time)
    rows = {}
    for curve_id, group in curves.groupby(curve, sort=True):
        c = group[conc].to_numpy(float, na_value=np.nan)
        flagged = group[blq].fillna(False).to_numpy(bool) if blq else np.zeros(len(group), dtype=bool)
        measured = flagged | ~np.isnan(c)
        below = (flagged | (np.nan_to_num(c) <= 0))[measured]
        start = None if route is None else "iv" if group[route].isin(IV_ROUTES).any() else "extravascular"
        rows[curve_id] = _nca_curve(group[time].to_numpy(float)[measured], c[measured], below, start)
    return pd.DataFrame.from_dict(rows, orient="index", columns=NCA_COLUMNS).rename_axis(curve)


def nca_parameters(
    summary: pd.DataFrame,
    arms: pd.DataFrame,
    dose: str = "dose_mg_per_kg",
    route: str = "route",
    mol_wt: str = None,
    pair_on: list = ("compound_id",),
) -> pd.DataFrame:
    """Clearance, volumes and bioavailability from `nca()` output, in the ADMET reporting units.

    - IV curves: CL = Dose / AUCinf, Vss = CL · MRT, Vz = CL / lambda_z.
    - Other routes: F = dose-normalized AUCinf over the median dose-normalized AUCinf of
      the IV curves sharing the `pair_on` values. NaN when no IV curve matches.

    Args:
        summary (pd.DataFrame): `nca()` output.
        arms (pd.DataFrame): One row per curve, indexed like `summary`, carrying the dose,
            route and `pair_on` columns (and `mol_wt` when given).
        dose (str): Dose column, mg/kg. Defaults to "dose_mg_per_kg".
        route (str): Dosing route column. Defaults to "route".
        mol_wt (str): Molecular weight column (g/mol) when concentrations are nM; None when
            they are ng/mL. Defaults to None.
        pair_on (list): Columns an IV curve must share with a curve to be its F reference.
            Defaults to ("compound_id",).

    Returns:
        pd.DataFrame: NCA_PARAM_COLUMNS, indexed like `summary`.
    """
    arms = arms.reindex(summary.index)
    to_ng_ml = arms[mol_wt].astype(float) / 1000.0 if mol_wt else 1.0
    params = pd.DataFrame(index=summary.index, columns=NCA_PARAM_COLUMNS, dtype=float)
    for name in ("cmax", "auc_last", "auc_inf"):
        unit = "ng_ml" if name == "cmax" else "ng_h_ml"
        params[f"{name}_{unit}"] = summary[name] * to_ng_ml

    # mg/kg over ng·h/mL is 1000 L/h/kg
    iv = arms[route].isin(IV_ROUTES)
    dose_normalized = params["auc_inf_ng_h_ml"] / arms[dose].astype(float)
    cl_l_h_kg = (1000.0 / dose_normalized).where(iv)
    params["cl_ml_min_kg"] = cl_l_h_kg / CL_TO_L_PER_H
    params["vss_l_kg"] = cl_l_h_kg * summary["mrt"]
    params["vz_l_kg"] = cl_l_h_kg / summary["lambda_z"]

    keys = list(pair_on)
    reference = (
        arms.loc[iv, keys]
        .assign(iv_reference=dose_normalized[iv])
        .groupby(keys, as_index=False)["iv_reference"]
        .median()
    )
    paired = arms[keys].reset_index().merge(reference, on=keys, how="left").set_index(summary.index.name or "index")
    params["f_percent"] = (100.0 * dose_normalized / paired["iv_reference"]).where(~iv)
    return params


def _detect_multi_dose_curve(
    t: np.ndarray,
    c: np.ndarray,
    blq: np.ndarray,
    min_drop_fraction: float,
    min_rebound_ratio: float,
    min_dose_interval_h: float,
    min_peak_fraction: float,
) -> dict:
    """Detect repeat-dosing rebounds on one sorted, non-missing concentration-time curve."""
    quant_idx = np.flatnonzero(~blq)
    if len(quant_idx) == 0:
        return {
            "num_doses": 0,
            "is_multi_dose": False,
            "max_rebound_ratio": np.nan,
            "first_redose_h": np.nan,
            "dose_interval_h": np.nan,
        }

    # Trim leading/trailing BLQ so only quantifiable samples and embedded BLQ troughs remain
    sl = slice(quant_idx[0], quant_idx[-1] + 1)
    t, c, blq = t[sl], np.where(blq[sl], 0.0, c[sl]), blq[sl]

    first_peak = float(c[0])
    cur_peak = float(c[0])
    cur_trough = float(c[0])
    last_quant = float(c[0])
    cur_trough_t = float(t[0])
    last_dose_t = 0.0
    dropped = False
    rebound_times = []
    max_ratio = 1.0

    for i in range(1, len(c)):
        ci, ti = float(c[i]), float(t[i])
        if blq[i]:
            # Embedded BLQ after a peak is a trough (concentration dropped below LLOQ)
            cur_trough = 0.0
            cur_trough_t = ti
            dropped = True
            continue

        if not dropped and ci >= cur_peak:
            cur_peak = ci
            if not rebound_times:
                first_peak = max(first_peak, ci)
            cur_trough = ci
            cur_trough_t = ti
            last_quant = ci
            continue

        if ci <= cur_trough:
            cur_trough = ci
            cur_trough_t = ti
            last_quant = ci
            if cur_trough <= (1.0 - min_drop_fraction) * cur_peak:
                dropped = True
            continue

        if dropped:
            if cur_trough == 0.0:
                # Rebounding from embedded BLQ: guard against LLOQ-floor jitter (e.g. 1.8 -> BLQ -> 3.0)
                # by requiring either >= min_rebound_ratio over the last quantifiable point or >= 15% of Cmax.
                blq_clear = (ci >= min_rebound_ratio * last_quant) or (ci >= max(min_peak_fraction, 0.15) * first_peak)
                ratio = np.inf if blq_clear else 1.0
            else:
                ratio = ci / cur_trough
            far_enough = (cur_trough_t - last_dose_t) >= min_dose_interval_h
            tall_enough = ci >= min_peak_fraction * first_peak
            if ratio >= min_rebound_ratio and far_enough and tall_enough:
                rebound_times.append(cur_trough_t)
                max_ratio = np.inf if not np.isfinite(ratio) else max(max_ratio, ratio)
                last_dose_t = cur_trough_t
                cur_peak = ci
                cur_trough = ci
                cur_trough_t = ti
                dropped = False
        last_quant = ci

    num_doses = 1 + len(rebound_times)
    dose_starts = [0.0] + rebound_times
    intervals = np.diff(dose_starts) if rebound_times else np.array([])
    return {
        "num_doses": num_doses,
        "is_multi_dose": num_doses > 1,
        "max_rebound_ratio": float(max_ratio),
        "first_redose_h": float(rebound_times[0]) if rebound_times else np.nan,
        "dose_interval_h": float(np.median(intervals)) if len(intervals) else np.nan,
    }


def detect_multi_dose(
    curves: pd.DataFrame,
    curve: str = "curve_id",
    time: str = "time_h",
    conc: str = "conc",
    blq: str = "blq",
    min_drop_fraction: float = 0.35,
    min_rebound_ratio: float = 2.0,
    min_dose_interval_h: float = 2.0,
    min_peak_fraction: float = 0.05,
) -> pd.DataFrame:
    """Detect multi-dose (e.g. BID/TID/QD) concentration-time curves from repeat concentration spikes.

    Scans each curve chronologically for a new dose signature: concentration declines by at least
    ``min_drop_fraction`` from the active peak to a trough (or embedded BLQ), then rebounds by at
    least ``min_rebound_ratio`` to a peak >= ``min_peak_fraction`` of the first dose's peak, at
    least ``min_dose_interval_h`` after the previous dose start. The time and height guards filter
    out early absorption wiggles and late-time LLOQ noise.

    Args:
        curves (pd.DataFrame): One row per sample, same layout as :func:`nca`.
        curve (str): Column identifying the curve. Defaults to "curve_id".
        time (str): Sample time column (hours). Defaults to "time_h".
        conc (str): Concentration column. Defaults to "conc".
        blq (str): Boolean below-quantitation column, or None for none. Defaults to "blq".
        min_drop_fraction (float): Minimum fractional drop from peak before a trough counts.
            Defaults to 0.35 (concentration dropped >= 35%).
        min_rebound_ratio (float): Minimum peak/trough jump to call a redose. Defaults to 2.0.
        min_dose_interval_h (float): Minimum hours between dose starts. Defaults to 2.0.
        min_peak_fraction (float): Minimum rebound peak as a fraction of the first dose's peak,
            filtering LLOQ-floor tail noise. Defaults to 0.05.

    Returns:
        pd.DataFrame: MULTI_DOSE_COLUMNS (``num_doses``, ``is_multi_dose``, ``max_rebound_ratio``,
        ``first_redose_h``, ``dose_interval_h``), indexed by ``curve``.
    """
    curves = curves.dropna(subset=[time]).sort_values(time)
    rows = {}
    for curve_id, group in curves.groupby(curve, sort=True):
        c = group[conc].to_numpy(float, na_value=np.nan)
        flagged = (
            group[blq].fillna(False).to_numpy(bool)
            if blq and blq in group.columns
            else np.zeros(len(group), dtype=bool)
        )
        measured = flagged | ~np.isnan(c)
        below = (flagged | (np.nan_to_num(c) <= 0))[measured]
        rows[curve_id] = _detect_multi_dose_curve(
            group[time].to_numpy(float)[measured],
            c[measured],
            below,
            min_drop_fraction=min_drop_fraction,
            min_rebound_ratio=min_rebound_ratio,
            min_dose_interval_h=min_dose_interval_h,
            min_peak_fraction=min_peak_fraction,
        )
    out = pd.DataFrame.from_dict(rows, orient="index", columns=MULTI_DOSE_COLUMNS).rename_axis(curve)
    out["num_doses"] = out["num_doses"].astype(int)
    out["is_multi_dose"] = out["is_multi_dose"].astype(bool)
    return out


def pk_curve_quality(
    curves: pd.DataFrame,
    curve: str = "curve_id",
    time: str = "time_h",
    conc: str = "conc",
    blq: str = "blq",
    route: str = "route",
    min_quant_points: int = 4,
    max_extrap_percent: float = 30.0,
    min_terminal_r2: float = 0.85,
) -> pd.DataFrame:
    """Compute per-curve PK data quality flags and a continuous ``0.0`` to ``1.0`` ``quality_score``.

    Combines :func:`detect_multi_dose` and :func:`nca` diagnostics so early PK pipelines can
    filter or sample-weight curves without hardcoding categorical tiers:

    - Hard disqualifiers (``quality_score = 0.0``): no quantifiable samples (``num_doses == 0``)
      or repeat-dosing rebounds (``is_multi_dose``) when single-dose PK is expected.
    - Soft penalties (subtracted smoothly from ``1.0``): sparse curve (``n_quant < min_quant_points``),
      missing terminal fit (``lambda_z`` is NaN), high extrapolated AUC (``extrap_percent > max_extrap_percent``),
      and poor terminal log-linear fit (``lambda_z_r2 < min_terminal_r2``).

    Args:
        curves (pd.DataFrame): One row per sample, same layout as :func:`nca`.
        curve (str): Column identifying the curve. Defaults to "curve_id".
        time (str): Sample time column (hours). Defaults to "time_h".
        conc (str): Concentration column. Defaults to "conc".
        blq (str): Boolean below-quantitation column, or None for none. Defaults to "blq".
        route (str): Dosing route column, or None. Defaults to "route".
        min_quant_points (int): Minimum quantifiable points before flagging ``sparse_curve``. Defaults to 4.
        max_extrap_percent (float): Extrapolated AUC % threshold for ``high_extrap``. Defaults to 30.0.
        min_terminal_r2 (float): Adjusted R² threshold for ``poor_terminal_r2``. Defaults to 0.85.

    Returns:
        pd.DataFrame: CURVE_QUALITY_COLUMNS indexed by ``curve``.
    """
    md = detect_multi_dose(curves, curve=curve, time=time, conc=conc, blq=blq)
    nca_df = nca(curves, curve=curve, time=time, conc=conc, blq=blq, route=route)
    n_quant = (nca_df["n_points"] - nca_df["n_blq"]).astype(int)
    sparse = n_quant < min_quant_points
    no_term = nca_df["lambda_z"].isna()
    high_extrap = (nca_df["extrap_percent"] > max_extrap_percent).fillna(False)
    poor_r2 = (nca_df["lambda_z_r2"] < min_terminal_r2).fillna(False)

    # Smooth 0.0 - 1.0 quality score (0.0 for unusable or multi-dose curves)
    extrap_pen = np.where(
        high_extrap,
        0.25 * np.clip((nca_df["extrap_percent"].fillna(0.0) - max_extrap_percent) / 40.0, 0.0, 1.0),
        0.0,
    )
    r2_pen = np.where(
        poor_r2,
        0.25 * np.clip((min_terminal_r2 - nca_df["lambda_z_r2"].fillna(min_terminal_r2)) / 0.35, 0.0, 1.0),
        0.0,
    )
    score = 1.0 - np.where(sparse, 0.35, 0.0) - np.where(no_term, 0.30, 0.0) - extrap_pen - r2_pen
    hard_bad = (md["num_doses"] == 0) | md["is_multi_dose"]
    score = np.where(hard_bad, 0.0, np.clip(score, 0.0, 1.0))

    return pd.DataFrame(
        {
            "num_doses": md["num_doses"].astype(int),
            "is_multi_dose": md["is_multi_dose"].astype(bool),
            "n_quant": n_quant,
            "sparse_curve": sparse.astype(bool),
            "no_terminal_fit": no_term.astype(bool),
            "high_extrap": high_extrap.astype(bool),
            "poor_terminal_r2": poor_r2.astype(bool),
            "quality_score": score.astype(float),
        },
        index=md.index,
    )


def pk_summary_quality(
    df: pd.DataFrame,
    species: str = "mouse",
    group_col: str = None,
    target_col: str = None,
    target_is_log: bool = False,
    max_log10_spread: float = 0.5,
) -> pd.DataFrame:
    """Compute row-level PK summary quality flags and a continuous ``0.0`` to ``1.0`` ``quality_score``.

    Gracefully adapts to whichever canonical PK columns are present in ``df``
    (``cl_ml_min_kg``, ``vss_l_kg``, ``f_percent``, ``fu_percent``, ``cmax``, ``auc``,
    ``tmax``, ``half_life``), and optionally flags compounds whose replicate measurements
    disagree by more than ``10 ** max_log10_spread`` (default 3.16x) when ``group_col``
    and ``target_col`` are supplied.

    Scoring:
    - Hard physical violations (non-positive CL/F/exposure, Vss < 0.04 L/kg, fu outside (0, 100])
      force ``quality_score = 0.0``.
    - Soft flags subtract smoothly from ``1.0``: ``f_over_100`` (-0.45 to -0.70),
      ``f_above_hepatic_ceiling`` (-0.15), ``extreme_vss_or_thalf`` (-0.25), and
      ``high_replicate_spread`` (-0.20 to -0.35).

    Args:
        df (pd.DataFrame): One row per compound or measurement.
        species (str): Key into ``HEPATIC_BLOOD_FLOW`` for the hepatic first-pass ceiling.
            Defaults to "mouse".
        group_col (str, optional): Compound ID column for replicate-spread detection.
        target_col (str, optional): Target column to measure replicate spread on.
        target_is_log (bool): Whether ``target_col`` is already on a log10 scale. Defaults to False.
        max_log10_spread (float): Max replicate log10 range before flagging ``high_replicate_spread``.
            Defaults to 0.5 (~3.16-fold).

    Returns:
        pd.DataFrame: SUMMARY_QUALITY_COLUMNS indexed like ``df``.
    """
    idx = df.index
    hard = pd.Series(False, index=idx, dtype=bool)
    f_over_100 = pd.Series(False, index=idx, dtype=bool)
    f_above_ceil = pd.Series(False, index=idx, dtype=bool)
    extreme = pd.Series(False, index=idx, dtype=bool)
    rep_spread = pd.Series(False, index=idx, dtype=bool)
    f_pen = np.zeros(len(df), dtype=float)
    rep_pen = np.zeros(len(df), dtype=float)

    if "cl_ml_min_kg" in df.columns:
        cl = pd.to_numeric(df["cl_ml_min_kg"], errors="coerce")
        hard |= cl.notna() & (cl <= 0)
    else:
        cl = None

    if "vss_l_kg" in df.columns:
        vss = pd.to_numeric(df["vss_l_kg"], errors="coerce")
        hard |= vss.notna() & (vss < 0.04)
        extreme |= vss.notna() & (vss > 100.0)
    else:
        vss = None

    if "f_percent" in df.columns:
        f_val = pd.to_numeric(df["f_percent"], errors="coerce")
        hard |= f_val.notna() & (f_val <= 0)
        f_over_100 = f_val.notna() & (f_val > 100.0)
        f_pen = np.where(f_over_100, 0.45 + 0.25 * np.clip((f_val.fillna(100.0) - 100.0) / 100.0, 0.0, 1.0), 0.0)
        if cl is not None and species in HEPATIC_BLOOD_FLOW:
            ceiling = 100.0 * (1.0 - cl / HEPATIC_BLOOD_FLOW[species])
            f_above_ceil = f_val.notna() & cl.notna() & (f_val > ceiling)

    if "fu_percent" in df.columns:
        fu = pd.to_numeric(df["fu_percent"], errors="coerce")
        hard |= fu.notna() & ~fu.between(0, 100, inclusive="right")

    for pos_col in ("cmax", "auc", "tmax", "half_life"):
        if pos_col in df.columns:
            v = pd.to_numeric(df[pos_col], errors="coerce")
            hard |= v.notna() & (v <= 0)

    if "half_life" in df.columns:
        th = pd.to_numeric(df["half_life"], errors="coerce")
        extreme |= th.notna() & ~th.between(5 / 60, 7 * 24)
    elif cl is not None and vss is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.log(2.0) * vss / (CL_TO_L_PER_H * cl)
        extreme |= th.notna() & ~th.between(5 / 60, 7 * 24)

    if group_col and target_col and group_col in df.columns and target_col in df.columns:
        vals = pd.to_numeric(df[target_col], errors="coerce")
        if not target_is_log:
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = np.where(vals > 0, np.log10(vals), np.nan)
            vals = pd.Series(vals, index=idx, dtype=float)
        spread = vals.groupby(df[group_col]).transform(
            lambda s: float(s.max() - s.min()) if s.notna().sum() > 1 else 0.0
        )
        rep_spread = spread > max_log10_spread
        rep_pen = np.where(
            rep_spread, 0.20 + 0.15 * np.clip((spread.fillna(0.0) - max_log10_spread) / 0.5, 0.0, 1.0), 0.0
        )

    score = 1.0 - f_pen - np.where(f_above_ceil & ~f_over_100, 0.15, 0.0) - np.where(extreme, 0.25, 0.0) - rep_pen
    score = np.where(hard, 0.0, np.clip(score, 0.0, 1.0))

    return pd.DataFrame(
        {
            "hard_violation": hard.astype(bool),
            "f_over_100": f_over_100.astype(bool),
            "f_above_hepatic_ceiling": f_above_ceil.astype(bool),
            "extreme_vss_or_thalf": extreme.astype(bool),
            "high_replicate_spread": rep_spread.astype(bool),
            "quality_score": score.astype(float),
        },
        index=idx,
    )


def eccs_class(
    df: pd.DataFrame,
    mw_col: str = "mw",
    papp_col: str = "caco2_pappab",
    pka_acid_col: str = "pka_a1",
    pka_base_col: str = "pka_b1",
    papp_threshold: float = 5.0,
    mw_threshold: float = 400.0,
    ph: float = 7.4,
) -> pd.DataFrame:
    """Classify compounds by the Extended Clearance Classification System (ECCS; Varma et al. 2015).

    Uses three properties already available in early discovery (molecular weight, membrane
    permeability, and strongest acidic/basic pKa at physiological pH 7.4) to flag which
    organ/mechanism dominates drug clearance:

    - **Class 1A** (acid/zwitterion, high perm, MW <= 400): hepatic metabolism.
    - **Class 1B** (acid/zwitterion, high perm, MW > 400): hepatic uptake transporters (OATP).
    - **Class 2**  (neutral/base, high perm): hepatic metabolism (highest PK/PBPK predictability
      in Bassani et al. 2026).
    - **Class 3A** (acid/zwitterion, low perm, MW <= 400): renal (kidney) clearance.
    - **Class 3B** (acid/zwitterion, low perm, MW > 400): hepatic uptake or renal clearance.
    - **Class 4**  (neutral/base, low perm): renal (kidney) clearance.

    Missing ``pka_acid_col`` / ``pka_base_col`` values are treated as non-ionizable for that group.
    Rows missing ``mw_col`` or ``papp_col`` return ``None`` for ``eccs_class`` and ``False`` for
    ``hepatic_metabolism_dominated``.

    Args:
        df (pd.DataFrame): One row per compound.
        mw_col (str): Molecular weight column (Da / g/mol). Defaults to "mw".
        papp_col (str): Permeability column (1e-6 cm/s, e.g. Caco-2 Papp A->B). Defaults to "caco2_pappab".
        pka_acid_col (str): Strongest acidic pKa column. Defaults to "pka_a1".
        pka_base_col (str): Strongest basic pKa column. Defaults to "pka_b1".
        papp_threshold (float): High vs low permeability cutoff (1e-6 cm/s). Defaults to 5.0.
        mw_threshold (float): Low vs high MW cutoff for acids/zwitterions (Da). Defaults to 400.0.
        ph (float): Physiological pH for ionization state. Defaults to 7.4.

    Returns:
        pd.DataFrame: ECCS_COLUMNS (``ionization_state``, ``eccs_class``, ``primary_clearance``,
        ``hepatic_metabolism_dominated``), indexed like ``df``.
    """
    idx = df.index
    mw = pd.to_numeric(df[mw_col], errors="coerce") if mw_col in df.columns else pd.Series(np.nan, index=idx)
    papp = pd.to_numeric(df[papp_col], errors="coerce") if papp_col in df.columns else pd.Series(np.nan, index=idx)
    pka_a = (
        pd.to_numeric(df[pka_acid_col], errors="coerce") if pka_acid_col in df.columns else pd.Series(np.nan, index=idx)
    )
    pka_b = (
        pd.to_numeric(df[pka_base_col], errors="coerce") if pka_base_col in df.columns else pd.Series(np.nan, index=idx)
    )

    is_acidic = pka_a.notna() & (pka_a < ph)
    is_basic = pka_b.notna() & (pka_b > ph)
    ionization = np.select(
        [is_acidic & is_basic, is_acidic, is_basic],
        ["zwitterion", "acid", "base"],
        default="neutral",
    )

    acid_or_zwit = is_acidic
    valid = mw.notna() & papp.notna()
    high_perm = papp >= papp_threshold
    low_mw = mw <= mw_threshold

    cls = np.select(
        [
            valid & acid_or_zwit & high_perm & low_mw,
            valid & acid_or_zwit & high_perm & ~low_mw,
            valid & ~acid_or_zwit & high_perm,
            valid & acid_or_zwit & ~high_perm & low_mw,
            valid & acid_or_zwit & ~high_perm & ~low_mw,
            valid & ~acid_or_zwit & ~high_perm,
        ],
        ["1A", "1B", "2", "3A", "3B", "4"],
        default=None,
    )
    clearance_map = {
        "1A": "metabolism",
        "1B": "hepatic_uptake",
        "2": "metabolism",
        "3A": "renal",
        "3B": "hepatic_uptake_or_renal",
        "4": "renal",
    }
    cls_s = pd.Series(cls, index=idx, dtype=object)
    return pd.DataFrame(
        {
            "ionization_state": pd.Series(ionization, index=idx, dtype=object),
            "eccs_class": cls_s,
            "primary_clearance": cls_s.map(clearance_map),
            "hepatic_metabolism_dominated": cls_s.isin(["1A", "2"]).astype(bool),
        },
        index=idx,
    )
