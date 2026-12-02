"""Bateman PK data quality: check whether oral PK summary rows fit the one-compartment Bateman model.

Tests each oral summary row against the mathematical invariants of the Bateman equation,

    C(t) = (F * D / V) * (ka / (ka - ke)) * (exp(-ke * t) - exp(-ka * t))

gracefully adapting to whichever PK columns are present:

1. **Hard bounds** — non-positive Cmax, AUC, Tmax, t1/2, Dose, F, CL, Vss below plasma, or AUClast > AUCinf.
2. **Hard Bateman shape bound (needs only Cmax, Tmax, AUCinf)** — in any 1-compartment Bateman curve,
   ``Cmax * Tmax / AUCinf = (lambda_z * Tmax) * exp(-lambda_z * Tmax) <= 1/e (~0.368)``.
3. **Dimensionless Bateman shape invariant (needs Cmax, Tmax, AUCinf, t1/2; independent of F, V, Dose, ka)** —
   ``shape_ratio = Cmax / (AUCinf * lambda_z * exp(-lambda_z * Tmax))`` equals 1.0 identically for both
   normal (``ka > ke``) and flip-flop (``ka < ke``) kinetics. Ratios well above 1 point to multi-compartment
   distribution or unit mismatches; ratios well below 1 point to prolonged/solubility-limited absorption
   or missed Cmax sampling.
4. **Implied ka & optional fixed-ka forward checks** — inverts ``Tmax = ln(ka / ke) / (ka - ke)`` per row
   to obtain the exact implied absorption rate ``ka`` (identifying flip-flop ``ke * Tmax > 1`` and
   implausible absorption rates), and optionally scores forward residuals under a fixed assumed ``ka``.
5. **Mass balance & IV-vs-PO rate consistency (when F, Dose, CL, and optionally Vss are present or
   paired from IV arms)** — compares ``AUCinf`` against ``F * Dose / CL`` and PO ``t1/2`` against
   effective 1-compartment ``ln(2) / (CL / Vss)``.

Customer-specific column mappings and unit definitions can be passed directly or loaded from a named
Workbench ``ParameterStore`` entry (e.g. ``param_key="/harmony/data_quality/bateman_pk"``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from workbench.utils.pk_utils import CL_TO_L_PER_H, DEFAULT_KA, HEPATIC_BLOOD_FLOW, bateman_concentration, bateman_tmax

log = logging.getLogger("workbench")

# Hard maximum of u * exp(-u) = 1/e for any 1-compartment Bateman curve
BATEMAN_MAX_PEAK_AREA = 1.0 / np.e

# Common unit-error ratios (10x, 60x min/h, 100x, 1000x) detected in shape_ratio or auc_ratio
_UNIT_FACTORS = (10.0, 60.0, 100.0, 1000.0)
_SHAPE_HIGH_UNIT_FACTORS = (100.0, 1000.0)  # 2-comp PK can reach 5-80x; only 100x/1000x on high side is a unit error
_UNIT_LOG10_TOL = 0.14  # within ~1.38x of an exact unit-conversion factor

# Severity order matching pandas_utils.SEVERITY_ORDER
_SEVERITY_ORDER = {"warn": 0, "info": 1, "ok": 2}

# Priority order of per-row Bateman diagnostic categories (most severe first)
BATEMAN_CATEGORIES = (
    "hard_bound",
    "unit_mismatch",
    "impossible_shape",
    "mass_balance_mismatch",
    "multi_compartment",
    "prolonged_abs",
    "flip_flop",
    "ok",
    "insufficient_data",
)

# Unit conversion factors to internal canonical units:
# conc -> mg/L (note: 1 ng/mL = 1e-3 mg/L, 1 ug/mL = 1 mg/L), time -> h,
# dose -> mg/kg, cl -> L/h/kg, volume -> L/kg, f -> fraction [0, 1]
_CONC_TO_MG_PER_L = {"mg/l": 1.0, "ug/ml": 1.0, "µg/ml": 1.0, "ng/ml": 1e-3, "ug/l": 1e-3, "µg/l": 1e-3}
_TIME_TO_H = {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "min": 1.0 / 60.0, "mins": 1.0 / 60.0}
_DOSE_TO_MG_PER_KG = {"mg/kg": 1.0, "ug/kg": 1e-3, "µg/kg": 1e-3, "g/kg": 1e3}
_CL_TO_L_PER_H_KG = {"ml/min/kg": CL_TO_L_PER_H, "l/h/kg": 1.0, "l/hr/kg": 1.0}
_VOL_TO_L_PER_KG = {"l/kg": 1.0, "ml/kg": 1e-3}
_F_TO_FRACTION = {"percent": 0.01, "%": 0.01, "fraction": 1.0}

# Canonical defaults matching workbench.utils.pk_utils
DEFAULT_BATEMAN_CONFIG: Dict[str, Any] = {
    "columns": {
        "cmax": "cmax_ng_ml",
        "tmax": "tmax",
        "auc_inf": "auc_inf_ng_h_ml",
        "auc_last": "auc_last_ng_h_ml",
        "half_life": "half_life",
        "tlast": "tlast",
        "dose": "dose_mg_per_kg",
        "f_percent": "f_percent",
        "cl": "cl_ml_min_kg",
        "vss": "vss_l_kg",
        "vd": "vz_l_kg",
        "route": "route",
        "species": "species",
    },
    "units": {
        "conc": "ng/mL",
        "time": "h",
        "dose": "mg/kg",
        "cl": "mL/min/kg",
        "volume": "L/kg",
        "f": "percent",
    },
    "key": None,
    "compound_key": None,
    "oral_routes": ["PO"],
    "iv_routes": ["IV"],
    "species": "mouse",
    "ka": "infer",
    "assumed_ka": DEFAULT_KA,
    "ka_bounds": [0.05, 20.0],
    "shape_tol": 1.75,
    "auc_tol": 1.5,
    "f_warn_pct": 200.0,
}

# Fallback aliases auto-detected when a default canonical column name is absent
_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "cmax": ("cmax_ng_ml", "cmax", "udm_asy_res_cmax_ng_per_ml"),
    "tmax": ("tmax", "tmax_h", "tmax_hr", "udm_asy_res_tmax_hr"),
    "auc_inf": ("auc_inf_ng_h_ml", "auc_inf", "aucinf", "udm_asy_res_aucinf_ng_h_per_ml"),
    "auc_last": ("auc_last_ng_h_ml", "auc_last", "auclast", "udm_asy_res_auclast_ng_h_per_ml"),
    "half_life": ("half_life", "t_half", "t12", "half_life_hr", "udm_asy_res_half_life_hr"),
    "tlast": ("tlast", "tlast_hr", "udm_asy_res_tlast_hr"),
    "dose": ("dose_mg_per_kg", "dose", "udm_asy_cnd_dose_mg_per_kg"),
    "f_percent": ("f_percent", "f", "bioavailability", "udm_asy_res_f_percent"),
    "cl": ("cl_ml_min_kg", "cl", "udm_asy_res_cl_ml_per_min_per_kg"),
    "vss": ("vss_l_kg", "vss", "udm_asy_res_vss_l_per_kg"),
    "vd": ("vz_l_kg", "vd_l_kg", "vd", "udm_asy_res_vd_l_per_kg"),
    "route": ("route", "udm_asy_cnd_route"),
    "species": ("species", "udm_asy_cnd_species"),
}


def load_bateman_config(param_key: str) -> Dict[str, Any]:
    """Load a named Bateman column/unit/assumption config dict from Workbench ParameterStore.

    Args:
        param_key (str): ParameterStore key, e.g. ``"/harmony/data_quality/bateman_pk"``.

    Returns:
        Dict[str, Any]: Merged configuration over ``DEFAULT_BATEMAN_CONFIG``.

    Raises:
        KeyError: If the parameter is not found in ParameterStore.
        TypeError: If the stored parameter is not a JSON object / dict.
    """
    from workbench.api import ParameterStore

    stored = ParameterStore().get(param_key)
    if stored is None:
        raise KeyError(f"Bateman config parameter '{param_key}' not found in ParameterStore")
    if not isinstance(stored, dict):
        raise TypeError(f"Parameter '{param_key}' must be a dict, got {type(stored).__name__}")
    return _merge_config(DEFAULT_BATEMAN_CONFIG, stored)


def _merge_config(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Shallow-merge top-level config with nested merge for `columns` and `units`."""
    merged = {
        **base,
        "columns": dict(base.get("columns", {})),
        "units": dict(base.get("units", {})),
    }
    if not override:
        return merged
    for k, v in override.items():
        if k in ("columns", "units") and isinstance(v, dict):
            merged[k].update(v)
        elif v is not None:
            merged[k] = v
    return merged


def solve_implied_ka(ke: Union[float, np.ndarray], tmax: Union[float, np.ndarray]) -> np.ndarray:
    """Invert ``tmax = ln(ka / ke) / (ka - ke)`` for the unique positive absorption rate ``ka``.

    Solves the strictly monotonic dimensionless equation ``ln(r) / (r - 1) = ke * tmax`` for
    ``r = ka / ke > 0`` via vectorized log-space bisection (machine precision, no complex-branch
    edge cases). Returns ``NaN`` where ``ke <= 0`` or ``tmax <= 0``.

    Args:
        ke (float or array-like): Elimination rate constant (1/h).
        tmax (float or array-like): Time to peak concentration (h).

    Returns:
        np.ndarray: Implied absorption rate constant ``ka`` (1/h), matching broadcast shape.
    """
    ke_arr, tmax_arr = np.broadcast_arrays(np.asarray(ke, dtype=float), np.asarray(tmax, dtype=float))
    shape = ke_arr.shape
    ke_flat = ke_arr.ravel()
    u = ke_flat * tmax_arr.ravel()
    valid = np.isfinite(u) & (ke_flat > 0) & (u > 0)

    r_out = np.full(len(u), np.nan, dtype=float)
    if not valid.any():
        return r_out.reshape(shape)[()]

    uv = u[valid]
    rv = np.ones_like(uv)

    # Normal kinetics (u < 1 => r > 1): g(r) = ln(r) / (r - 1) decreases strictly from 1 to 0
    hi_mask = uv < 1.0 - 1e-8
    if hi_mask.any():
        u_hi = uv[hi_mask]
        lo = np.zeros_like(u_hi)  # log(r) = 0 => r = 1
        hi = np.full_like(u_hi, 2.0)
        for _ in range(30):
            r_hi = np.exp(hi)
            g_hi = hi / (r_hi - 1.0)
            need_more = g_hi > u_hi
            if not need_more.any():
                break
            hi = np.where(need_more, hi * 2.0, hi)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            g_mid = mid / np.expm1(mid)
            lo = np.where(g_mid > u_hi, mid, lo)
            hi = np.where(g_mid <= u_hi, mid, hi)
        rv[hi_mask] = np.exp(0.5 * (lo + hi))

    # Flip-flop kinetics (u > 1 => 0 < r < 1): g(r) = (-log_r) / (1 - exp(log_r)) increases as log_r -> -inf
    lo_mask = uv > 1.0 + 1e-8
    if lo_mask.any():
        u_lo = uv[lo_mask]
        hi = np.zeros_like(u_lo)  # log(r) = 0 => r = 1
        lo = np.full_like(u_lo, -2.0)
        for _ in range(30):
            g_lo = -lo / (1.0 - np.exp(lo))
            need_more = g_lo < u_lo
            if not need_more.any():
                break
            lo = np.where(need_more, lo * 2.0, lo)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            g_mid = -mid / (-np.expm1(mid))
            lo = np.where(g_mid > u_lo, mid, lo)
            hi = np.where(g_mid <= u_lo, mid, hi)
        rv[lo_mask] = np.exp(0.5 * (lo + hi))

    r_out[valid] = rv
    return (r_out * ke_flat).reshape(shape)[()]


def _is_unit_factor(
    ratio: np.ndarray,
    high_factors: Sequence[float] = _UNIT_FACTORS,
    low_factors: Sequence[float] = _UNIT_FACTORS,
) -> np.ndarray:
    """True when `ratio` sits tightly around a common unit factor (10x, 60x, 100x, 1000x or reciprocal)."""
    valid = np.isfinite(ratio) & (ratio > 0)
    hit = np.zeros(len(ratio), dtype=bool)
    if not valid.any():
        return hit
    log_r = np.log10(np.where(valid, ratio, 1.0))
    for factor in high_factors:
        hit |= valid & (np.abs(log_r - np.log10(factor)) <= _UNIT_LOG10_TOL)
    for factor in low_factors:
        hit |= valid & (np.abs(log_r + np.log10(factor)) <= _UNIT_LOG10_TOL)
    return hit


@dataclass
class BatemanQuality:
    """Output of :func:`bateman_quality`: dataset-level Bateman consistency findings and per-row diagnostics.

    Attributes:
        findings (pd.DataFrame): One row per finding in ``DataQuality`` schema
            (``check``, ``column``, ``severity``, ``count``, ``value``, ``detail``), worst first.
        rows (pd.DataFrame): Per-row Bateman metrics and triage category for every oral row.
        key_cols (List[str]): Row identifier column(s).
        n_rows (int): Total oral rows inspected.
        n_evaluated (int): Rows with enough columns to test at least one Bateman invariant.
        n_ok (int): Evaluated rows classified as ``ok``.
        ka_mode (str): ``"infer"``, ``"assume"``, or ``"both"``.
        assumed_ka (Optional[float]): Fixed absorption rate (1/h) when forward checks were evaluated.
        shape_tol (float): Fold tolerance around ``shape_ratio == 1.0``.
        auc_tol (float): Fold tolerance around ``auc_ratio == 1.0``.
        iv_paired (bool): Whether IV ``CL``/``Vss`` were paired from IV rows in the same frame.
        column_map (Dict[str, Optional[str]]): Resolved canonical-to-DataFrame column mapping.
    """

    findings: pd.DataFrame
    rows: pd.DataFrame
    key_cols: List[str]
    n_rows: int
    n_evaluated: int
    n_ok: int
    ka_mode: str = "infer"
    assumed_ka: Optional[float] = None
    shape_tol: float = 1.75
    auc_tol: float = 1.5
    iv_paired: bool = False
    column_map: Dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def fit_rate(self) -> float:
        """Fraction of evaluated rows consistent with a 1-compartment Bateman curve."""
        return float(self.n_ok / self.n_evaluated) if self.n_evaluated else float("nan")

    @property
    def flagged(self) -> pd.DataFrame:
        """Rows flagged with a Bateman inconsistency (excluding ``ok`` and ``insufficient_data``)."""
        if self.rows.empty:
            return self.rows
        return self.rows[~self.rows["category"].isin(("ok", "insufficient_data"))].reset_index(drop=True)

    @property
    def has_warnings(self) -> bool:
        """Whether any finding carries ``warn`` severity."""
        return bool(not self.findings.empty and (self.findings["severity"] == "warn").any())

    @property
    def median_shape_ratio(self) -> float:
        """Median dimensionless Bateman shape ratio ``Cmax / (AUCinf * lambda_z * exp(-lambda_z * Tmax))``."""
        if self.rows.empty or "shape_ratio" not in self.rows.columns:
            return float("nan")
        vals = self.rows["shape_ratio"].dropna()
        return float(vals.median()) if len(vals) else float("nan")

    @property
    def verdict(self) -> str:
        """Short one-line headline summarizing Bateman consistency."""
        if not self.n_evaluated:
            return "insufficient PK columns to test Bateman consistency"
        pct = 100.0 * self.fit_rate
        n_bad = len(self.flagged)
        if n_bad == 0:
            return f"all {self.n_evaluated:,} evaluated rows fit 1-compartment Bateman"
        counts = self.rows["category"].value_counts()
        top_cat = next((c for c in BATEMAN_CATEGORIES if c not in ("ok", "insufficient_data") and counts.get(c, 0)), "")
        label = top_cat.replace("_", " ")
        return f"{pct:.0f}% fit Bateman ({n_bad:,} of {self.n_evaluated:,} flagged; top: {label})"

    def summary_text(self) -> str:
        """Plain-English paragraph explaining how well rows fit the Bateman model and why rows fail."""
        if not self.n_evaluated:
            return (
                f"Inspected {self.n_rows:,} rows, but none carried enough positive PK summary columns "
                "(e.g. Cmax, Tmax, AUCinf, t1/2) to evaluate Bateman consistency."
            )
        counts = self.rows["category"].value_counts()
        parts = [
            f"Of {self.n_evaluated:,} evaluated oral rows (out of {self.n_rows:,}), {self.n_ok:,} "
            f"({100 * self.fit_rate:.1f}%) are consistent with a 1-compartment Bateman profile "
            f"(shape ratio within {self.shape_tol:g}x of 1.0"
            + (f", mass balance within {self.auc_tol:g}x" if self.rows["auc_ratio"].notna().any() else "")
            + ")."
        ]
        if np.isfinite(self.median_shape_ratio):
            parts.append(f"Median dimensionless shape ratio is {self.median_shape_ratio:.2f} (1.0 is exact Bateman).")
        if self.ka_mode == "infer":
            imp = self.rows["implied_ka"].dropna()
            if len(imp):
                parts.append(
                    f"Implied absorption rate ka has median {imp.median():.2g} /h "
                    f"(IQR {imp.quantile(0.25):.2g}–{imp.quantile(0.75):.2g})."
                )
        elif self.assumed_ka is not None:
            parts.append(f"Forward predictions were also checked at fixed assumed ka = {self.assumed_ka:g} /h.")
        breakdown = [
            f"{int(counts[c]):,} {c.replace('_', ' ')}"
            for c in BATEMAN_CATEGORIES
            if c not in ("ok", "insufficient_data") and counts.get(c, 0) > 0
        ]
        if breakdown:
            parts.append("Flagged breakdown: " + ", ".join(breakdown) + ".")
        return " ".join(parts)


def _resolve_columns(df: pd.DataFrame, configured: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    """Resolve canonical PK names to actual columns in `df`, checking aliases when defaults are absent."""
    resolved: Dict[str, Optional[str]] = {}
    cols_set = set(df.columns)
    for canon, col in configured.items():
        if col and col in cols_set:
            resolved[canon] = col
            continue
        # Only fall back to aliases if the caller didn't specify a non-default explicit column name
        default_col = DEFAULT_BATEMAN_CONFIG["columns"].get(canon)
        if col == default_col or col is None:
            resolved[canon] = next((a for a in _COLUMN_ALIASES.get(canon, ()) if a in cols_set), None)
        else:
            resolved[canon] = None
    return resolved


def _num_col(df: pd.DataFrame, col: Optional[str]) -> np.ndarray:
    """Extract a numeric float array (NaNs where missing or column absent)."""
    if not col or col not in df.columns:
        return np.full(len(df), np.nan, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _lookup_factor(table: Dict[str, float], unit: str, label: str) -> float:
    key = str(unit).strip().lower()
    if key not in table:
        raise ValueError(f"Unsupported {label} unit '{unit}'; expected one of {sorted(table)}")
    return table[key]


def bateman_quality(
    df: pd.DataFrame,
    key: Union[str, List[str], None] = None,
    compound_key: Union[str, List[str], None] = None,
    columns: Optional[Dict[str, str]] = None,
    units: Optional[Dict[str, str]] = None,
    ka: Union[str, float, None] = None,
    assumed_ka: Optional[float] = None,
    ka_bounds: Optional[Tuple[float, float]] = None,
    shape_tol: Optional[float] = None,
    auc_tol: Optional[float] = None,
    f_warn_pct: Optional[float] = None,
    species: Optional[str] = None,
    oral_routes: Optional[Sequence[str]] = None,
    iv_routes: Optional[Sequence[str]] = None,
    pair_iv: bool = True,
    param_key: Optional[str] = None,
) -> BatemanQuality:
    """Check whether oral PK summary rows fit the one-compartment Bateman equation.

    Evaluates each oral row for hard parameter bounds, the parameter-free Bateman shape bound
    (``Cmax * Tmax / AUCinf <= 1/e``), the dimensionless Bateman shape invariant
    (``Cmax / (AUCinf * lambda_z * exp(-lambda_z * Tmax)) == 1``), implied absorption rate
    ``ka`` (flip-flop and physiological range), optional fixed-``ka`` forward residuals, and
    (when ``CL``/``Vss``/``F``/``Dose`` are present or paired from IV rows) mass balance and
    IV-vs-PO half-life agreement.

    Args:
        df (pd.DataFrame): Input PK summary DataFrame (oral rows, or mixed IV + PO rows).
        key (Union[str, List[str], None]): Row identifier column(s). Defaults to config or index.
        compound_key (Union[str, List[str], None]): Compound column(s) used to pair IV ``CL``/``Vss``
            onto PO rows when both routes appear in ``df``.
        columns (Optional[Dict[str, str]]): Mapping from canonical names (``cmax``, ``tmax``,
            ``auc_inf``, ``auc_last``, ``half_life``, ``tlast``, ``dose``, ``f_percent``, ``cl``,
            ``vss``, ``vd``, ``route``, ``species``) to columns in ``df``.
        units (Optional[Dict[str, str]]): Unit overrides (``conc``, ``time``, ``dose``, ``cl``,
            ``volume``, ``f``).
        ka (Union[str, float, None]): Absorption-rate mode:
            - ``"infer"`` (default): solve implied ``ka`` per row from ``(ke, Tmax)``.
            - ``float`` (e.g. ``1.0``) or ``"assume"``: evaluate forward Bateman predictions at
              fixed ``ka`` (using ``assumed_ka`` when ``"assume"``) in addition to shape checks.
            - ``"both"``: run both inferred-``ka`` checks and fixed-``assumed_ka`` forward checks.
        assumed_ka (Optional[float]): Fixed absorption rate (1/h) used when ``ka`` is ``"assume"``
            or ``"both"``. Defaults to 1.0.
        ka_bounds (Optional[Tuple[float, float]]): Physiological bounds ``(low, high)`` in 1/h
            for implied ``ka``. Defaults to ``(0.05, 20.0)``.
        shape_tol (Optional[float]): Fold tolerance around ``shape_ratio == 1.0``. Defaults to 1.75.
        auc_tol (Optional[float]): Fold tolerance around mass-balance ``auc_ratio == 1.0``. Defaults to 1.5.
        f_warn_pct (Optional[float]): Upper ``%F`` warning threshold (default ``200.0``%). Values in
            ``(100%, f_warn_pct]`` are logged as ``info`` (expected under low-dose IV + escalating PO
            dosing with saturable clearance), while values above ``f_warn_pct`` emit a ``warn``
            ``f_extreme`` finding without overriding Bateman shape classification.
        species (Optional[str]): Species for hepatic blood flow ceiling check. Defaults to ``"mouse"``.
        oral_routes (Optional[Sequence[str]]): Route values treated as oral. Defaults to ``["PO"]``.
        iv_routes (Optional[Sequence[str]]): Route values treated as IV. Defaults to ``["IV"]``.
        pair_iv (bool): When ``df`` has IV and PO rows and PO rows lack ``CL``/``Vss``, pair
            per-compound median IV ``CL``/``Vss`` onto PO rows. Defaults to True.
        param_key (Optional[str]): Optional Workbench ``ParameterStore`` key holding a customer
            config dict (e.g. ``"/harmony/data_quality/bateman_pk"``). Explicit arguments override
            values loaded from ParameterStore.

    Returns:
        BatemanQuality: Dataset-level ``findings`` (``DataQuality`` schema) and per-row diagnostics.
    """
    cfg = load_bateman_config(param_key) if param_key else _merge_config(DEFAULT_BATEMAN_CONFIG, None)
    cfg = _merge_config(
        cfg,
        {
            "columns": columns,
            "units": units,
            "key": key,
            "compound_key": compound_key,
            "ka": ka,
            "assumed_ka": assumed_ka,
            "ka_bounds": list(ka_bounds) if ka_bounds is not None else None,
            "shape_tol": shape_tol,
            "auc_tol": auc_tol,
            "f_warn_pct": f_warn_pct,
            "species": species,
            "oral_routes": list(oral_routes) if oral_routes is not None else None,
            "iv_routes": list(iv_routes) if iv_routes is not None else None,
        },
    )

    # Resolve ka mode (accepts "infer", "assume", "both", or a numeric float override)
    raw_ka = cfg["ka"]
    if isinstance(raw_ka, (int, float)) and not isinstance(raw_ka, bool):
        ka_mode = "assume"
        fixed_ka: Optional[float] = float(raw_ka)
    elif str(raw_ka).lower() in ("infer", "assume", "both"):
        ka_mode = str(raw_ka).lower()
        fixed_ka = float(cfg["assumed_ka"]) if ka_mode in ("assume", "both") else None
    else:
        raise ValueError(f"ka must be 'infer', 'assume', 'both', or a positive float, got {raw_ka!r}")
    if fixed_ka is not None and fixed_ka <= 0:
        raise ValueError(f"assumed ka must be positive, got {fixed_ka}")

    ka_lo, ka_hi = float(cfg["ka_bounds"][0]), float(cfg["ka_bounds"][1])
    s_tol, a_tol = float(cfg["shape_tol"]), float(cfg["auc_tol"])
    col_map = _resolve_columns(df, cfg["columns"])

    # Unit conversion multipliers to internal units (mg/L, h, mg/kg, L/h/kg, L/kg, fraction)
    u_cfg = cfg["units"]
    f_conc = _lookup_factor(_CONC_TO_MG_PER_L, u_cfg["conc"], "conc")
    f_time = _lookup_factor(_TIME_TO_H, u_cfg["time"], "time")
    f_dose = _lookup_factor(_DOSE_TO_MG_PER_KG, u_cfg["dose"], "dose")
    f_cl = _lookup_factor(_CL_TO_L_PER_H_KG, u_cfg["cl"], "cl")
    f_vol = _lookup_factor(_VOL_TO_L_PER_KG, u_cfg["volume"], "volume")
    f_bio = _lookup_factor(_F_TO_FRACTION, u_cfg["f"], "f")

    # Resolve key and compound_key columns
    raw_key = cfg["key"]
    key_cols = [raw_key] if isinstance(raw_key, str) else list(raw_key or [])
    key_cols = [c for c in key_cols if c in df.columns]
    raw_cmpd = cfg["compound_key"]
    cmpd_cols = [raw_cmpd] if isinstance(raw_cmpd, str) else list(raw_cmpd or [])
    cmpd_cols = [c for c in cmpd_cols if c in df.columns]

    # Split oral vs IV rows when a route column is present
    route_col = col_map.get("route")
    oral_set = {str(r).upper() for r in cfg["oral_routes"]}
    iv_set = {str(r).upper() for r in cfg["iv_routes"]}

    work = df.copy()
    if not key_cols:
        work.insert(0, "index", df.index)
        key_cols = ["index"]

    iv_paired = False
    if route_col and route_col in work.columns:
        route_upper = work[route_col].astype(str).str.strip().str.upper()
        po_mask = route_upper.isin(oral_set)
        iv_mask = route_upper.isin(iv_set)
        po_df = work.loc[po_mask].reset_index(drop=True)
        iv_df = work.loc[iv_mask].reset_index(drop=True)
    else:
        po_df = work.reset_index(drop=True)
        iv_df = work.iloc[:0].copy()

    n = len(po_df)
    if n == 0:
        empty_f = pd.DataFrame(columns=["check", "column", "severity", "count", "value", "detail"])
        empty_f["count"] = empty_f["count"].astype("Int64")
        return BatemanQuality(
            findings=empty_f,
            rows=pd.DataFrame(columns=key_cols + ["category"]),
            key_cols=key_cols,
            n_rows=0,
            n_evaluated=0,
            n_ok=0,
            ka_mode=ka_mode,
            assumed_ka=fixed_ka,
            shape_tol=s_tol,
            auc_tol=a_tol,
            iv_paired=False,
            column_map=col_map,
        )

    # Extract raw PO columns and convert to internal canonical units
    cmax_raw = _num_col(po_df, col_map["cmax"])
    tmax_raw = _num_col(po_df, col_map["tmax"])
    auc_inf_raw = _num_col(po_df, col_map["auc_inf"])
    auc_last_raw = _num_col(po_df, col_map["auc_last"])
    t12_raw = _num_col(po_df, col_map["half_life"])
    dose_raw = _num_col(po_df, col_map["dose"])
    f_raw = _num_col(po_df, col_map["f_percent"])
    cl_raw = _num_col(po_df, col_map["cl"])
    vss_raw = _num_col(po_df, col_map["vss"])

    # Optionally pair median IV CL / Vss onto PO rows when missing on PO rows
    if pair_iv and not iv_df.empty and cmpd_cols and (col_map["cl"] or col_map["vss"]):
        pair_targets = [c for c in (col_map["cl"], col_map["vss"]) if c and c in iv_df.columns]
        if pair_targets:
            iv_med = (
                iv_df[cmpd_cols + pair_targets]
                .apply(lambda s: pd.to_numeric(s, errors="coerce") if s.name in pair_targets else s)
                .groupby(cmpd_cols, dropna=True)[pair_targets]
                .median()
                .reset_index()
            )
            if not iv_med.empty:
                joined = po_df[cmpd_cols].merge(iv_med, on=cmpd_cols, how="left")
                if col_map["cl"] in pair_targets:
                    fill_cl = joined[col_map["cl"]].to_numpy(dtype=float)
                    missing_cl = np.isnan(cl_raw) & np.isfinite(fill_cl)
                    if missing_cl.any():
                        cl_raw = np.where(missing_cl, fill_cl, cl_raw)
                        iv_paired = True
                if col_map["vss"] in pair_targets:
                    fill_vss = joined[col_map["vss"]].to_numpy(dtype=float)
                    missing_vss = np.isnan(vss_raw) & np.isfinite(fill_vss)
                    if missing_vss.any():
                        vss_raw = np.where(missing_vss, fill_vss, vss_raw)
                        iv_paired = True

    cmax = cmax_raw * f_conc  # mg/L
    tmax = tmax_raw * f_time  # h
    auc_inf = auc_inf_raw * f_conc * f_time  # mg*h/L
    auc_last = auc_last_raw * f_conc * f_time  # mg*h/L
    t12 = t12_raw * f_time  # h
    dose = dose_raw * f_dose  # mg/kg
    f_frac = f_raw * f_bio  # fraction
    cl = cl_raw * f_cl  # L/h/kg
    vss = vss_raw * f_vol  # L/kg

    # 1. Hard bounds on observed positive quantities
    hard_nonpos = (
        (np.isfinite(cmax) & (cmax <= 0))
        | (np.isfinite(auc_inf) & (auc_inf <= 0))
        | (np.isfinite(auc_last) & (auc_last <= 0))
        | (np.isfinite(t12) & (t12 <= 0))
        | (np.isfinite(tmax) & (tmax < 0))
        | (np.isfinite(dose) & (dose <= 0))
        | (np.isfinite(f_frac) & (f_frac <= 0))
        | (np.isfinite(cl) & (cl <= 0))
        | (np.isfinite(vss) & (vss < 0.04))
    )
    auc_order_bad = np.isfinite(auc_last) & np.isfinite(auc_inf) & (auc_inf > 0) & (auc_last > auc_inf * 1.05)
    hard_bound = hard_nonpos | auc_order_bad

    # Elimination rate lambda_z from PO t1/2 (fallback to IV CL/Vss when PO t1/2 is absent)
    with np.errstate(divide="ignore", invalid="ignore"):
        lambda_z_po = np.where(np.isfinite(t12) & (t12 > 0), np.log(2.0) / t12, np.nan)
        ke_iv = np.where(np.isfinite(cl) & (cl > 0) & np.isfinite(vss) & (vss > 0), cl / vss, np.nan)
    lambda_z = np.where(np.isfinite(lambda_z_po), lambda_z_po, ke_iv)

    # 2. Parameter-free hard Bateman shape bound: Cmax * Tmax / AUCinf <= (1/e) * shape_tol
    #    Because shape_ratio >= e * (Cmax * Tmax / AUCinf) for EVERY positive lambda_z,
    #    exceeding shape_tol / e guarantees no 1-comp Bateman curve can fit within shape_tol.
    valid_peak_area = (
        np.isfinite(cmax) & (cmax > 0) & np.isfinite(tmax) & (tmax > 0) & np.isfinite(auc_inf) & (auc_inf > 0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_area_ratio = np.where(valid_peak_area, (cmax * tmax) / auc_inf, np.nan)
    impossible_shape = valid_peak_area & (peak_area_ratio > BATEMAN_MAX_PEAK_AREA * s_tol)

    # 3. Dimensionless Bateman shape invariant:
    #    y = Cmax / (AUCinf * lambda_z), x = lambda_z * Tmax, exact Bateman => y = exp(-x), shape_ratio = y / exp(-x)
    valid_shape = valid_peak_area & np.isfinite(lambda_z) & (lambda_z > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x_ke_tmax = np.where(
            np.isfinite(lambda_z) & (lambda_z > 0) & np.isfinite(tmax) & (tmax > 0), lambda_z * tmax, np.nan
        )
        y_norm_cmax = np.where(valid_shape, cmax / (auc_inf * lambda_z), np.nan)
        expected_y = np.where(valid_shape, np.exp(-np.clip(x_ke_tmax, 0.0, 50.0)), np.nan)
        shape_ratio = np.where(valid_shape & (expected_y > 0), y_norm_cmax / expected_y, np.nan)

    # 4. Implied ka from (lambda_z, Tmax)
    implied_ka = solve_implied_ka(lambda_z, tmax)
    is_flip_flop = np.isfinite(x_ke_tmax) & (x_ke_tmax > 1.0)
    ka_out_of_bounds = np.isfinite(implied_ka) & ((implied_ka < ka_lo) | (implied_ka > ka_hi))

    # 5. Mass balance: AUCinf_obs vs F * Dose / CL
    valid_mb = (
        np.isfinite(auc_inf)
        & (auc_inf > 0)
        & np.isfinite(f_frac)
        & (f_frac > 0)
        & np.isfinite(dose)
        & (dose > 0)
        & np.isfinite(cl)
        & (cl > 0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        auc_expected = np.where(valid_mb, f_frac * dose / cl, np.nan)
        auc_ratio = np.where(valid_mb, auc_inf / auc_expected, np.nan)

    # 6. IV effective t1/2 vs PO terminal t1/2
    valid_t12_cmp = np.isfinite(lambda_z_po) & (lambda_z_po > 0) & np.isfinite(ke_iv) & (ke_iv > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t12_ratio = np.where(valid_t12_cmp, ke_iv / lambda_z_po, np.nan)  # t1/2_PO / t1/2_IV_eff

    # 7. Supraphysiological %F and hepatic first-pass ceiling checks
    #    Note: %F > 100% is NOT a hard_bound (1 mpk IV + escalating PO doses legitimately yield
    #    F > 100% under saturable clearance); warn only above configurable f_warn_pct (default 200%).
    f_warn_val = cfg.get("f_warn_pct")
    f_warn_frac = float(f_warn_val) / 100.0 if f_warn_val is not None else None
    if f_warn_frac is not None:
        f_extreme = np.isfinite(f_frac) & (f_frac > f_warn_frac)
        f_above_100 = np.isfinite(f_frac) & (f_frac > 1.0) & ~f_extreme
    else:
        f_extreme = np.zeros(n, dtype=bool)
        f_above_100 = np.isfinite(f_frac) & (f_frac > 1.0)

    qh = HEPATIC_BLOOD_FLOW.get(str(cfg["species"]).lower())
    if qh is not None:
        cl_ml_min = cl / CL_TO_L_PER_H
        f_ceiling = np.maximum(0.0, 1.0 - cl_ml_min / qh)
        above_hepatic = np.isfinite(f_frac) & np.isfinite(cl_ml_min) & (f_frac > f_ceiling)
    else:
        above_hepatic = np.zeros(n, dtype=bool)

    # 8. Optional forward fixed-ka checks
    cmax_ratio_ka = np.full(n, np.nan, dtype=float)
    tmax_ratio_ka = np.full(n, np.nan, dtype=float)
    if fixed_ka is not None:
        valid_fwd_t = np.isfinite(lambda_z) & (lambda_z > 0) & np.isfinite(tmax) & (tmax > 0)
        tmax_pred = bateman_tmax(np.where(valid_fwd_t, lambda_z, 1.0), fixed_ka)
        with np.errstate(divide="ignore", invalid="ignore"):
            tmax_ratio_ka = np.where(valid_fwd_t, tmax / tmax_pred, np.nan)
        # Forward Cmax using F*D/V = AUCinf * lambda_z (or F*D/Vss when Vss known)
        valid_fwd_c = np.isfinite(cmax) & (cmax > 0) & np.isfinite(lambda_z) & (lambda_z > 0)
        # Use F*D/V from AUCinf * lambda_z when available, else F*D/Vss
        fd_over_v = np.where(
            np.isfinite(auc_inf) & (auc_inf > 0) & np.isfinite(lambda_z) & (lambda_z > 0),
            auc_inf * lambda_z,
            np.where(
                np.isfinite(f_frac) & np.isfinite(dose) & np.isfinite(vss) & (vss > 0), f_frac * dose / vss, np.nan
            ),
        )
        valid_fwd_c &= np.isfinite(fd_over_v) & (fd_over_v > 0)
        cmax_pred = bateman_concentration(
            tmax_pred, np.where(valid_fwd_c, fd_over_v, 1.0), 1.0, np.where(valid_fwd_c, lambda_z, 1.0), fixed_ka
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            cmax_ratio_ka = np.where(valid_fwd_c & (cmax_pred > 0), cmax / cmax_pred, np.nan)

    # 9. Assign per-row Bateman diagnostic category (priority order)
    evaluated = hard_bound | valid_peak_area | valid_shape | valid_mb
    shape_unit_ok = valid_shape & np.isfinite(x_ke_tmax) & (x_ke_tmax <= 1.5)
    unit_hit = (shape_unit_ok & _is_unit_factor(shape_ratio, high_factors=_SHAPE_HIGH_UNIT_FACTORS)) | (
        valid_mb & _is_unit_factor(auc_ratio)
    )
    mb_bad = valid_mb & ((auc_ratio > a_tol) | (auc_ratio < 1.0 / a_tol))
    multi_comp = valid_shape & (shape_ratio > s_tol)
    prolonged = valid_shape & (shape_ratio < 1.0 / s_tol)
    flip_or_ka = (valid_shape | valid_peak_area) & (is_flip_flop | (ka_mode != "assume" and ka_out_of_bounds))
    if ka_mode == "assume":
        # Under fixed-ka mode, also flag large forward Cmax deviations when shape wasn't already flagged
        fwd_high = np.isfinite(cmax_ratio_ka) & (cmax_ratio_ka > s_tol)
        fwd_low = np.isfinite(cmax_ratio_ka) & (cmax_ratio_ka < 1.0 / s_tol)
        multi_comp = multi_comp | (~valid_shape & fwd_high)
        prolonged = prolonged | (~valid_shape & fwd_low)

    category = np.full(n, "insufficient_data", dtype=object)
    category[evaluated] = "ok"
    category[flip_or_ka] = "flip_flop"
    category[prolonged] = "prolonged_abs"
    category[multi_comp] = "multi_compartment"
    category[mb_bad] = "mass_balance_mismatch"
    category[impossible_shape] = "impossible_shape"
    category[unit_hit] = "unit_mismatch"
    category[hard_bound] = "hard_bound"

    # Assemble per-row table
    row_dict: Dict[str, Any] = {col: po_df[col].values for col in key_cols}
    for col in cmpd_cols:
        if col not in row_dict:
            row_dict[col] = po_df[col].values
    row_dict.update(
        {
            "cmax": cmax_raw,
            "tmax": tmax_raw,
            "auc_inf": auc_inf_raw,
            "half_life": t12_raw,
            "dose": dose_raw,
            "f_percent": f_raw,
            "lambda_z": lambda_z,
            "x_ke_tmax": x_ke_tmax,
            "y_norm_cmax": y_norm_cmax,
            "peak_area_ratio": peak_area_ratio,
            "shape_ratio": shape_ratio,
            "implied_ka": implied_ka,
            "auc_ratio": auc_ratio,
            "t12_ratio": t12_ratio,
            "f_extreme": f_extreme,
            "above_hepatic_ceiling": above_hepatic,
            "category": category,
        }
    )
    if fixed_ka is not None:
        row_dict["cmax_ratio_ka"] = cmax_ratio_ka
        row_dict["tmax_ratio_ka"] = tmax_ratio_ka

    rows_df = pd.DataFrame(row_dict)
    # Sort worst deviations first (by category priority, then largest log fold deviation)
    cat_rank = {c: i for i, c in enumerate(BATEMAN_CATEGORIES)}
    log_dev = np.nanmax(
        np.vstack(
            [
                np.abs(np.log10(np.where((shape_ratio > 0) & np.isfinite(shape_ratio), shape_ratio, 1.0))),
                np.abs(np.log10(np.where((auc_ratio > 0) & np.isfinite(auc_ratio), auc_ratio, 1.0))),
            ]
        ),
        axis=0,
    )
    rows_df = (
        rows_df.assign(_rank=rows_df["category"].map(cat_rank), _dev=log_dev)
        .sort_values(["_rank", "_dev"], ascending=[True, False], kind="stable")
        .drop(columns=["_rank", "_dev"])
        .reset_index(drop=True)
    )

    n_eval = int(evaluated.sum())
    n_ok = int((category == "ok").sum())
    findings_df = _synthesize_bateman_findings(
        rows_df, n, n_eval, n_ok, s_tol, a_tol, ka_lo, ka_hi, col_map, above_hepatic, f_above_100, f_extreme, f_warn_val
    )

    return BatemanQuality(
        findings=findings_df,
        rows=rows_df,
        key_cols=key_cols,
        n_rows=n,
        n_evaluated=n_eval,
        n_ok=n_ok,
        ka_mode=ka_mode,
        assumed_ka=fixed_ka,
        shape_tol=s_tol,
        auc_tol=a_tol,
        iv_paired=iv_paired,
        column_map=col_map,
    )


def _synthesize_bateman_findings(
    rows_df: pd.DataFrame,
    n_rows: int,
    n_eval: int,
    n_ok: int,
    s_tol: float,
    a_tol: float,
    ka_lo: float,
    ka_hi: float,
    col_map: Dict[str, Optional[str]],
    above_hepatic: np.ndarray,
    f_above_100: np.ndarray,
    f_extreme: np.ndarray,
    f_warn_pct: Optional[float],
) -> pd.DataFrame:
    """Synthesize Bateman findings in the exact DataQuality schema, worst first."""
    findings = []
    denom = max(n_eval, 1)
    primary_col = col_map.get("cmax") or col_map.get("auc_inf") or "pk_row"

    def add(check: str, severity: str, count, value: str, detail: str, column: str = primary_col):
        findings.append(
            {
                "check": check,
                "column": column,
                "severity": severity,
                "count": count,
                "value": value,
                "detail": detail,
            }
        )

    counts = rows_df["category"].value_counts()
    spec = [
        ("hard_bound", "warn", "non-positive PK value, Vss < 0.04 L/kg, or AUClast > AUCinf"),
        ("unit_mismatch", "warn", "shape or mass-balance ratio near 10x / 60x / 100x / 1000x"),
        (
            "impossible_shape",
            "warn",
            f"Cmax * Tmax / AUCinf > {BATEMAN_MAX_PEAK_AREA * s_tol:.2f} ({s_tol:g}/e) — impossible for 1-comp Bateman",
        ),
        ("mass_balance_mismatch", "warn", f"AUCinf outside {a_tol:g}x of F * Dose / CL (nonlinear PK or pairing)"),
        ("multi_compartment", "info", f"shape ratio > {s_tol:g}x — sharp peak relative to slow terminal tail"),
        (
            "prolonged_abs",
            "info",
            f"shape ratio < {1 / s_tol:.2f}x — blunted peak, prolonged absorption, or missed Cmax",
        ),
        ("flip_flop", "info", f"ke * Tmax > 1 (flip-flop) or implied ka outside [{ka_lo:g}, {ka_hi:g}] /h"),
    ]
    for check, sev, detail in spec:
        c = int(counts.get(check, 0))
        if c:
            add(check, sev, c, f"{c:,} ({100 * c / denom:.1f}%)", detail)

    f_col = col_map.get("f_percent") or primary_col
    n_f_ext = int(f_extreme.sum())
    if n_f_ext and f_warn_pct is not None:
        add(
            "f_extreme",
            "warn",
            n_f_ext,
            f"{n_f_ext:,} ({100 * n_f_ext / max(n_rows, 1):.1f}%)",
            f"F > {f_warn_pct:g}% — extreme apparent bioavailability "
            "(strong saturable CL, pairing mismatch, or entry error)",
            column=f_col,
        )

    n_f_100 = int(f_above_100.sum())
    if n_f_100:
        hi_txt = f" <= {f_warn_pct:g}%" if f_warn_pct is not None else ""
        add(
            "f_above_100",
            "info",
            n_f_100,
            f"{n_f_100:,} ({100 * n_f_100 / max(n_rows, 1):.1f}%)",
            f"100% < F{hi_txt} — plausible under low-dose IV + higher PO doses (saturable CL or assay variance)",
            column=f_col,
        )

    n_hep = int(above_hepatic.sum())
    if n_hep:
        add(
            "f_above_hepatic_ceiling",
            "info",
            n_hep,
            f"{n_hep:,} ({100 * n_hep / max(n_rows, 1):.1f}%)",
            "F exceeds 100*(1 - CL/Qh) — saturable clearance at high PO dose or non-hepatic CL",
            column=f_col,
        )

    n_insuff = int(counts.get("insufficient_data", 0))
    if n_insuff:
        add(
            "insufficient_data",
            "info",
            n_insuff,
            f"{n_insuff:,} ({100 * n_insuff / max(n_rows, 1):.1f}%)",
            "missing core PK columns needed to evaluate Bateman shape or mass balance",
        )

    if n_eval:
        fit_pct = 100.0 * n_ok / n_eval
        sev = "ok" if fit_pct >= 75 else "info" if fit_pct >= 50 else "warn"
        add(
            "bateman_fit",
            sev,
            n_ok,
            f"{n_ok:,} / {n_eval:,} ({fit_pct:.1f}%)",
            "evaluated rows consistent with 1-comp Bateman",
        )

    df = pd.DataFrame(findings, columns=["check", "column", "severity", "count", "value", "detail"])
    df["count"] = df["count"].astype("Int64")
    order = df["severity"].map(_SEVERITY_ORDER)
    return df.loc[order.sort_values(kind="stable").index].reset_index(drop=True)
