"""Generic multi-head Uncertainty Quantification (UQ) for MetaEndpoint panels.

Propagates per-head quantile distributions from any Workbench panel MetaEndpoint
through an arbitrary nonlinear function (e.g., unbound exposure ``AUCu = fu*F*D/CL``,
human IVIVE clearance, selectivity ratios, or full PK concentration-time curves)
using a physics-preserving two-layer pipeline:

    Layer 1  Correlated Monte Carlo propagation via a Gaussian copula over
             Workbench's standard 11-quantile schema (``q_025 .. q_975``),
             preserving empirical cross-head residual rank correlations.
    Layer 2  Parameter-space conformal calibration (``ConformalBandCalibrator``):
             scales each head's quantile deviations around its median *before*
             passing draws through the forward model, guaranteeing that every
             sampled curve obeys physical constraints (e.g., monotone post-peak
             Bateman decay) while achieving exact out-of-sample empirical
             coverage at nominal 50% and 80% levels.

Works seamlessly with both offline ``full_cross_fold`` OOF DataFrames
(``<head>_prediction``, ``<head>_q_025 .. <head>_q_975``) and live
``Endpoint.inference()`` outputs (``<head>_pred``, ``<head>_q_025 .. <head>_q_975``).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr
from scipy.stats import spearmanr

QUANTILE_NAMES: Tuple[str, ...] = (
    "q_025",
    "q_05",
    "q_10",
    "q_16",
    "q_25",
    "q_50",
    "q_75",
    "q_84",
    "q_90",
    "q_95",
    "q_975",
)
QUANTILE_PROBS: np.ndarray = np.array(
    [0.025, 0.05, 0.10, 0.16, 0.25, 0.50, 0.75, 0.84, 0.90, 0.95, 0.975],
    dtype=float,
)
_MEDIAN_IDX = 5


def read_point_prediction(row: pd.Series, head: str) -> float:
    """Read a head's point prediction from either ``<head>_prediction`` (OOF) or ``<head>_pred`` (live)."""
    for suffix in ("_prediction", "_pred"):
        col = f"{head}{suffix}"
        if col in row.index and pd.notna(row[col]):
            return float(row[col])
    raise KeyError(f"Missing point prediction column for head {head!r} (expected _prediction or _pred)")


def read_quantile_vector(row: pd.Series, head: str) -> np.ndarray:
    """Read and monotonize the 11 Workbench quantile values for one head."""
    vals = np.array([float(row[f"{head}_{q}"]) for q in QUANTILE_NAMES], dtype=float)
    return np.maximum.accumulate(vals)


def _scale_quantiles(
    qv: np.ndarray,
    scale: float,
    is_log: bool,
    logit_bounds: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Stretch or shrink a head's quantile vector around its median by ``scale``."""
    if abs(scale - 1.0) < 1e-9:
        return qv
    if logit_bounds is not None:
        lo, hi = logit_bounds
        span = hi - lo
        eps = 1e-4
        p = np.clip((qv - lo) / span, eps, 1.0 - eps)
        lq = logit(p)
        l50 = lq[_MEDIAN_IDX]
        scaled = lo + span * expit(l50 + scale * (lq - l50))
        return np.maximum.accumulate(scaled)
    q50 = qv[_MEDIAN_IDX]
    if is_log or q50 <= 0 or np.any(qv <= 0):
        return np.maximum.accumulate(q50 + scale * (qv - q50))
    # Positive linear head (e.g. Cmax, AUC): scale multiplicatively in log10 space
    log_q = np.log10(qv)
    log_50 = np.log10(q50)
    return np.maximum.accumulate(10.0 ** (log_50 + scale * (log_q - log_50)))


def fit_residual_copula(
    oof_df: pd.DataFrame,
    heads: Sequence[str],
    log_heads: Iterable[str] = (),
    obs_suffix: str = "_obs",
    pred_suffix: Optional[str] = None,
    min_rows: int = 10,
) -> np.ndarray:
    """Estimate a PSD Gaussian copula correlation matrix from OOF head residuals.

    Spearman rank correlations ``R_s`` are mapped to Gaussian copula correlations via
    ``Sigma = 2 * sin(pi / 6 * R_s)`` and projected to the nearest positive-definite
    correlation matrix.
    """
    log_set = set(log_heads)
    d = len(heads)
    if d <= 1:
        return np.eye(d)

    residuals = {}
    for h in heads:
        obs = oof_df[f"{h}{obs_suffix}"]
        if pred_suffix is not None:
            pred = oof_df[f"{h}{pred_suffix}"]
        else:
            pred = oof_df[f"{h}_prediction"] if f"{h}_prediction" in oof_df.columns else oof_df[f"{h}_pred"]
        if h in log_set:
            residuals[h] = pred - obs
        else:
            pos = (obs > 0) & (pred > 0)
            if pos.sum() >= min_rows:
                r = pd.Series(np.nan, index=oof_df.index, dtype=float)
                r[pos] = np.log10(pred[pos] / obs[pos])
                residuals[h] = r
            else:
                residuals[h] = pred - obs

    rdf = pd.DataFrame(residuals).dropna()
    if len(rdf) < min_rows:
        return np.eye(d)

    rho, _ = spearmanr(rdf.to_numpy())
    if d == 2:
        rho = np.array([[1.0, float(rho)], [float(rho), 1.0]])
    sigma = 2.0 * np.sin((np.pi / 6.0) * np.nan_to_num(rho, nan=0.0))
    np.fill_diagonal(sigma, 1.0)

    eigvals, eigvecs = np.linalg.eigh(sigma)
    eigvals = np.maximum(eigvals, 1e-4)
    sigma_psd = (eigvecs * eigvals) @ eigvecs.T
    diag = np.sqrt(np.diag(sigma_psd))
    sigma_psd = sigma_psd / np.outer(diag, diag)
    np.fill_diagonal(sigma_psd, 1.0)
    return sigma_psd


def sample_correlated_quantiles(
    row: pd.Series,
    heads: Sequence[str],
    corr: np.ndarray,
    n_samples: int = 400,
    seed: int = 42,
    scale: float = 1.0,
    log_heads: Iterable[str] = (),
    bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    logit_heads: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """Draw correlated parameter samples from a compound's 11-point marginal quantiles.

    Args:
        row (pd.Series): One compound's predictions containing ``<head>_q_025 .. <head>_q_975``.
        heads (Sequence[str]): Ordered list of head names matching ``corr``.
        corr (np.ndarray): ``(len(heads), len(heads))`` Gaussian copula correlation matrix.
        n_samples (int): Number of Monte Carlo draws. Defaults to 400.
        seed (int): Deterministic RNG seed. Defaults to 42.
        scale (float): Parameter-space conformal stretch around each head's median. Defaults to 1.0.
        log_heads (Iterable[str]): Heads stored on a log scale (scaled additively).
        bounds (Mapping, optional): Optional ``{head: (lo, hi)}`` physical clipping bounds.
        logit_heads (Mapping, optional): Optional ``{head: (lo, hi)}`` bounded heads scaled in
            logit space (e.g. ``{"f_percent": (0.0, 100.0)}``) so conformal stretching does not
            collapse the lower tail into zero.

    Returns:
        Dict[str, np.ndarray]: ``{head: np.ndarray of shape (n_samples,)}``.
    """
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_samples, len(heads))) @ chol.T
    u = np.clip(ndtr(z), 0.005, 0.995)

    log_set = set(log_heads)
    bounds = bounds or {}
    logit_heads = logit_heads or {}
    draws: Dict[str, np.ndarray] = {}
    for j, h in enumerate(heads):
        qv = _scale_quantiles(
            read_quantile_vector(row, h), scale, is_log=(h in log_set), logit_bounds=logit_heads.get(h)
        )
        vals = np.interp(u[:, j], QUANTILE_PROBS, qv)
        if h in bounds:
            lo, hi = bounds[h]
            if lo is not None:
                vals = np.maximum(vals, lo)
            if hi is not None:
                vals = np.minimum(vals, hi)
        draws[h] = vals
    return draws


def propagate_function_uq(
    row: pd.Series,
    heads: Sequence[str],
    corr: np.ndarray,
    eval_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    point_override: Optional[np.ndarray] = None,
    scale: float = 1.0,
    log_heads: Iterable[str] = (),
    n_samples: int = 400,
    seed: int = 42,
    bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    logit_heads: Optional[Mapping[str, Tuple[float, float]]] = None,
    pos_floor: Optional[float] = 1e-12,
) -> Dict[str, np.ndarray]:
    """Propagate correlated head quantiles through an arbitrary nonlinear forward model.

    Because ``scale`` stretches head quantiles in parameter space *before* ``eval_fn``,
    every ensemble member is a physically valid forward-model realization (e.g., monotone
    post-peak Bateman decay), so envelope percentiles never violate model physics.

    Returns:
        Dict[str, np.ndarray]: ``pt`` (point estimate), ``med`` (q50), ``lo_50`` (q25),
        ``hi_50`` (q75), ``lo_80`` (q10), and ``hi_80`` (q90).
    """
    if point_override is not None:
        pt = np.asarray(point_override, dtype=float)
    else:
        pt_inputs = {h: np.array([read_point_prediction(row, h)], dtype=float) for h in heads}
        pt = np.asarray(eval_fn(pt_inputs), dtype=float)[0]

    draws = sample_correlated_quantiles(
        row,
        heads,
        corr,
        n_samples=n_samples,
        seed=seed,
        scale=scale,
        log_heads=log_heads,
        bounds=bounds,
        logit_heads=logit_heads,
    )
    samples = np.asarray(eval_fn(draws), dtype=float)
    if pos_floor is not None:
        pt = np.maximum(pt, pos_floor)
        samples = np.maximum(samples, pos_floor)

    q10, q25, q50, q75, q90 = np.percentile(samples, [10, 25, 50, 75, 90], axis=0)
    return {
        "pt": pt,
        "med": q50,
        "lo_50": q25,
        "hi_50": q75,
        "lo_80": q10,
        "hi_80": q90,
    }


def fit_parameter_scale(
    coverage_fn: Callable[[float], float],
    target: float = 0.80,
    lo: float = 0.25,
    hi: float = 3.5,
    n_iter: int = 10,
) -> float:
    """Find the parameter-space conformal scale ``s`` where ``coverage_fn(s) ~= target`` via bisection."""
    cov_lo = coverage_fn(lo)
    if cov_lo >= target:
        return lo
    cov_hi = coverage_fn(hi)
    if cov_hi <= target:
        return hi
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if coverage_fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class ConformalBandCalibrator:
    """Physics-preserving parameter-space conformal calibrator for 50% and 80% bands.

    Serializable to/from JSON-friendly dicts so fitted calibration parameters
    (copula correlation matrix + parameter-space conformal scales) can be stored
    in ``MetaEndpoint`` metadata and reused directly at inference time.
    """

    heads: Tuple[str, ...]
    corr: np.ndarray
    scale_50: float = 1.0
    scale_80: float = 1.0
    log_heads: Tuple[str, ...] = ()
    bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    logit_heads: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def predict_band(
        self,
        row: pd.Series,
        eval_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
        n_samples: int = 400,
        seed: int = 42,
        pos_floor: Optional[float] = 1e-12,
    ) -> Dict[str, np.ndarray]:
        """Compute point curve + calibrated 50% and 80% physics-preserving bands."""
        b80 = propagate_function_uq(
            row,
            self.heads,
            self.corr,
            eval_fn,
            scale=self.scale_80,
            log_heads=self.log_heads,
            n_samples=n_samples,
            seed=seed,
            bounds=self.bounds,
            logit_heads=self.logit_heads,
            pos_floor=pos_floor,
        )
        if abs(self.scale_50 - self.scale_80) < 1e-3:
            b50 = b80
        else:
            b50 = propagate_function_uq(
                row,
                self.heads,
                self.corr,
                eval_fn,
                point_override=b80["pt"],
                scale=self.scale_50,
                log_heads=self.log_heads,
                n_samples=n_samples,
                seed=seed,
                bounds=self.bounds,
                logit_heads=self.logit_heads,
                pos_floor=pos_floor,
            )
        return {
            "pt": b80["pt"],
            "med": b80["med"],
            "cal_lo_50": b50["lo_50"],
            "cal_hi_50": b50["hi_50"],
            "cal_lo_80": b80["lo_80"],
            "cal_hi_80": b80["hi_80"],
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dictionary (e.g., for MetaEndpoint metadata)."""
        return {
            "heads": list(self.heads),
            "corr": np.asarray(self.corr, dtype=float).tolist(),
            "scale_50": float(self.scale_50),
            "scale_80": float(self.scale_80),
            "log_heads": list(self.log_heads),
            "bounds": {k: list(v) for k, v in self.bounds.items()},
            "logit_heads": {k: list(v) for k, v in self.logit_heads.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConformalBandCalibrator":
        """Restore from a dictionary produced by ``to_dict()``."""
        raw_bounds = payload.get("bounds", {})
        raw_logit = payload.get("logit_heads", {})
        return cls(
            heads=tuple(payload["heads"]),
            corr=np.asarray(payload["corr"], dtype=float),
            scale_50=float(payload.get("scale_50", 1.0)),
            scale_80=float(payload.get("scale_80", 1.0)),
            log_heads=tuple(payload.get("log_heads", ())),
            bounds={k: (v[0], v[1]) for k, v in raw_bounds.items()},
            logit_heads={k: (float(v[0]), float(v[1])) for k, v in raw_logit.items()},
            metadata=dict(payload.get("metadata", {})),
        )

    def save_to_endpoint(self, endpoint: Any, key: str = "panel_uq_calibrator") -> None:
        """Persist this calibrator in a Workbench ``Endpoint`` or ``MetaEndpoint``'s metadata."""
        endpoint.upsert_workbench_meta({key: self.to_dict()})

    @classmethod
    def load_from_endpoint(cls, endpoint: Any, key: str = "panel_uq_calibrator") -> "ConformalBandCalibrator":
        """Load a calibrator previously saved with :meth:`save_to_endpoint`."""
        meta = endpoint.workbench_meta()
        if key not in meta or not isinstance(meta[key], Mapping):
            raise KeyError(f"Calibrator key {key!r} not found in endpoint workbench_meta")
        return cls.from_dict(meta[key])


def curve_confidence(
    fold_hw80: Any,
    ref_fold: float = 5.0,
    hard_fail: Optional[Any] = None,
) -> Any:
    """Map 80% band fold half-width (>= 1.0) to a continuous ``0.0`` to ``1.0`` confidence score.

    Uses a smooth, batch-independent exponential decay in log10 fold space anchored at
    ``ref_fold`` (where confidence equals ``0.5``):

        confidence = 0.5 ** (log10(max(fold_hw80, 1.0)) / log10(ref_fold))

    With ``ref_fold=5.0``: ``1.0x -> 1.00``, ``2.0x -> 0.74``, ``3.0x -> 0.62``,
    ``5.0x -> 0.50``, ``10.0x -> 0.37``, ``25.0x -> 0.25``. NaN or ``hard_fail=True``
    entries map to ``0.0``.

    This continuous ``0.0`` to ``1.0`` score is the fundamental UQ confidence output;
    downstream consumers, reports, and UIs can apply their own thresholds or categories.

    Args:
        fold_hw80 (float, np.ndarray, or pd.Series): 80% band fold half-width (>= 1.0).
        ref_fold (float): Fold half-width mapped to confidence ``0.5``. Must be > 1.0.
            Defaults to 5.0.
        hard_fail (bool, np.ndarray, or pd.Series, optional): Mask of physical plausibility
            violations (e.g., from ``pk_utils.plausibility_flags``); True forces ``0.0``.

    Returns:
        float, np.ndarray, or pd.Series: Confidence score(s) in ``[0.0, 1.0]``, matching
        the input type.
    """
    if ref_fold <= 1.0:
        raise ValueError(f"ref_fold must be > 1.0, got {ref_fold}")

    is_scalar = np.ndim(fold_hw80) == 0 and not isinstance(fold_hw80, pd.Series)
    is_series = isinstance(fold_hw80, pd.Series)

    arr = np.asarray(fold_hw80, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_hw = np.log10(np.maximum(arr, 1.0))
        conf = np.power(0.5, log_hw / np.log10(ref_fold))
    conf = np.where(np.isfinite(arr) & (arr >= 1.0), np.clip(conf, 0.0, 1.0), 0.0)

    if hard_fail is not None:
        fail = np.asarray(hard_fail, dtype=bool)
        conf = np.where(fail, 0.0, conf)

    if is_scalar:
        return float(conf)
    if is_series:
        return pd.Series(conf, index=fold_hw80.index, name="confidence", dtype=float)
    return conf


def dose_scaled_draws(
    base_draws: np.ndarray,
    dose: float,
    ref_dose: float = 5.0,
    exponent: float = 0.80,
    exponent_std: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Scale reference-dose exposure draws to ``dose`` while propagating dose-extrapolation uncertainty.

    At ``dose == ref_dose``, the multiplier is identically ``1.0`` (zero added spread). As ``dose``
    moves far above or below ``ref_dose`` (e.g. extrapolating from 5 mg/kg to 100-600 mg/kg where
    solubility limits or clearance saturation can occur), sampling the scaling exponent from
    ``Normal(exponent, exponent_std)`` widens the log-scale UQ band proportionally to
    ``exponent_std * |log10(dose / ref_dose)|``.

    Args:
        base_draws (np.ndarray): 1-D Monte Carlo draws at ``ref_dose`` (e.g. Cmax@5 or AUC@5).
        dose (float): Target oral dose (mg/kg), > 0.
        ref_dose (float): Reference dose the model predicts at (mg/kg), > 0. Defaults to 5.0.
        exponent (float): Nominal power-law dose exponent (e.g. 0.80 for Cmax, 1.0 for AUC).
        exponent_std (float): Standard deviation on the dose exponent. Defaults to 0.15.
            Set to 0.0 for deterministic power-law scaling.
        seed (int): Deterministic RNG seed. Defaults to 42.

    Returns:
        np.ndarray: Scaled exposure draws with the same shape as ``base_draws``.
    """
    arr = np.asarray(base_draws, dtype=float)
    ratio = float(dose) / float(ref_dose)
    if exponent_std <= 0.0 or abs(ratio - 1.0) < 1e-12 or arr.size <= 1:
        return arr * (ratio**exponent)
    rng = np.random.default_rng(seed)
    exp_draws = rng.normal(loc=exponent, scale=exponent_std, size=arr.shape)
    return arr * np.power(ratio, exp_draws)


def _band_bounds(band: Mapping[str, np.ndarray], level: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read lower/upper arrays for ``level`` ('50' or '80') from either raw or calibrated band dicts."""
    if f"cal_lo_{level}" in band and f"cal_hi_{level}" in band:
        return np.asarray(band[f"cal_lo_{level}"], dtype=float), np.asarray(band[f"cal_hi_{level}"], dtype=float)
    return np.asarray(band[f"lo_{level}"], dtype=float), np.asarray(band[f"hi_{level}"], dtype=float)


def summarize_band_uq(
    band: Mapping[str, np.ndarray],
    floor_fraction: float = 0.01,
    pos_floor: float = 1e-12,
) -> Dict[str, float]:
    """Compute leak-free inference-time UQ width over a curve's active predicted window.

    Evaluates band half-width strictly where ``pt >= floor_fraction * max(pt)`` so vanishing
    tails clipped to a quantitation floor never masquerade as narrow (``1.0x``) uncertainty.

    Args:
        band (Mapping): Output of :func:`propagate_function_uq` or
            :meth:`ConformalBandCalibrator.predict_band`.
        floor_fraction (float): Active window threshold as a fraction of predicted peak.
            Defaults to 0.01 (1% of peak).
        pos_floor (float): Absolute positive floor for log10 safety. Defaults to 1e-12.

    Returns:
        Dict[str, float]: ``log10_half_width_80``, ``fold_half_width_80``, ``log10_half_width_50``,
        ``fold_half_width_50``, ``active_fraction``, and ``peak``.
    """
    pt = np.atleast_1d(np.asarray(band["pt"], dtype=float))
    peak = float(np.max(pt))
    pred_floor = max(pos_floor, floor_fraction * peak)
    active = pt >= pred_floor
    if not np.any(active):
        active = np.ones_like(pt, dtype=bool)

    lo80, hi80 = _band_bounds(band, "80")
    lo80, hi80 = np.atleast_1d(lo80), np.atleast_1d(hi80)
    hw80 = float(
        np.median(
            0.5 * (np.log10(np.maximum(hi80[active], pred_floor)) - np.log10(np.maximum(lo80[active], pred_floor)))
        )
    )

    fold_hw80 = float(10.0**hw80)
    out: Dict[str, float] = {
        "log10_half_width_80": hw80,
        "fold_half_width_80": fold_hw80,
        "confidence": curve_confidence(fold_hw80),
        "active_fraction": float(np.mean(active)),
        "peak": peak,
    }
    if ("cal_lo_50" in band and "cal_hi_50" in band) or ("lo_50" in band and "hi_50" in band):
        lo50, hi50 = _band_bounds(band, "50")
        lo50, hi50 = np.atleast_1d(lo50), np.atleast_1d(hi50)
        hw50 = float(
            np.median(
                0.5 * (np.log10(np.maximum(hi50[active], pred_floor)) - np.log10(np.maximum(lo50[active], pred_floor)))
            )
        )
        out["log10_half_width_50"] = hw50
        out["fold_half_width_50"] = float(10.0**hw50)
    return out


def blend_panel_bands(
    bands: Mapping[str, Mapping[str, np.ndarray]],
    prior_weights: Optional[Mapping[str, float]] = None,
    floor_fraction: float = 0.01,
    pos_floor: float = 1e-12,
    min_hw: float = 1e-2,
) -> Dict[str, Any]:
    """Blend multiple panel band predictions via inverse-variance weighting in log10 space.

    Combines within-panel uncertainty and between-panel disagreement via the law of total
    variance: when panels agree with tight bands, the blended band sharpens; when panels
    disagree, the blended band automatically widens and surfaces ``fold_disagreement``.

    Args:
        bands (Mapping[str, Mapping]): ``{method_name: band_dict}`` evaluated on the same grid.
        prior_weights (Mapping[str, float], optional): Optional relative prior weight per method
            (e.g., ``{"m1": 1.0, "m2a": 0.5, "m2b": 0.5}`` to weight Method 1 and Method 2 equally).
        floor_fraction (float): Active window threshold for width/disagreement summaries.
        pos_floor (float): Positive floor for log10 stability.
        min_hw (float): Minimum log10 half-width when computing inverse-variance weights.

    Returns:
        Dict[str, Any]: Blended ``pt``, ``lo_50``, ``hi_50``, ``lo_80``, ``hi_80`` arrays, plus
        ``weights``, ``log10_within_hw80``, ``log10_disagreement``, ``log10_total_hw80``,
        ``fold_disagreement``, and ``fold_total_hw80``.
    """
    if not bands:
        raise ValueError("`bands` must contain at least one method.")

    names = list(bands.keys())
    prior = prior_weights or {}
    summaries = {m: summarize_band_uq(bands[m], floor_fraction=floor_fraction, pos_floor=pos_floor) for m in names}

    raw_w = np.array(
        [float(prior.get(m, 1.0)) / max(summaries[m]["log10_half_width_80"], min_hw) ** 2 for m in names],
        dtype=float,
    )
    w = raw_w / raw_w.sum()

    pts = np.array(
        [np.log10(np.maximum(np.atleast_1d(np.asarray(bands[m]["pt"], dtype=float)), pos_floor)) for m in names]
    )
    log_pt = np.average(pts, axis=0, weights=w)
    pt = 10.0**log_pt

    # Pointwise between-method variance in log10 space
    between_var_t = np.average((pts - log_pt[None, :]) ** 2, axis=0, weights=w)

    def _combine_level(level: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        hws = []
        for m in names:
            lo, hi = _band_bounds(bands[m], level)
            lo = np.maximum(np.atleast_1d(lo), pos_floor)
            hi = np.maximum(np.atleast_1d(hi), pos_floor)
            hws.append(0.5 * (np.log10(hi) - np.log10(lo)))
        within_var_t = np.average(np.square(np.array(hws)), axis=0, weights=w)
        total_hw_t = np.sqrt(within_var_t + between_var_t)
        return 10.0 ** (log_pt - total_hw_t), 10.0 ** (log_pt + total_hw_t), total_hw_t

    lo80, hi80, hw80_t = _combine_level("80")
    lo50, hi50, _ = _combine_level("50")

    pred_floor = max(pos_floor, floor_fraction * float(np.max(pt)))
    active = pt >= pred_floor
    if not np.any(active):
        active = np.ones_like(pt, dtype=bool)

    within_var = float(sum(wi * (summaries[m]["log10_half_width_80"] ** 2) for wi, m in zip(w, names)))
    disagree_var = float(np.mean(between_var_t[active]))
    total_hw = float(np.sqrt(within_var + disagree_var))
    disagree_hw = float(np.sqrt(disagree_var))

    fold_total = float(10.0**total_hw)
    return {
        "pt": pt,
        "lo_50": lo50,
        "hi_50": hi50,
        "lo_80": lo80,
        "hi_80": hi80,
        "weights": {m: float(wi) for m, wi in zip(names, w)},
        "log10_within_hw80": float(np.sqrt(within_var)),
        "log10_disagreement": disagree_hw,
        "log10_total_hw80": total_hw,
        "fold_disagreement": float(10.0**disagree_hw),
        "fold_total_hw80": fold_total,
        "confidence": curve_confidence(fold_total),
    }


def assign_confidence_tiers(
    uq_scores: pd.Series,
    thresholds: Optional[Tuple[float, float]] = None,
    quantiles: Tuple[float, float] = (0.40, 0.75),
    hard_fail: Optional[pd.Series] = None,
) -> pd.Series:
    """Optional display helper mapping UQ scores (lower = better) to ``high`` / ``medium`` / ``low``.

    Prefer :func:`curve_confidence` (continuous ``0.0`` to ``1.0``) as the fundamental model/panel
    output so downstream consumers can choose their own categorical cutoffs.

    Args:
        uq_scores (pd.Series): Uncertainty score per compound/curve (e.g., ``fold_total_hw80``
            or ``log10_total_hw80``). NaN values receive ``low``.
        thresholds (tuple of float, optional): Explicit ``(high_max, medium_max)`` cutoffs.
            When omitted, derived from ``quantiles`` of the non-NaN ``uq_scores``.
        quantiles (tuple of float): ``(q_high, q_medium)`` quantile cutoffs used when
            ``thresholds`` is None. Defaults to ``(0.40, 0.75)`` (top 40% high, next 35% medium).
        hard_fail (pd.Series, optional): Boolean mask of physical plausibility violations
            (e.g., from ``pk_utils.plausibility_flags``); any True entry is forced to ``low``.

    Returns:
        pd.Series: String series of ``"high"``, ``"medium"``, ``"low"`` indexed like ``uq_scores``.
    """
    scores = pd.Series(uq_scores, dtype=float)
    valid = scores.dropna()
    if thresholds is None:
        if valid.empty:
            hi_cut, med_cut = np.nan, np.nan
        else:
            hi_cut = float(np.quantile(valid, quantiles[0]))
            med_cut = float(np.quantile(valid, quantiles[1]))
    else:
        hi_cut, med_cut = float(thresholds[0]), float(thresholds[1])

    tiers = pd.Series("low", index=scores.index, dtype=object)
    tiers[scores <= med_cut] = "medium"
    tiers[scores <= hi_cut] = "high"
    tiers[scores.isna()] = "low"
    if hard_fail is not None:
        fail_mask = pd.Series(hard_fail, index=scores.index).fillna(False).astype(bool)
        tiers[fail_mask] = "low"
    return tiers


def evaluate_selective_uq(
    fold_errors: pd.Series,
    uq_scores: pd.Series,
    coverages: Sequence[float] = (0.15, 0.25, 0.40, 0.60, 0.80, 1.00),
) -> pd.DataFrame:
    """Evaluate selective-prediction ("risk-coverage") accuracy ordered by UQ confidence.

    Sorts rows from lowest to highest ``uq_scores`` and computes accuracy metrics at each
    coverage slice so you can verify that high-confidence predictions actually have lower error.

    Args:
        fold_errors (pd.Series): Observed fold error (>= 1.0) per curve/compound.
        uq_scores (pd.Series): Predicted uncertainty score (lower = higher confidence).
        coverages (Sequence[float]): Fractions in ``(0, 1]`` to evaluate.

    Returns:
        pd.DataFrame: Columns ``coverage``, ``n``, ``max_uq``, ``median_fe``, ``gmfe``,
        ``pct_within_2x``, ``pct_within_3x``. Spearman rank correlation between ``uq_scores``
        and ``fold_errors`` is stored in ``result.attrs["spearman_rho"]``.
    """
    df = pd.DataFrame({"fe": np.asarray(fold_errors, dtype=float), "uq": np.asarray(uq_scores, dtype=float)}).dropna()
    df = df[df["fe"] > 0].sort_values("uq").reset_index(drop=True)
    rho = float(df["uq"].corr(df["fe"], method="spearman")) if len(df) >= 3 else float("nan")

    rows = []
    for frac in coverages:
        n = max(1, int(round(len(df) * frac))) if len(df) else 0
        sub = df.iloc[:n]
        if sub.empty:
            rows.append(
                {
                    "coverage": float(frac),
                    "n": 0,
                    "max_uq": np.nan,
                    "median_fe": np.nan,
                    "gmfe": np.nan,
                    "pct_within_2x": np.nan,
                    "pct_within_3x": np.nan,
                }
            )
            continue
        rows.append(
            {
                "coverage": float(frac),
                "n": int(n),
                "max_uq": float(sub["uq"].iloc[-1]),
                "median_fe": float(sub["fe"].median()),
                "gmfe": float(10.0 ** np.mean(np.log10(sub["fe"]))),
                "pct_within_2x": float((sub["fe"] <= 2.0).mean() * 100.0),
                "pct_within_3x": float((sub["fe"] <= 3.0).mean() * 100.0),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["spearman_rho"] = rho
    return out


def fit_conformal_calibrator(
    oof_df: pd.DataFrame,
    heads: Sequence[str],
    coverage_fn_factory: Callable[[np.ndarray, str], Callable[[float], float]],
    log_heads: Iterable[str] = (),
    bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    logit_heads: Optional[Mapping[str, Tuple[float, float]]] = None,
    scale_range: Tuple[float, float] = (0.35, 2.5),
    n_iter: int = 8,
    metadata: Optional[Mapping[str, Any]] = None,
) -> ConformalBandCalibrator:
    """Fit a :class:`ConformalBandCalibrator` (residual copula + 50%/80% parameter scales).

    Args:
        oof_df (pd.DataFrame): Out-of-fold predictions with ``<head>_obs`` and ``<head>_prediction``.
        heads (Sequence[str]): Ordered head names.
        coverage_fn_factory (Callable): ``factory(corr, band) -> coverage_fn(scale)`` returning
            empirical coverage in ``[0, 1]`` for ``band`` in ``("50", "80")``.
        log_heads (Iterable[str]): Heads stored on a log scale.
        bounds (Mapping, optional): Physical clipping bounds per head.
        logit_heads (Mapping, optional): Bounded heads scaled in logit space.
        scale_range (tuple): ``(lo, hi)`` bisection bracket for parameter-space scales.
        n_iter (int): Bisection iterations per band level. Defaults to 8.
        metadata (Mapping, optional): Extra metadata stored on the calibrator.

    Returns:
        ConformalBandCalibrator: Fitted, JSON-serializable calibrator ready for inference.
    """
    log_tuple = tuple(log_heads)
    corr = fit_residual_copula(oof_df, heads, log_heads=log_tuple)
    s50 = fit_parameter_scale(
        coverage_fn_factory(corr, "50"), target=0.50, lo=scale_range[0], hi=scale_range[1], n_iter=n_iter
    )
    s80 = fit_parameter_scale(
        coverage_fn_factory(corr, "80"), target=0.80, lo=scale_range[0], hi=scale_range[1], n_iter=n_iter
    )
    return ConformalBandCalibrator(
        heads=tuple(heads),
        corr=corr,
        scale_50=s50,
        scale_80=s80,
        log_heads=log_tuple,
        bounds=dict(bounds or {}),
        logit_heads=dict(logit_heads or {}),
        metadata=dict(metadata or {}),
    )


def predict_panel_uq(
    df: pd.DataFrame,
    calibrator: ConformalBandCalibrator,
    eval_fn_factory: Callable[[pd.Series], Callable[[Dict[str, np.ndarray]], np.ndarray]],
    n_samples: int = 400,
    seed: int = 42,
    ref_fold: float = 5.0,
    floor_fraction: float = 0.01,
    hard_fail: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Run calibrated UQ across a batch DataFrame (e.g. ``MetaEndpoint.inference()`` output).

    Args:
        df (pd.DataFrame): One row per compound with ``<head>_pred`` (or ``_prediction``) and
            ``<head>_q_025 .. <head>_q_975`` columns.
        calibrator (ConformalBandCalibrator): Fitted calibrator (e.g. from ``load_from_endpoint``).
        eval_fn_factory (Callable): ``factory(row) -> eval_fn(draws)`` returning the forward curve
            or scalar output for each compound row.
        n_samples (int): Monte Carlo draws per row. Defaults to 400.
        seed (int): Deterministic RNG seed. Defaults to 42.
        ref_fold (float): Reference fold half-width mapped to ``confidence = 0.5``. Defaults to 5.0.
        floor_fraction (float): Active window threshold for ``summarize_band_uq``. Defaults to 0.01.
        hard_fail (pd.Series, optional): Boolean mask indexed like ``df``; True forces ``confidence = 0.0``.

    Returns:
        pd.DataFrame: Indexed like ``df`` with ``pt``, ``cal_lo_50``, ``cal_hi_50``, ``cal_lo_80``,
        ``cal_hi_80``, ``fold_half_width_80``, and continuous ``0.0-1.0`` ``confidence``.
    """
    fail_mask = pd.Series(hard_fail, index=df.index).fillna(False).astype(bool) if hard_fail is not None else None
    records = []
    for idx, row in df.iterrows():
        band = calibrator.predict_band(row, eval_fn_factory(row), n_samples=n_samples, seed=seed)
        summ = summarize_band_uq(band, floor_fraction=floor_fraction)
        is_bad = bool(fail_mask.loc[idx]) if fail_mask is not None else False
        conf = curve_confidence(summ["fold_half_width_80"], ref_fold=ref_fold, hard_fail=is_bad)
        records.append(
            {
                "pt": band["pt"],
                "cal_lo_50": band["cal_lo_50"],
                "cal_hi_50": band["cal_hi_50"],
                "cal_lo_80": band["cal_lo_80"],
                "cal_hi_80": band["cal_hi_80"],
                "fold_half_width_80": summ["fold_half_width_80"],
                "confidence": conf,
            }
        )
    return pd.DataFrame(records, index=df.index)


def predict_blended_uq(
    df: pd.DataFrame,
    calibrators: Mapping[str, ConformalBandCalibrator],
    eval_fn_factories: Mapping[str, Callable[[pd.Series], Callable[[Dict[str, np.ndarray]], np.ndarray]]],
    prior_weights: Optional[Mapping[str, float]] = None,
    n_samples: int = 400,
    seed: int = 42,
    ref_fold: float = 5.0,
    floor_fraction: float = 0.01,
    hard_fail: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Run multi-panel blended UQ across a batch DataFrame (e.g. M1 + M2 ``MetaEndpoint`` outputs).

    Returns:
        pd.DataFrame: Indexed like ``df`` with blended ``pt``, ``lo_50``, ``hi_50``, ``lo_80``,
        ``hi_80``, ``fold_disagreement``, ``fold_total_hw80``, ``weights``, and ``0.0-1.0`` ``confidence``.
    """
    fail_mask = pd.Series(hard_fail, index=df.index).fillna(False).astype(bool) if hard_fail is not None else None
    records = []
    for idx, row in df.iterrows():
        bands = {
            name: cal.predict_band(row, eval_fn_factories[name](row), n_samples=n_samples, seed=seed)
            for name, cal in calibrators.items()
        }
        blended = blend_panel_bands(bands, prior_weights=prior_weights, floor_fraction=floor_fraction)
        is_bad = bool(fail_mask.loc[idx]) if fail_mask is not None else False
        conf = curve_confidence(blended["fold_total_hw80"], ref_fold=ref_fold, hard_fail=is_bad)
        records.append(
            {
                "pt": blended["pt"],
                "lo_50": blended["lo_50"],
                "hi_50": blended["hi_50"],
                "lo_80": blended["lo_80"],
                "hi_80": blended["hi_80"],
                "fold_disagreement": blended["fold_disagreement"],
                "fold_total_hw80": blended["fold_total_hw80"],
                "weights": blended["weights"],
                "confidence": conf,
            }
        )
    return pd.DataFrame(records, index=df.index)
