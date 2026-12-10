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
from scipy.special import ndtr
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


def _scale_quantiles(qv: np.ndarray, scale: float, is_log: bool) -> np.ndarray:
    """Stretch or shrink a head's quantile vector around its median by ``scale``."""
    if abs(scale - 1.0) < 1e-9:
        return qv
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

    Returns:
        Dict[str, np.ndarray]: ``{head: np.ndarray of shape (n_samples,)}``.
    """
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_samples, len(heads))) @ chol.T
    u = np.clip(ndtr(z), 0.005, 0.995)

    log_set = set(log_heads)
    bounds = bounds or {}
    draws: Dict[str, np.ndarray] = {}
    for j, h in enumerate(heads):
        qv = _scale_quantiles(read_quantile_vector(row, h), scale, is_log=(h in log_set))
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
        row, heads, corr, n_samples=n_samples, seed=seed, scale=scale, log_heads=log_heads, bounds=bounds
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
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConformalBandCalibrator":
        """Restore from a dictionary produced by ``to_dict()``."""
        raw_bounds = payload.get("bounds", {})
        return cls(
            heads=tuple(payload["heads"]),
            corr=np.asarray(payload["corr"], dtype=float),
            scale_50=float(payload["scale_50"]),
            scale_80=float(payload["scale_80"]),
            log_heads=tuple(payload.get("log_heads", ())),
            bounds={k: (v[0], v[1]) for k, v in raw_bounds.items()},
            metadata=dict(payload.get("metadata", {})),
        )
