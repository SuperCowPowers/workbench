"""ResidualAnalysis: neighborhood and High Target Gradient (HTG) diagnostics for model predictions.

Given a model's prediction DataFrame (measured target, predicted value, and either a SMILES
column or numeric feature columns), diagnoses *why* the largest residuals occur by inspecting
each compound's local chemical/feature neighborhood:

- ``htg_cliff``: High Target Gradient (activity cliff) — close distinct structural neighbor
  with a steep target jump
- ``duplicate_conflict``: Coincident structure/feature vector carrying a conflicting target
- ``neighbor_outlier``: Tight, self-consistent neighborhood where the model agrees with the
  neighbors while the compound's measured target sits far away (strong curation/label suspect)
- ``isolated_ood``: Low similarity to nearest neighbor — extrapolating into sparse space
- ``model_error``: High residual inside a smooth, well-supported neighborhood (true modeling
  headroom)
"""

from dataclasses import dataclass, field
import logging
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

_log = logging.getLogger("workbench")

# Distance below which two points are coincident (matching TargetLandscape.COINCIDENT_EPS)
COINCIDENT_EPS = 1e-6

# Minimum scored rows required for meaningful neighborhood statistics
MIN_ROWS = 15

# Default standardized residual threshold for flagging a high-residual compound
DEFAULT_HIGH_Z = 2.0


@dataclass
class ResidualAnalysis:
    """Neighborhood and High Target Gradient (HTG) analysis of model prediction residuals.

    Attributes:
        target (str): Measured target column name.
        prediction (str): Predicted value column name.
        key_cols (List[str]): Identifier column(s) carried in row tables.
        log (bool): Whether errors are evaluated as ``log10(pred / true)``.
        space_label (str): Description of the neighbor space (e.g. ``"Morgan count FP (Ruzicka)"``).
        rows (pd.DataFrame): Every scored row with ``error``, ``resid_z``, ``nn_sim``, ``nn_id``,
            ``nn_target``, ``nn_target_diff``, ``htg_score``, ``k_nn_median``, ``k_nn_iqr``,
            and ``category``.
        high_residuals (pd.DataFrame): Subset of flagged high-residual rows sorted by ``|error|``
            descending.
        summary (Dict[str, object]): Scalar summary metrics (counts, enrichment, confidence stats).
        verdict (str): Concise conclusion-first headline summarizing the dominant error driver.
    """

    target: str
    prediction: str
    key_cols: List[str]
    log: bool
    space_label: str
    rows: pd.DataFrame
    high_residuals: pd.DataFrame
    summary: Dict[str, object] = field(default_factory=dict)
    verdict: str = ""

    @property
    def n_rows(self) -> int:
        return int(self.summary.get("n_rows", len(self.rows)))

    @property
    def n_high(self) -> int:
        return int(self.summary.get("n_high", len(self.high_residuals)))

    def summary_text(self) -> str:
        """One concise paragraph explaining what drives the model's largest errors."""
        s = self.summary
        n_high = int(s.get("n_high", 0))
        n_rows = int(s.get("n_rows", 0))
        if n_rows == 0 or n_high == 0:
            return f"All {n_rows:,} scored rows sit within {s.get('high_z', DEFAULT_HIGH_Z):.1f}x residual scale."

        pct = 100.0 * n_high / n_rows
        counts = s.get("counts", {})
        drivers = [
            (counts.get("htg_cliff", 0), "High Target Gradient (activity cliff)"),
            (counts.get("duplicate_conflict", 0), "duplicate target conflict"),
            (counts.get("neighbor_outlier", 0), "neighborhood outlier"),
            (counts.get("isolated_ood", 0), "isolated/OOD chemistry"),
            (counts.get("model_error", 0), "smooth-neighborhood model error"),
        ]
        parts = [f"{cnt:,} {label}" for cnt, label in drivers if cnt > 0]
        lead = (
            f"{n_high:,} of {n_rows:,} rows ({pct:.1f}%) exceed {s.get('high_z', DEFAULT_HIGH_Z):.1f} sigma: "
            + ", ".join(parts)
            + "."
        )

        extras = []
        htg_ratio = s.get("htg_enrichment")
        if htg_ratio is not None and np.isfinite(htg_ratio) and htg_ratio >= 1.3:
            extras.append(f"High-residual rows show {htg_ratio:.1f}x higher median nearest-neighbor target jump (HTG).")
        sim_hi, sim_ok = s.get("median_sim_high"), s.get("median_sim_ok")
        if sim_hi is not None and sim_ok is not None and np.isfinite(sim_hi) and np.isfinite(sim_ok):
            extras.append(f"Median 1-NN similarity is {sim_hi:.2f} on misses vs {sim_ok:.2f} on well-predicted rows.")
        conf_hi, conf_ok = s.get("median_conf_high"), s.get("median_conf_ok")
        if conf_hi is not None and conf_ok is not None and np.isfinite(conf_hi) and np.isfinite(conf_ok):
            extras.append(f"UQ confidence averages {conf_hi:.2f} on misses vs {conf_ok:.2f} on core rows.")
        return " ".join([lead] + extras)


def _find_smiles_col(df: pd.DataFrame, smiles_col: Optional[str]) -> Optional[str]:
    if not smiles_col:
        return None
    if smiles_col in df.columns:
        return smiles_col
    for c in df.columns:
        if str(c).lower() == smiles_col.lower():
            return c
    return None


def _compute_neighbors_fingerprint(work: pd.DataFrame, smiles_col: str, target_col: str, k: int):
    """Compute k-NN distances, similarities, and indices using Workbench's FingerprintProximity."""
    from workbench.algorithms.dataframe.fingerprint_proximity import FingerprintProximity

    sub = pd.DataFrame(
        {
            "_row_idx": np.arange(len(work), dtype=int),
            "smiles": work[smiles_col].values,
            target_col: work[target_col].values,
        }
    )
    prox = FingerprintProximity(sub, id_column="_row_idx", target=target_col)
    kept_idx = prox.df["_row_idx"].to_numpy(dtype=int)
    X = prox._transform_features(prox.df)
    k_eff = min(k + 1, len(prox.df))
    distances, indices = prox.nn.kneighbors(X, n_neighbors=k_eff)
    similarities = np.clip(1.0 - distances, 0.0, 1.0)
    return distances, similarities, indices, kept_idx, "Fingerprint (Morgan count, Ruzicka)"


def _compute_neighbors_features(work: pd.DataFrame, features: List[str], target_col: str, k: int):
    """Compute k-NN distances and similarity proxy using FeatureSpaceProximity."""
    from workbench.algorithms.dataframe.feature_space_proximity import FeatureSpaceProximity

    use_feats = [c for c in features if c in work.columns and pd.api.types.is_numeric_dtype(work[c])]
    if not use_feats:
        return None
    sub = work[[target_col] + use_feats].reset_index(drop=True).copy()
    sub.insert(0, "_row_idx", np.arange(len(sub), dtype=int))
    for c in use_feats:
        med = sub[c].median()
        sub[c] = sub[c].fillna(0.0 if pd.isna(med) else med)

    prox = FeatureSpaceProximity(sub, id_column="_row_idx", features=use_feats, target=target_col)
    kept_idx = prox.df["_row_idx"].to_numpy(dtype=int)
    X = prox._transform_features(prox.df)
    k_eff = min(k + 1, len(prox.df))
    distances, indices = prox.nn.kneighbors(X, n_neighbors=k_eff)
    # Map standardized Euclidean distance smoothly into [0, 1] similarity (scaled by sqrt(d))
    scale = max(np.sqrt(len(use_feats)), 1.0)
    similarities = 1.0 / (1.0 + distances / scale)
    return distances, similarities, indices, kept_idx, f"Feature space ({len(use_feats)} features)"


def residual_analysis(
    df: pd.DataFrame,
    target: str,
    prediction: str = "prediction",
    key: Union[str, List[str], None] = None,
    smiles_col: Optional[str] = "smiles",
    features: Optional[List[str]] = None,
    log: bool = False,
    high_z: float = DEFAULT_HIGH_Z,
    k_neighbors: int = 5,
) -> Optional[ResidualAnalysis]:
    """Run neighborhood & High Target Gradient (HTG) analysis on model prediction residuals.

    Requires either a valid SMILES column in ``df`` or numeric ``features`` columns (and at
    least ``MIN_ROWS`` scored rows); returns ``None`` when neither is present.

    Args:
        df (pd.DataFrame): Prediction DataFrame containing ``target``, ``prediction``, and
            either ``smiles_col`` or ``features``.
        target (str): Measured target column name.
        prediction (str): Predicted value column name. Defaults to ``"prediction"``.
        key (Union[str, List[str], None]): Identifier column(s) for row tables.
        smiles_col (Optional[str]): SMILES column for Morgan count fingerprint proximity.
            Defaults to ``"smiles"``.
        features (Optional[List[str]]): Numeric feature columns for feature-space proximity
            when SMILES is absent.
        log (bool): Evaluate errors as ``log10(pred / true)`` on positive pairs. Defaults to False.
        high_z (float): Standardized residual cutoff for flagging high-residual rows. Defaults to 2.0.
        k_neighbors (int): Number of nearest neighbors for neighborhood consensus. Defaults to 5.

    Returns:
        Optional[ResidualAnalysis]: Populated analysis object, or ``None`` if proximity cannot be built.
    """
    if target not in df.columns or prediction not in df.columns:
        return None

    smiles_resolved = _find_smiles_col(df, smiles_col)
    feat_cols = [c for c in (features or []) if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not smiles_resolved and not feat_cols:
        return None

    key_cols = [key] if isinstance(key, str) else list(key or [])
    key_cols = [c for c in key_cols if c in df.columns]

    # Filter to valid scored rows
    y_true = pd.to_numeric(df[target], errors="coerce")
    y_pred = pd.to_numeric(df[prediction], errors="coerce")
    valid = y_true.notna() & y_pred.notna() & np.isfinite(y_true) & np.isfinite(y_pred)
    if log:
        valid &= (y_true > 0) & (y_pred > 0)
    if smiles_resolved:
        valid &= df[smiles_resolved].notna() & (df[smiles_resolved].astype(str).str.strip() != "")

    work = df.loc[valid].copy().reset_index(drop=True)
    if len(work) < MIN_ROWS:
        return None

    # Ensure a single ID column exists for neighbor lookup
    if key_cols:
        id_col = key_cols[0]
    else:
        id_col = "_row_id"
        work[id_col] = work.index.astype(str)

    # Target space for error & HTG math (log10 values when log=True)
    y_raw = work[target].to_numpy(dtype=float)
    p_raw = work[prediction].to_numpy(dtype=float)
    y_eval = np.log10(y_raw) if log else y_raw
    p_eval = np.log10(p_raw) if log else p_raw
    error = p_eval - y_eval

    # Robust residual scale (MAD-based with RMSE floor)
    abs_err = np.abs(error)
    mad_sigma = 1.4826 * float(np.median(np.abs(error - np.median(error))))
    rmse = float(np.sqrt(np.mean(error**2)))
    sigma = max(mad_sigma, rmse * 0.75, 1e-9)
    resid_z = error / sigma

    # Compute k-NN proximity
    work["_eval_target"] = y_eval
    neighbor_out = None
    if smiles_resolved:
        try:
            neighbor_out = _compute_neighbors_fingerprint(work, smiles_resolved, "_eval_target", k_neighbors)
        except Exception as e:
            _log.warning(f"FingerprintProximity failed during residual_analysis: {e}")
    if neighbor_out is None and feat_cols:
        try:
            neighbor_out = _compute_neighbors_features(work, feat_cols, "_eval_target", k_neighbors)
        except Exception as e:
            _log.warning(f"FeatureSpaceProximity failed during residual_analysis: {e}")
    if neighbor_out is None:
        return None

    distances, similarities, indices, kept_idx, space_label = neighbor_out
    if len(kept_idx) != len(work):
        work = work.iloc[kept_idx].reset_index(drop=True)
        y_raw = y_raw[kept_idx]
        p_raw = p_raw[kept_idx]
        y_eval = y_eval[kept_idx]
        p_eval = p_eval[kept_idx]
        error = error[kept_idx]
        abs_err = abs_err[kept_idx]
        resid_z = resid_z[kept_idx]
    if len(work) < MIN_ROWS:
        return None
    n = len(work)
    ids = work[id_col].astype(str).to_numpy()
    target_range = max(float(np.ptp(y_eval)), sigma, 1e-9)

    nn_dist = np.empty(n, dtype=float)
    nn_sim = np.empty(n, dtype=float)
    nn_id = np.empty(n, dtype=object)
    nn_target_eval = np.empty(n, dtype=float)
    nn_target_raw = np.empty(n, dtype=float)
    k_nn_median_eval = np.empty(n, dtype=float)
    k_nn_iqr_eval = np.empty(n, dtype=float)
    distinct_dist = np.empty(n, dtype=float)
    distinct_diff = np.empty(n, dtype=float)

    for i in range(n):
        row_idx = indices[i]
        row_d = distances[i]
        row_s = similarities[i]
        # Exclude self
        keep = row_idx != i
        nbr_idx = row_idx[keep]
        nbr_d = row_d[keep]
        nbr_s = row_s[keep]
        if len(nbr_idx) == 0:
            nn_dist[i] = 1.0
            nn_sim[i] = 0.0
            nn_id[i] = ""
            nn_target_eval[i] = np.nan
            nn_target_raw[i] = np.nan
            k_nn_median_eval[i] = np.nan
            k_nn_iqr_eval[i] = np.nan
            distinct_dist[i] = 1.0
            distinct_diff[i] = 0.0
            continue

        # Nearest neighbor (may be coincident duplicate)
        nn_dist[i] = float(nbr_d[0])
        nn_sim[i] = float(nbr_s[0])
        nn_id[i] = ids[nbr_idx[0]]
        nn_target_eval[i] = float(y_eval[nbr_idx[0]])
        nn_target_raw[i] = float(y_raw[nbr_idx[0]])

        # k-neighbor target distribution
        nbr_vals = y_eval[nbr_idx[:k_neighbors]]
        k_nn_median_eval[i] = float(np.median(nbr_vals))
        q75, q25 = np.percentile(nbr_vals, [75, 25])
        k_nn_iqr_eval[i] = float(q75 - q25)

        # Nearest *distinct* neighbor for genuine HTG cliff score
        distinct_mask = nbr_d > COINCIDENT_EPS
        if distinct_mask.any():
            d0 = float(nbr_d[distinct_mask][0])
            t0 = float(y_eval[nbr_idx[distinct_mask][0]])
            distinct_dist[i] = d0
            distinct_diff[i] = abs(y_eval[i] - t0)
        else:
            distinct_dist[i] = float(nbr_d[-1])
            distinct_diff[i] = abs(y_eval[i] - float(y_eval[nbr_idx[-1]]))

    nn_target_diff = np.abs(y_eval - nn_target_eval)
    # Normalized High Target Gradient (HTG) score: target jump (fraction of range) per unit distance
    htg_score = (distinct_diff / target_range) / np.maximum(distinct_dist, 0.02)
    htg_p90 = float(np.nanpercentile(htg_score, 90))
    sim_p10 = float(np.nanpercentile(nn_sim, 10))

    # Flag high-residual rows (|resid_z| >= high_z)
    is_high = np.abs(resid_z) >= high_z

    # Classify each high-residual compound into one mutually exclusive diagnostic category
    categories = np.full(n, "ok", dtype=object)
    for i in range(n):
        if not is_high[i]:
            continue
        is_coincident = nn_dist[i] <= COINCIDENT_EPS
        if is_coincident and nn_target_diff[i] >= 0.5 * sigma:
            categories[i] = "duplicate_conflict"
        elif nn_sim[i] < 0.40 or (nn_sim[i] <= sim_p10 and nn_sim[i] < 0.55):
            categories[i] = "isolated_ood"
        elif (
            nn_sim[i] >= 0.60
            and k_nn_iqr_eval[i] <= 1.25 * sigma
            and abs(y_eval[i] - k_nn_median_eval[i]) >= 1.5 * sigma
            and abs(p_eval[i] - k_nn_median_eval[i]) < abs(y_eval[i] - k_nn_median_eval[i]) * 0.75
        ):
            categories[i] = "neighbor_outlier"
        elif nn_sim[i] >= 0.55 and not is_coincident and (distinct_diff[i] >= 1.5 * sigma or htg_score[i] >= htg_p90):
            categories[i] = "htg_cliff"
        else:
            categories[i] = "model_error"

    # Assemble clean rows DataFrame
    out_data: Dict[str, object] = {}
    if key_cols:
        for col in key_cols:
            out_data[col] = work[col].values
    else:
        out_data["index"] = work.index.values

    out_data[target] = y_raw
    out_data[prediction] = p_raw
    err_col = "log10_fold" if log else "error"
    out_data[err_col] = error
    out_data["resid_z"] = resid_z
    out_data["nn_sim"] = nn_sim
    out_data["nn_id"] = nn_id
    out_data["nn_target"] = nn_target_raw
    out_data["nn_target_diff"] = nn_target_diff
    out_data["htg_score"] = htg_score
    out_data["k_nn_median"] = (10**k_nn_median_eval) if log else k_nn_median_eval
    out_data["k_nn_iqr"] = k_nn_iqr_eval
    if "confidence" in work.columns:
        out_data["confidence"] = pd.to_numeric(work["confidence"], errors="coerce").to_numpy()
    if "prediction_std" in work.columns:
        out_data["prediction_std"] = pd.to_numeric(work["prediction_std"], errors="coerce").to_numpy()
    out_data["category"] = categories

    rows_df = pd.DataFrame(out_data)
    high_df = (
        rows_df[rows_df["category"] != "ok"]
        .assign(_abs_err=lambda d: d[err_col].abs())
        .sort_values("_abs_err", ascending=False, kind="stable")
        .drop(columns="_abs_err")
        .reset_index(drop=True)
    )

    counts = rows_df["category"].value_counts().to_dict()
    n_high = len(high_df)
    ok_mask = categories == "ok"
    med_jump_high = float(np.nanmedian(nn_target_diff[is_high])) if is_high.any() else np.nan
    med_jump_ok = float(np.nanmedian(nn_target_diff[ok_mask])) if ok_mask.any() else np.nan
    htg_enrichment = med_jump_high / med_jump_ok if (np.isfinite(med_jump_ok) and med_jump_ok > 1e-9) else np.nan

    med_sim_high = float(np.nanmedian(nn_sim[is_high])) if is_high.any() else np.nan
    med_sim_ok = float(np.nanmedian(nn_sim[ok_mask])) if ok_mask.any() else np.nan

    med_conf_high, med_conf_ok, conf_spearman = None, None, None
    if "confidence" in rows_df.columns:
        conf_vals = rows_df["confidence"].to_numpy(dtype=float)
        if np.isfinite(conf_vals).sum() >= 10:
            if is_high.any() and np.isfinite(conf_vals[is_high]).any():
                med_conf_high = float(np.nanmedian(conf_vals[is_high]))
            if ok_mask.any() and np.isfinite(conf_vals[ok_mask]).any():
                med_conf_ok = float(np.nanmedian(conf_vals[ok_mask]))
            valid_c = np.isfinite(conf_vals) & np.isfinite(abs_err)
            if valid_c.sum() >= 10:
                conf_spearman = float(
                    pd.Series(conf_vals[valid_c]).corr(pd.Series(abs_err[valid_c]), method="spearman")
                )

    # Conclusion-first verdict
    if n_high == 0:
        verdict = "No extreme residuals beyond 2 sigma"
    else:
        cat_labels = {
            "htg_cliff": "HTG activity cliffs",
            "duplicate_conflict": "duplicate target conflicts",
            "neighbor_outlier": "neighborhood label outliers",
            "isolated_ood": "isolated/OOD compounds",
            "model_error": "smooth-neighborhood model errors",
        }
        top_cat = max(cat_labels, key=lambda c: counts.get(c, 0))
        top_cnt = int(counts.get(top_cat, 0))
        top_pct = 100.0 * top_cnt / n_high
        verdict = f"{top_pct:.0f}% of {n_high:,} high residuals trace to {cat_labels[top_cat]}"

    summary = {
        "n_rows": n,
        "n_high": n_high,
        "pct_high": 100.0 * n_high / n,
        "high_z": high_z,
        "sigma": sigma,
        "rmse": rmse,
        "err_col": err_col,
        "counts": {k: int(v) for k, v in counts.items()},
        "median_jump_high": med_jump_high,
        "median_jump_ok": med_jump_ok,
        "htg_enrichment": htg_enrichment,
        "median_sim_high": med_sim_high,
        "median_sim_ok": med_sim_ok,
        "median_conf_high": med_conf_high,
        "median_conf_ok": med_conf_ok,
        "conf_spearman": conf_spearman,
        "space_label": space_label,
    }

    return ResidualAnalysis(
        target=target,
        prediction=prediction,
        key_cols=key_cols if key_cols else ["index"],
        log=log,
        space_label=space_label,
        rows=rows_df,
        high_residuals=high_df,
        summary=summary,
        verdict=verdict,
    )
