"""ModelReadiness: assess whether a dataset is ready for modeling and triage suspect rows.

Uses a small suite of cheap, out-of-fold base models (XGBoost MSE, XGBoost Huber, Ridge)
paired with Workbench's Proximity layer (FingerprintProximity or FeatureSpaceProximity) to
answer two questions before investing in full model training:

1. **Dataset readiness** — Is there a learnable signal (vs. null/Y-scrambling)? If a model
   struggles or collapses to the mean, *why*? (local neighbor noise ceiling, chemical-space
   sparsity, data scarcity via learning curve, unmodeled log scale, extreme outliers
   poisoning MSE, or systematic shifts across metadata slices such as source/project/date.)

2. **Compound triage** — Which specific rows disagree strongly with both the cheap models
   and their structural neighborhood, and what kind of issue is each?
   - ``unit_suspect``: value off by a clean power of 10 (10x / 100x / 1000x)
   - ``label_suspect``: high OOF error inside a tight, self-consistent neighborhood
   - ``noisy_pocket``: high error in a neighborhood whose members also disagree with each other
   - ``sparse_ood``: high error on an isolated compound with low neighbor similarity
   - ``model_miss``: high model error where neighbors agree with the recorded target

Works on any pandas DataFrame (``DataSource.pull_dataframe()`` with a ``smiles`` column,
``FeatureSet.pull_dataframe()`` with numeric ``features``, or a general tabular frame).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, issparse
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, pairwise_distances, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from workbench.algorithms.dataframe.feature_space_proximity import FeatureSpaceProximity
from workbench.algorithms.dataframe.fingerprint_proximity import FingerprintProximity

log = logging.getLogger("workbench")

# Minimum valid target rows required to run 5-fold CV + learning curve probes
MIN_READINESS_ROWS = 25

# Skew threshold matching pandas_utils.LOG_FENCE_SKEW
_LOG_SKEW_THRESHOLD = 2.0

# Scale-gain threshold (in R2) above which log10 is clearly preferred on a positive target
_LOG_GAIN_THRESHOLD = 0.12

# Power-of-10 unit error detection bounds
_POW10_TOL = 0.22
_POW10_CLUSTER_MIN = 3

# Triage thresholds
_HIGH_Z = 3.5
_CLUSTER_UNIT_Z = 2.5
_TIGHT_FP_SIM = 0.50
_TIGHT_FEAT_SIM = 0.35
_CONSISTENT_NBHD_RATIO = 0.75

# Metadata slice shift thresholds
_META_MIN_GROUP_SIZE = 10
_META_MAX_CARDINALITY = 25
_META_WARN_ETA2 = 0.05
_META_INFO_ETA2 = 0.02
_META_INFO_SPAN_SD = 0.30

# Similarity bins for performance breakdown and semivariogram
_SIM_BINS = [(0.0, 0.3, "<0.3"), (0.3, 0.5, "0.3-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 1.01, ">=0.7")]
_VARIOGRAM_BINS = [
    (0.0, 0.25, "<0.25"),
    (0.25, 0.40, "0.25-0.40"),
    (0.40, 0.55, "0.40-0.55"),
    (0.55, 0.70, "0.55-0.70"),
    (0.70, 0.85, "0.70-0.85"),
    (0.85, 1.01, "0.85-1.0"),
]

# Severity sort order matching pandas_utils.SEVERITY_ORDER
_SEVERITY_ORDER = {"warn": 0, "info": 1, "ok": 2}


@dataclass
class ModelReadiness:
    """Output of :func:`model_readiness`: dataset-level readiness diagnostics and row-level triage.

    Attributes:
        target (str): The target column analyzed.
        key_cols (List[str]): Row identifier column(s) (``["index"]`` when none was supplied).
        n_rows (int): Number of valid rows scored.
        log (bool): Whether primary probes were evaluated on ``log10(target)``.
        feature_source (str): ``"features"``, ``"smiles"``, or ``"features+smiles"``.
        probes (pd.DataFrame): One row per cheap base model (``model``, ``scale``, ``r2``,
            ``mae``, ``spearman``, ``pred_std_ratio``).
        xgb_r2 (float): 5-fold OOF R² of XGBoost (MSE) on the active scale.
        xgb_spearman (float): 5-fold OOF Spearman rank correlation of XGBoost (MSE).
        huber_r2 (float): 5-fold OOF R² of XGBoost (Pseudo-Huber) on the active scale.
        huber_spearman (float): 5-fold OOF Spearman correlation of XGBoost (Pseudo-Huber).
        ridge_r2 (float): 5-fold OOF R² of standardized Ridge regression on the active scale.
        knn_r2 (float): Leave-one-out distance-weighted kNN R² from Proximity.
        alt_scale_r2 (Optional[float]): XGBoost OOF R² on the alternate scale (``log10`` when
            active is linear, or linear when active is ``log10``); ``None`` when target has
            non-positive values.
        pred_std_ratio (float): ``std(oof_xgb) / std(y)``; values well below 0.5 indicate
            predictions collapsing toward the mean.
        y_scramble_r2 (float): Mean 5-fold CV R² across Y-scrambled permutations.
        y_scramble_max (float): Max 5-fold CV R² across Y-scrambled permutations.
        learning_curve (pd.DataFrame): Subsampled CV R² (``fraction``, ``n``, ``r2``, ``r2_std``).
        nn1_spearman (float): Spearman correlation between each row's target and its 1-NN's target.
        local_sd (float): Pooled 1-NN local target SD, ``sqrt(mean((y_i - y_nn)^2) / 2)``.
        global_sd (float): Global target SD on the active scale.
        median_similarity (float): Median nearest-neighbor similarity.
        p10_similarity (float): 10th-percentile nearest-neighbor similarity.
        has_chemical_similarity (bool): ``True`` when chemical Tanimoto/Ruzicka similarity was used.
        by_similarity (pd.DataFrame): Performance broken out by NN similarity bin.
        metadata_shifts (pd.DataFrame): Columns whose OOF residuals shift systematically across groups.
        power10_counts (Dict[str, int]): Counts of tight power-of-10 ratio hits (e.g. ``{"10^-2": 42}``).
        rows (pd.DataFrame): Per-row OOF predictions, neighborhood context, and triage category.
        findings (pd.DataFrame): Synthesized findings (``check``, ``column``, ``severity``,
            ``count``, ``value``, ``detail``), worst first.
    """

    target: str
    key_cols: List[str]
    n_rows: int
    log: bool
    feature_source: str
    probes: pd.DataFrame
    xgb_r2: float
    xgb_spearman: float
    huber_r2: float
    huber_spearman: float
    ridge_r2: float
    knn_r2: float
    alt_scale_r2: Optional[float]
    pred_std_ratio: float
    y_scramble_r2: float
    y_scramble_max: float
    learning_curve: pd.DataFrame
    nn1_spearman: float
    local_sd: float
    global_sd: float
    median_similarity: float
    p10_similarity: float
    has_chemical_similarity: bool
    by_similarity: pd.DataFrame
    metadata_shifts: pd.DataFrame
    power10_counts: Dict[str, int] = field(default_factory=dict)
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    findings: pd.DataFrame = field(default_factory=pd.DataFrame)
    variogram: pd.DataFrame = field(default_factory=pd.DataFrame)
    grouped_by: Optional[List[str]] = None

    @property
    def local_r2_ceiling(self) -> float:
        """Empirical upper bound on R² implied by nearest-neighbor variance: ``1 - (local_sd / global_sd)^2``.

        Returns ``NaN`` when local neighbor variance meets or exceeds global variance.
        """
        if not np.isfinite(self.local_sd) or not np.isfinite(self.global_sd) or self.global_sd <= 0:
            return float("nan")
        ratio = self.local_sd / self.global_sd
        return float(1.0 - ratio**2) if ratio < 1.0 else float("nan")

    @property
    def local_noise_ratio(self) -> float:
        """Ratio of 1-NN local SD to global target SD (0 = perfectly smooth, >=1 = pure local noise)."""
        if not np.isfinite(self.local_sd) or not np.isfinite(self.global_sd) or self.global_sd <= 0:
            return float("nan")
        return float(self.local_sd / self.global_sd)

    @property
    def learning_slope(self) -> float:
        """Gain in CV R² from 50% to 100% of the dataset; ``NaN`` if learning curve is empty."""
        lc = self.learning_curve
        if lc.empty or len(lc) < 2:
            return float("nan")
        mid = lc[lc["fraction"] == 0.5]
        end = lc[lc["fraction"] == 1.0]
        if mid.empty or end.empty:
            return float(lc["r2"].iloc[-1] - lc["r2"].iloc[0])
        return float(end["r2"].iloc[0] - mid["r2"].iloc[0])

    @property
    def suspects(self) -> pd.DataFrame:
        """High-confidence suspect rows (``unit_suspect`` and ``label_suspect``), worst ``oof_z`` first."""
        if self.rows.empty:
            return self.rows
        return self.rows[self.rows["category"].isin(("unit_suspect", "label_suspect"))].reset_index(drop=True)

    @property
    def flagged(self) -> pd.DataFrame:
        """All non-``ok`` rows (suspects, noisy pockets, sparse OOD, model misses), worst ``oof_z`` first."""
        if self.rows.empty:
            return self.rows
        return self.rows[self.rows["category"] != "ok"].reset_index(drop=True)

    @property
    def best_probe_r2(self) -> float:
        """Highest CV R² across the active-scale cheap models (XGBoost MSE/Huber, Ridge, kNN)."""
        vals = [v for v in (self.xgb_r2, self.huber_r2, self.ridge_r2, self.knn_r2) if np.isfinite(v)]
        return float(max(vals)) if vals else float("nan")

    @property
    def has_warnings(self) -> bool:
        """Whether any readiness finding carries ``warn`` severity."""
        return bool(not self.findings.empty and (self.findings["severity"] == "warn").any())

    @property
    def verdict(self) -> str:
        """Short one-line headline summarizing model readiness."""
        best = self.best_probe_r2
        scale_note = " (log10)" if self.log else ""
        if np.isfinite(self.xgb_r2) and self.xgb_r2 < 0.05:
            if (
                self.alt_scale_r2 is not None
                and not self.log
                and self.alt_scale_r2 - self.xgb_r2 >= _LOG_GAIN_THRESHOLD
            ):
                return f"collapses on linear scale (R² {self.xgb_r2:.2f}), log10 lifts R² to {self.alt_scale_r2:.2f}"
            if self.huber_r2 - self.xgb_r2 >= 0.20 or self.huber_spearman - self.xgb_spearman >= 0.15:
                return f"MSE collapses (R² {self.xgb_r2:.2f}) — extreme outliers poison squared loss"
        if not np.isfinite(best) or best <= max(0.05, self.y_scramble_max + 0.05):
            return f"collapses toward the mean (best R² {best:.2f}{scale_note})"
        if best < 0.35:
            ceil = f", local ceiling {self.local_r2_ceiling:.2f}" if np.isfinite(self.local_r2_ceiling) else ""
            return f"weak signal (best R² {best:.2f}{scale_note}{ceil})"
        if best < 0.65:
            return f"moderate signal (best R² {best:.2f}{scale_note})"
        return f"strong signal (XGB R² {self.xgb_r2:.2f}{scale_note})"

    def summary_text(self) -> str:
        """Plain-English paragraph explaining what enables or limits predictability."""
        scale = "log10 " if self.log else ""
        cv_desc = f"5-fold grouped CV (by {', '.join(self.grouped_by)})" if self.grouped_by else "5-fold cheap models"
        parts = [
            f"Over {self.n_rows:,} rows ({self.feature_source}), {cv_desc} on {scale}{self.target} "
            f"reach XGBoost R² {self.xgb_r2:.2f} (Huber {self.huber_r2:.2f}, Ridge {self.ridge_r2:.2f}, "
            f"kNN {self.knn_r2:.2f}; Spearman {self.xgb_spearman:.2f}) against a Y-scrambled baseline of "
            f"{self.y_scramble_r2:.2f}."
        ]
        if np.isfinite(self.local_r2_ceiling):
            parts.append(
                f"Nearest neighbors disagree by a local SD of {self.local_sd:.3g} against a global SD of "
                f"{self.global_sd:.3g} (ratio {self.local_noise_ratio:.2f}), implying a local R² ceiling "
                f"around {self.local_r2_ceiling:.2f}."
            )
        elif np.isfinite(self.local_sd):
            parts.append(
                f"Nearest neighbors disagree by a local SD of {self.local_sd:.3g}, matching or exceeding the "
                f"global SD ({self.global_sd:.3g}), so local variance leaves no headroom for a 2D model."
            )
        notes = []
        if self.huber_r2 - self.xgb_r2 >= 0.15 or self.huber_spearman - self.xgb_spearman >= 0.15:
            notes.append(
                f"Huber loss outperforms MSE (R² {self.huber_r2:.2f} vs {self.xgb_r2:.2f}, "
                f"Spearman {self.huber_spearman:.2f} vs {self.xgb_spearman:.2f}), showing extreme outliers "
                f"are distorting squared error."
            )
        if self.alt_scale_r2 is not None and not self.log and self.alt_scale_r2 - self.xgb_r2 >= _LOG_GAIN_THRESHOLD:
            notes.append(f"Modeling on log10({self.target}) raises XGBoost R² to {self.alt_scale_r2:.2f}.")
        if self.has_chemical_similarity and self.median_similarity < 0.40:
            notes.append(
                f"Chemical space is sparse (median 1-NN similarity {self.median_similarity:.2f}, "
                f"p10 {self.p10_similarity:.2f}), so folds extrapolate heavily."
            )
        if np.isfinite(self.learning_slope) and self.learning_slope >= 0.08:
            notes.append(
                f"The learning curve is still climbing (+{self.learning_slope:.2f} R² from 50% to 100% of N), "
                f"so additional compounds should improve performance."
            )
        if not self.metadata_shifts.empty:
            top = self.metadata_shifts.iloc[0]
            notes.append(
                f"Residuals shift across '{top['column']}' (eta² {top['eta2']:.2f}; worst group "
                f"'{top['worst_group']}' off by {top['worst_shift']:+.3g})."
            )
        if notes:
            parts.append(" ".join(notes))
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Feature extraction & cheap base models
# ---------------------------------------------------------------------------


def _smiles_to_features(smiles_series: pd.Series, n_bits: int = 1024) -> Tuple[csr_matrix, np.ndarray]:
    """Compute Morgan count fingerprints + 7 fast RDKit physchem descriptors from SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    RDLogger.DisableLog("rdApp.warning")
    gen = GetMorganGenerator(radius=2, fpSize=n_bits)
    rows, cols, vals = [], [], []
    physchem = np.full((len(smiles_series), 7), np.nan, dtype=np.float32)
    valid = np.zeros(len(smiles_series), dtype=bool)

    for i, smi in enumerate(smiles_series):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid[i] = True
        fp = gen.GetCountFingerprint(mol)
        for k, v in fp.GetNonzeroElements().items():
            rows.append(i)
            cols.append(k)
            vals.append(v)
        physchem[i] = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
        ]

    fp_mat = csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(smiles_series), n_bits))
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    X = hstack([fp_mat, csr_matrix(physchem)], format="csr")
    return X, valid


def _make_folds(
    n: int, n_splits: int = 5, groups: Optional[np.ndarray] = None, seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build CV train/val index splits, grouping by `groups` when repeated keys exist."""
    idx = np.arange(n)
    if groups is not None:
        uniq = np.unique(groups)
        if len(uniq) >= 2:
            splits = min(n_splits, len(uniq))
            # Deterministically shuffle group order so GroupKFold isn't sensitive to input row ordering
            perm = np.random.default_rng(seed).permutation(len(uniq))
            rank_map = {g: int(r) for g, r in zip(uniq, perm)}
            shuffled_groups = np.array([rank_map[g] for g in groups], dtype=int)
            return list(GroupKFold(n_splits=splits).split(idx, groups=shuffled_groups))
    splits = min(n_splits, max(2, n // 5))
    return list(KFold(n_splits=splits, shuffle=True, random_state=seed).split(idx))


def _cv_xgb(
    X,
    y: np.ndarray,
    objective: str = "reg:squarederror",
    n_splits: int = 5,
    n_estimators: int = 140,
    max_depth: int = 5,
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Out-of-fold predictions from a fast XGBoost regressor."""
    oof = np.empty(len(y), dtype=float)
    for tr, va in _make_folds(len(y), n_splits=n_splits, groups=groups, seed=seed):
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective=objective,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        )
        model.fit(X[tr], y[tr])
        oof[va] = model.predict(X[va])
    return oof


def _cv_ridge(X, y: np.ndarray, n_splits: int = 5, seed: int = 42, groups: Optional[np.ndarray] = None) -> np.ndarray:
    """Out-of-fold predictions from standardized Ridge regression (handles dense & sparse X)."""
    oof = np.empty(len(y), dtype=float)
    sparse_x = issparse(X)
    if not sparse_x:
        # Median-impute NaN/Inf once for linear model stability
        X_clean = np.asarray(X, dtype=float).copy()
        bad = ~np.isfinite(X_clean)
        if bad.any():
            col_med = np.nanmedian(np.where(bad, np.nan, X_clean), axis=0)
            col_med = np.where(np.isfinite(col_med), col_med, 0.0)
            X_clean[bad] = np.take(col_med, np.where(bad)[1])
    else:
        X_clean = X

    alpha = 10.0 if X_clean.shape[1] > 100 else 1.0
    for tr, va in _make_folds(len(y), n_splits=n_splits, groups=groups, seed=seed):
        scaler = StandardScaler(with_mean=not sparse_x)
        X_tr = scaler.fit_transform(X_clean[tr])
        X_va = scaler.transform(X_clean[va])
        model = Ridge(alpha=alpha, random_state=seed)
        model.fit(X_tr, y[tr])
        oof[va] = model.predict(X_va)
    return oof


def _knn_loo(prox, y: np.ndarray, group_keys: Optional[np.ndarray] = None, k: int = 5) -> Dict[str, np.ndarray]:
    """Leave-one-out kNN stats from a Workbench Proximity instance.

    When ``group_keys`` is provided (e.g. a table with repeated compound IDs), rows carrying
    the same key are excluded from each other's neighborhood when distinct neighbors exist so
    local neighbor statistics reflect structural neighbors rather than replicate copies.
    """
    n = len(y)
    # Query extra neighbors when keys repeat so we can skip same-key replicates cleanly
    extra = 1
    if group_keys is not None:
        max_reps = int(pd.Series(group_keys).value_counts().max())
        extra = min(max_reps, max(1, n - k))
    k_query = min(k + extra, n)

    X_p = prox._transform_features(prox.df)
    dists, idxs = prox.nn.kneighbors(X_p, n_neighbors=k_query)

    k_eff = min(k, n - 1)
    nn_dist = np.empty((n, k_eff), dtype=float)
    nn_idx = np.empty((n, k_eff), dtype=int)

    for i in range(n):
        row_i = idxs[i]
        row_d = dists[i]
        not_self = row_i != i
        if group_keys is not None:
            diff_key = not_self & (group_keys[row_i] != group_keys[i])
            picked = np.where(diff_key)[0]
            if len(picked) < k_eff:
                # Fall back to any non-self rows if fewer than k_eff distinct-key neighbors exist
                picked = np.where(not_self)[0]
        else:
            picked = np.where(not_self)[0]
        picked = picked[:k_eff]
        nn_idx[i] = row_i[picked]
        nn_dist[i] = row_d[picked]

    nn_y = y[nn_idx]
    is_fp = hasattr(prox, "_add_similarity_column")
    nn1_dist = nn_dist[:, 0]
    if is_fp:
        nn1_sim = np.clip(1.0 - nn1_dist, 0.0, 1.0)
    else:
        med_d = float(np.median(nn1_dist))
        nn1_sim = np.exp(-nn1_dist / (med_d + 1e-9)) if med_d > 0 else np.ones(n, dtype=float)

    weights = 1.0 / (nn_dist + 1e-3)
    knn_pred = (weights * nn_y).sum(axis=1) / weights.sum(axis=1)
    neighbor_median = np.median(nn_y, axis=1)
    # Robust neighborhood spread (scaled MAD) so one corrupted neighbor doesn't mask a tight pocket
    if k_eff > 1:
        neighbor_spread = 1.4826 * np.median(np.abs(nn_y - neighbor_median[:, None]), axis=1)
    else:
        neighbor_spread = np.zeros(n, dtype=float)

    return {
        "nn1_dist": nn1_dist,
        "nn1_sim": nn1_sim,
        "nn1_target": nn_y[:, 0],
        "nn1_diff": np.abs(y - nn_y[:, 0]),
        "knn_pred": knn_pred,
        "neighbor_median": neighbor_median,
        "neighbor_spread": neighbor_spread,
    }


def _compute_variogram(
    prox,
    y: np.ndarray,
    y_std: float,
    nn1_dist: np.ndarray,
    group_keys: Optional[np.ndarray] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Empirical semivariogram: distinct-compound target SD vs. similarity bin.

    Measures ``sqrt(mean((y_i - y_j)^2) / 2)`` across similarity bands so values sit on the
    exact same scale as ``global_sd`` and ``NoiseFloor.sd``. Excludes same-key replicate pairs
    so replicate noise stays cleanly separated from structural neighborhood smoothness.
    """
    cols = ["bin", "sim_low", "sim_high", "sim_mid", "n_pairs", "sd", "mad_sd", "implied_r2"]
    n = len(y)
    if n < 10 or y_std <= 0:
        return pd.DataFrame(columns=cols)

    is_fp = hasattr(prox, "_add_similarity_column")
    X_p = prox._transform_features(prox.df)
    med_d = float(np.median(nn1_dist)) if not is_fp else 1.0

    def _to_sim(d: np.ndarray) -> np.ndarray:
        if is_fp:
            return np.clip(1.0 - d, 0.0, 1.0)
        return np.exp(-d / (med_d + 1e-9)) if med_d > 0 else np.ones_like(d, dtype=float)

    if n <= 1500:
        if is_fp and hasattr(prox.nn, "pairwise_ruzicka_matrix"):
            D = prox.nn.pairwise_ruzicka_matrix()
        elif is_fp:
            D = pairwise_distances(np.asarray(X_p, dtype=bool), metric="jaccard")
        else:
            D = pairwise_distances(X_p)
        iu, ju = np.triu_indices(n, k=1)
        sims = _to_sim(D[iu, ju])
    else:
        # Large N: combine top-k local neighbors with a random 450-row pairwise sample for distant bins
        k_var = min(50, n)
        dists, idxs = prox.nn.kneighbors(X_p, n_neighbors=k_var)
        row_ids = np.repeat(np.arange(n), k_var)
        col_ids = idxs.ravel()
        d_local = dists.ravel()
        keep = row_ids != col_ids
        a = np.minimum(row_ids[keep], col_ids[keep])
        b = np.maximum(row_ids[keep], col_ids[keep])
        s_loc = _to_sim(d_local[keep])

        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(n, size=min(n, 450), replace=False))
        X_sub = X_p[sub]
        if is_fp and hasattr(prox.nn, "pairwise_ruzicka_matrix"):
            D_sub = prox.nn.pairwise_ruzicka_matrix(X_sub)
            D_sub = D_sub[:, sub]
        elif is_fp:
            D_sub = pairwise_distances(np.asarray(X_sub, dtype=bool), metric="jaccard")
        else:
            D_sub = pairwise_distances(X_sub)
        si, sj = np.triu_indices(len(sub), k=1)
        a_all = np.concatenate([a, sub[si]])
        b_all = np.concatenate([b, sub[sj]])
        s_all = np.concatenate([s_loc, _to_sim(D_sub[si, sj])])
        # Deduplicate unordered pairs (a < b)
        pair_code = a_all.astype(np.int64) * n + b_all.astype(np.int64)
        _, uniq_idx = np.unique(pair_code, return_index=True)
        iu, ju, sims = a_all[uniq_idx], b_all[uniq_idx], s_all[uniq_idx]

    if group_keys is not None:
        distinct = group_keys[iu] != group_keys[ju]
        iu, ju, sims = iu[distinct], ju[distinct], sims[distinct]

    if len(iu) == 0:
        return pd.DataFrame(columns=cols)

    dy = y[iu] - y[ju]
    rows = []
    for lo, hi, lbl in _VARIOGRAM_BINS:
        m = (sims >= lo) & (sims < hi)
        cnt = int(m.sum())
        if cnt < 5:
            continue
        dy_m = dy[m]
        sd = float(np.sqrt(np.mean(dy_m**2) / 2.0))
        mad_sd = float(1.4826 * np.median(np.abs(dy_m)) / np.sqrt(2.0))
        ratio = sd / y_std
        imp_r2 = float(1.0 - ratio**2) if ratio < 1.0 else float("nan")
        rows.append(
            {
                "bin": lbl,
                "sim_low": lo,
                "sim_high": min(hi, 1.0),
                "sim_mid": float(np.mean(sims[m])),
                "n_pairs": cnt,
                "sd": sd,
                "mad_sd": mad_sd,
                "implied_r2": imp_r2,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation returning NaN cleanly on constant vectors."""
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    val = spearmanr(a, b).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _probe_row(name: str, scale: str, y: np.ndarray, pred: np.ndarray, y_std: float) -> dict:
    return {
        "model": name,
        "scale": scale,
        "r2": float(r2_score(y, pred)) if y_std > 0 else float("nan"),
        "mae": float(mean_absolute_error(y, pred)),
        "spearman": _safe_spearman(y, pred),
        "pred_std_ratio": float(np.std(pred) / y_std) if y_std > 0 else float("nan"),
    }


def _is_target_bin_column(y: np.ndarray, grp: pd.Series) -> bool:
    """True when a categorical column partitions `y` into nearly disjoint value bands (e.g. `solubility_class`)."""
    s = pd.Series(y).groupby(grp)
    stats = s.agg(q05=lambda v: np.percentile(v, 5), q95=lambda v: np.percentile(v, 95), mean="mean", n="size")
    stats = stats[stats["n"] >= _META_MIN_GROUP_SIZE].sort_values("mean")
    if len(stats) < 2:
        return False
    # If every consecutive pair of groups is non-overlapping between their 95th and 5th percentiles, it's a target bin
    return bool((stats["q95"].iloc[:-1].to_numpy() <= stats["q05"].iloc[1:].to_numpy()).all())


def _metadata_shift_audit(
    df: pd.DataFrame,
    y: np.ndarray,
    residuals: np.ndarray,
    y_std: float,
    exclude_cols: set,
    metadata_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Test whether OOF residuals shift systematically across metadata groups or years."""
    columns = ["column", "eta2", "span_sd", "worst_group", "worst_shift", "worst_n", "group_summary"]
    if y_std <= 0 or len(df) < 2 * _META_MIN_GROUP_SIZE:
        return pd.DataFrame(columns=columns)

    candidates: List[Tuple[str, pd.Series, bool]] = []
    explicit = set(metadata_cols or [])

    for col in df.columns:
        if col in exclude_cols:
            continue
        series = df[col]
        # Explicit metadata column
        if col in explicit:
            if pd.api.types.is_datetime64_any_dtype(series):
                candidates.append((f"{col} (year)", series.dt.year.astype("Int64").astype(str), True))
            else:
                candidates.append((col, series.astype(object).fillna("NA").astype(str), True))
            continue
        # Auto-detect date columns -> year
        if pd.api.types.is_datetime64_any_dtype(series):
            years = series.dt.year.dropna()
            if 2 <= years.nunique() <= _META_MAX_CARDINALITY:
                candidates.append((f"{col} (year)", series.dt.year.astype("Int64").astype(str), False))
            continue
        if "date" in col.lower() and (series.dtype == "object" or pd.api.types.is_string_dtype(series)):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.7 and 2 <= parsed.dt.year.nunique() <= _META_MAX_CARDINALITY:
                candidates.append((f"{col} (year)", parsed.dt.year.astype("Int64").astype(str), False))
                continue
        # Auto-detect low-cardinality categorical / string columns
        if (
            series.dtype == "object"
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            nunique = series.nunique(dropna=True)
            if 2 <= nunique <= _META_MAX_CARDINALITY:
                candidates.append((col, series.astype(object).fillna("NA").astype(str), False))

    rows = []
    resid_s = pd.Series(residuals)
    for col_name, grp, is_explicit in candidates:
        grp = grp.reset_index(drop=True)
        vc = grp.value_counts()
        valid_grps = vc[vc >= _META_MIN_GROUP_SIZE].index
        if len(valid_grps) < 2:
            continue
        if not is_explicit and _is_target_bin_column(y, grp):
            continue
        sub_mask = grp.isin(valid_grps).to_numpy()
        means = resid_s.groupby(grp).mean().loc[valid_grps]
        gmeans = resid_s.groupby(grp).transform("mean").to_numpy()[sub_mask]
        total_var = float(np.var(residuals[sub_mask]))
        eta2 = float(np.var(gmeans) / total_var) if total_var > 0 else 0.0
        span_sd = float((means.max() - means.min()) / y_std)
        if eta2 >= _META_INFO_ETA2 or span_sd >= _META_INFO_SPAN_SD:
            worst = means.abs().idxmax()
            ordered = means.sort_values()
            summary = ", ".join(f"{k}: {v:+.2g} (n={int(vc.loc[k])})" for k, v in ordered.items())
            rows.append(
                {
                    "column": col_name,
                    "eta2": round(eta2, 4),
                    "span_sd": round(span_sd, 3),
                    "worst_group": str(worst),
                    "worst_shift": float(means.loc[worst]),
                    "worst_n": int(vc.loc[worst]),
                    "group_summary": summary,
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("eta2", ascending=False).reset_index(drop=True)


def _detect_power10(actual_raw: np.ndarray, expected_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Compute log10(actual/expected) and identify tight power-of-10 hits and cluster counts."""
    n = len(actual_raw)
    pos = (actual_raw > 0) & (expected_raw > 0) & np.isfinite(actual_raw) & np.isfinite(expected_raw)
    log_ratio = np.full(n, np.nan, dtype=float)
    log_ratio[pos] = np.log10(actual_raw[pos] / expected_raw[pos])
    nearest_k = np.round(log_ratio)
    tight = pos & (np.abs(nearest_k) >= 1) & (np.abs(nearest_k) <= 4) & (np.abs(log_ratio - nearest_k) <= _POW10_TOL)
    counts: Dict[str, int] = {}
    for k in (-3, -2, -1, 1, 2, 3):
        c = int((tight & (nearest_k == k)).sum())
        if c:
            counts[f"10^{k:+d}"] = c
    return tight, log_ratio, counts


def _synthesize_findings(mr: ModelReadiness) -> pd.DataFrame:
    """Synthesize dataset-level and compound-level readiness findings in DataQuality schema."""
    findings = []

    def add(check: str, severity: str, count, value: str, detail: str, column: Optional[str] = None):
        findings.append(
            {
                "check": check,
                "column": column or mr.target,
                "severity": severity,
                "count": count,
                "value": value,
                "detail": detail,
            }
        )

    best = mr.best_probe_r2
    # 1. Signal strength vs Y-scrambling
    if not np.isfinite(best) or best <= max(0.05, mr.y_scramble_max + 0.05):
        add(
            "signal",
            "warn",
            pd.NA,
            f"R² {best:.2f} (scram {mr.y_scramble_r2:.2f})",
            "cheap models collapse toward the mean — indistinguishable from Y-scrambled noise",
        )
    elif best < 0.35:
        add(
            "signal",
            "info",
            pd.NA,
            f"R² {best:.2f} (rho {mr.xgb_spearman:.2f})",
            "weak but real structural signal above Y-scrambling",
        )
    else:
        add(
            "signal",
            "ok",
            pd.NA,
            f"R² {best:.2f} (rho {mr.xgb_spearman:.2f})",
            "clear learnable signal across cheap base models",
        )

    # 2. Outlier-poisoned MSE loss
    if (
        np.isfinite(mr.huber_r2)
        and np.isfinite(mr.xgb_r2)
        and (mr.huber_r2 - mr.xgb_r2 >= 0.15 or mr.huber_spearman - mr.xgb_spearman >= 0.15)
    ):
        add(
            "outlier_loss",
            "warn",
            pd.NA,
            f"Huber R² {mr.huber_r2:.2f} vs MSE {mr.xgb_r2:.2f}",
            "extreme target outliers distort squared error — inspect suspect rows or use robust loss/log scale",
        )

    # 3. Scale gain (linear vs log10)
    if mr.alt_scale_r2 is not None and np.isfinite(mr.alt_scale_r2) and np.isfinite(mr.xgb_r2):
        if not mr.log and mr.alt_scale_r2 - mr.xgb_r2 >= _LOG_GAIN_THRESHOLD:
            add(
                "scale_gain",
                "warn",
                pd.NA,
                f"log10 R² {mr.alt_scale_r2:.2f} vs linear {mr.xgb_r2:.2f}",
                "modeling on log10(target) unlocks substantially stronger predictability",
            )
        elif mr.log and mr.xgb_r2 - mr.alt_scale_r2 >= _LOG_GAIN_THRESHOLD:
            add(
                "scale_gain",
                "info",
                pd.NA,
                f"log10 R² {mr.xgb_r2:.2f} vs linear {mr.alt_scale_r2:.2f}",
                "evaluated on log10 scale — outperforms linear scale cleanly",
            )

    # 4. Local neighbor variance ceiling
    if not np.isfinite(mr.local_r2_ceiling):
        add(
            "local_noise",
            "warn",
            pd.NA,
            f"local SD {mr.local_sd:.3g} >= global {mr.global_sd:.3g}",
            "nearest neighbors disagree as much as the whole dataset — no local R² headroom",
        )
    elif mr.local_r2_ceiling < 0.40:
        add(
            "local_noise",
            "warn",
            pd.NA,
            f"ceiling R² ~{mr.local_r2_ceiling:.2f} (ratio {mr.local_noise_ratio:.2f})",
            "high local neighbor variance relative to target spread caps achievable R²",
        )
    elif mr.local_r2_ceiling < 0.60:
        add(
            "local_noise",
            "info",
            pd.NA,
            f"ceiling R² ~{mr.local_r2_ceiling:.2f} (ratio {mr.local_noise_ratio:.2f})",
            "moderate local neighbor variance limits achievable R²",
        )

    # 5. Chemical-space sparsity
    if mr.has_chemical_similarity and np.isfinite(mr.median_similarity):
        if mr.median_similarity < 0.40:
            add(
                "sparsity",
                "warn",
                pd.NA,
                f"median NN sim {mr.median_similarity:.2f} (p10 {mr.p10_similarity:.2f})",
                "sparse chemical space — most compounds lack close structural neighbors",
            )
        elif mr.median_similarity < 0.55:
            add(
                "sparsity",
                "info",
                pd.NA,
                f"median NN sim {mr.median_similarity:.2f} (p10 {mr.p10_similarity:.2f})",
                "moderately diverse chemical space",
            )

    # 6. Learning curve (data-limited)
    if np.isfinite(mr.learning_slope) and mr.learning_slope >= 0.08:
        add(
            "data_limited",
            "info",
            pd.NA,
            f"+{mr.learning_slope:.2f} R² (50%->100% N)",
            "learning curve is still climbing — collecting more compounds should improve accuracy",
        )

    # 7. Metadata residual shifts
    for _, row in mr.metadata_shifts.iterrows():
        sev = "warn" if row["eta2"] >= _META_WARN_ETA2 or row["span_sd"] >= 0.50 else "info"
        add(
            "metadata_shift",
            sev,
            int(row["worst_n"]),
            f"eta² {row['eta2']:.2f} ({row['worst_group']}: {row['worst_shift']:+.3g})",
            f"OOF residuals shift systematically across {row['column']} groups",
            column=str(row["column"]),
        )

    # 8. Compound-level triage counts
    if not mr.rows.empty:
        counts = mr.rows["category"].value_counts()
        n_unit = int(counts.get("unit_suspect", 0))
        if n_unit:
            clusters = ", ".join(f"{k}: {v}" for k, v in mr.power10_counts.items() if v >= _POW10_CLUSTER_MIN)
            extra = f" (clusters: {clusters})" if clusters else ""
            add(
                "unit_suspect",
                "warn",
                n_unit,
                f"{n_unit} ({100 * n_unit / mr.n_rows:.1f}%)",
                f"target off by a power of 10 from model and neighbors{extra}",
            )
        n_label = int(counts.get("label_suspect", 0))
        if n_label:
            add(
                "label_suspect",
                "warn",
                n_label,
                f"{n_label} ({100 * n_label / mr.n_rows:.1f}%)",
                "high OOF residual inside a tight, self-consistent neighborhood",
            )
        n_pocket = int(counts.get("noisy_pocket", 0))
        if n_pocket:
            add(
                "noisy_pocket",
                "info",
                n_pocket,
                f"{n_pocket} ({100 * n_pocket / mr.n_rows:.1f}%)",
                "high residual where close neighbors also disagree with each other",
            )
        n_ood = int(counts.get("sparse_ood", 0))
        if n_ood:
            add(
                "sparse_ood",
                "info",
                n_ood,
                f"{n_ood} ({100 * n_ood / mr.n_rows:.1f}%)",
                "high residual on isolated chemistry — unsupported, not necessarily bad data",
            )

    df = pd.DataFrame(findings, columns=["check", "column", "severity", "count", "value", "detail"])
    df["count"] = df["count"].astype("Int64")
    order = df["severity"].map(_SEVERITY_ORDER)
    return df.loc[order.sort_values(kind="stable").index].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def model_readiness(
    df: pd.DataFrame,
    target: str,
    key: Union[str, List[str], None] = None,
    replicate_key: Union[str, List[str], None] = None,
    features: Optional[List[str]] = None,
    smiles_col: Optional[str] = "smiles",
    log_scale: Optional[bool] = None,
    metadata_cols: Optional[List[str]] = None,
    n_splits: int = 5,
    n_scrambles: int = 5,
    random_state: int = 42,
) -> ModelReadiness:
    """Assess whether a DataFrame is ready for regression modeling and triage suspect rows.

    Fits a cheap out-of-fold probe suite (XGBoost MSE, XGBoost Huber, Ridge, and Proximity
    kNN), runs Y-scrambling and a subsampled learning curve, builds an empirical chemical
    semivariogram, estimates the local neighbor variance ceiling, audits OOF residuals
    across metadata slices, and classifies high-error rows into ``unit_suspect``,
    ``label_suspect``, ``noisy_pocket``, ``sparse_ood``, and ``model_miss``.

    Args:
        df (pd.DataFrame): Input DataFrame (from a DataSource, FeatureSet, or table).
        target (str): Regression target column.
        key (Union[str, List[str], None]): Column(s) identifying each row. Defaults to the index.
        replicate_key (Union[str, List[str], None]): Column(s) identifying the repeated entity
            (e.g. compound ID on an arm-level table). When keys repeat, CV uses ``GroupKFold``
            and kNN/semivariogram exclude same-key replicates so compounds do not leak across folds.
        features (Optional[List[str]]): Numeric feature columns. If omitted and ``smiles_col``
            is present, Morgan count fingerprints plus 7 fast RDKit physchem descriptors are
            computed on the fly. If neither ``features`` nor ``smiles_col`` is available,
            numeric columns other than ``target`` and ``key`` are used.
        smiles_col (Optional[str]): SMILES column for chemical fingerprints and
            ``FingerprintProximity``. Defaults to ``"smiles"``.
        log_scale (Optional[bool]): Evaluate primary probes on ``log10(target)``. ``None``
            (default) checks both scales on strictly positive targets and picks ``log10``
            when the target is strongly skewed (``|skew| > 2``) or ``log10`` beats linear
            CV R² by at least 0.12.
        metadata_cols (Optional[List[str]]): Extra metadata columns to test for residual shifts
            in addition to auto-detected low-cardinality categorical and date columns.
        n_splits (int): Cross-validation folds for primary probes. Defaults to 5.
        n_scrambles (int): Y-scrambling permutations. Defaults to 5.
        random_state (int): Random seed for reproducibility. Defaults to 42.

    Returns:
        ModelReadiness: Dataset readiness metrics, findings, learning curve, metadata audit,
            and per-row triage table.

    Raises:
        ValueError: If ``target`` is missing, no usable features/SMILES exist, or fewer than
            ``MIN_READINESS_ROWS`` valid rows remain.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame")

    key_cols = [key] if isinstance(key, str) else list(key or [])
    work = df.copy()
    if not key_cols:
        work.insert(0, "index", df.index)
        key_cols = ["index"]

    # Coerce target to finite numeric
    y_num = pd.to_numeric(work[target], errors="coerce")
    valid_y = np.isfinite(y_num.to_numpy(dtype=float, na_value=np.nan))
    work = work.loc[valid_y].reset_index(drop=True)
    y_raw = y_num.loc[valid_y].to_numpy(dtype=float)

    if log_scale is True:
        pos = y_raw > 0
        work = work.loc[pos].reset_index(drop=True)
        y_raw = y_raw[pos]

    if len(work) < MIN_READINESS_ROWS:
        raise ValueError(f"model_readiness requires at least {MIN_READINESS_ROWS} valid target rows (got {len(work)})")

    # Resolve SMILES & feature matrix
    has_smiles = bool(smiles_col and smiles_col in work.columns and work[smiles_col].dropna().astype(str).ne("").any())
    num_feats: List[str] = []
    if features is not None:
        num_feats = [
            f
            for f in features
            if f in work.columns
            and f != target
            and pd.api.types.is_numeric_dtype(work[f])
            and not pd.api.types.is_bool_dtype(work[f])
        ]
    elif not has_smiles:
        # Pure tabular DataFrame fallback: numeric columns outside key and target
        num_feats = [
            c
            for c in work.columns
            if c not in key_cols
            and c != target
            and pd.api.types.is_numeric_dtype(work[c])
            and not pd.api.types.is_bool_dtype(work[c])
        ]

    if not num_feats and not has_smiles:
        raise ValueError("model_readiness needs numeric 'features' or a valid SMILES column")

    if num_feats:
        X = work[num_feats].to_numpy(dtype=np.float32)
        feature_source = "features+smiles" if has_smiles else "features"
    else:
        X, valid_smi = _smiles_to_features(work[smiles_col])
        work = work.loc[valid_smi].reset_index(drop=True)
        X = X[valid_smi]
        y_raw = y_raw[valid_smi]
        feature_source = "smiles"

    if len(work) < MIN_READINESS_ROWS:
        raise ValueError(
            f"model_readiness requires at least {MIN_READINESS_ROWS} valid rows after featurization (got {len(work)})"
        )

    # Build Workbench Proximity on an internal unique row ID so repeated keys work cleanly
    prox_df = work.copy()
    prox_df["_mr_row_id"] = np.arange(len(prox_df))
    if has_smiles:
        prox = FingerprintProximity(prox_df, id_column="_mr_row_id", target=target)
        # FingerprintProximity may drop invalid SMILES rows; align work/X/y_raw with prox.df
        if len(prox.df) != len(work):
            keep_pos = prox.df["_mr_row_id"].to_numpy(dtype=int)
            work = work.iloc[keep_pos].reset_index(drop=True)
            X = X[keep_pos]
            y_raw = y_raw[keep_pos]
            prox.df = prox.df.reset_index(drop=True)
        has_chem_sim = True
    else:
        # FeatureSpaceProximity drops NaNs internally; median-impute a copy so row alignment holds
        X_imp = np.asarray(X, dtype=float).copy()
        bad = ~np.isfinite(X_imp)
        if bad.any():
            col_med = np.nanmedian(np.where(bad, np.nan, X_imp), axis=0)
            col_med = np.where(np.isfinite(col_med), col_med, 0.0)
            X_imp[bad] = np.take(col_med, np.where(bad)[1])
        for j, col in enumerate(num_feats):
            prox_df[col] = X_imp[:, j]
        prox = FeatureSpaceProximity(prox_df, id_column="_mr_row_id", features=num_feats, target=target)
        has_chem_sim = False

    n = len(work)
    if n < MIN_READINESS_ROWS:
        raise ValueError(f"model_readiness requires at least {MIN_READINESS_ROWS} valid rows (got {n})")

    # Resolve replicate grouping: when keys repeat, use GroupKFold and exclude same-key copies from kNN/variogram
    rep_cols = [replicate_key] if isinstance(replicate_key, str) else list(replicate_key or [])
    rep_cols = [c for c in rep_cols if c in work.columns]
    grp_cols = rep_cols or key_cols
    if len(grp_cols) == 1:
        gkeys = work[grp_cols[0]].astype(str).to_numpy()
    else:
        gkeys = work[grp_cols].astype(str).agg("|".join, axis=1).to_numpy()
    has_repeats = bool(pd.Series(gkeys).duplicated().any() and len(np.unique(gkeys)) >= 2)
    group_keys = gkeys if has_repeats else None
    grouped_by = grp_cols if has_repeats else None

    # Decide active scale (linear vs log10) and always check alternate scale when strictly positive
    all_positive = bool((y_raw > 0).all())
    oof_lin_xgb: Optional[np.ndarray] = None
    oof_log_xgb: Optional[np.ndarray] = None
    lin_r2: Optional[float] = None
    log_r2: Optional[float] = None

    if all_positive:
        y_log = np.log10(y_raw)
        oof_lin_xgb = _cv_xgb(X, y_raw, "reg:squarederror", n_splits=n_splits, seed=random_state, groups=group_keys)
        oof_log_xgb = _cv_xgb(X, y_log, "reg:squarederror", n_splits=n_splits, seed=random_state, groups=group_keys)
        lin_r2 = float(r2_score(y_raw, oof_lin_xgb)) if np.std(y_raw) > 0 else float("nan")
        log_r2 = float(r2_score(y_log, oof_log_xgb)) if np.std(y_log) > 0 else float("nan")
        if log_scale is None:
            skew = float(pd.Series(y_raw).skew())
            log_beats = np.isfinite(log_r2) and np.isfinite(lin_r2) and (log_r2 - lin_r2 >= _LOG_GAIN_THRESHOLD)
            use_log = bool(abs(skew) > _LOG_SKEW_THRESHOLD or log_beats)
        else:
            use_log = bool(log_scale)
    else:
        use_log = False
        oof_lin_xgb = _cv_xgb(X, y_raw, "reg:squarederror", n_splits=n_splits, seed=random_state, groups=group_keys)
        lin_r2 = float(r2_score(y_raw, oof_lin_xgb)) if np.std(y_raw) > 0 else float("nan")

    y = np.log10(y_raw) if use_log else y_raw
    y_std = float(np.std(y))
    scale_name = "log10" if use_log else "linear"
    alt_scale_name = "linear" if use_log else "log10"
    oof_xgb = oof_log_xgb if use_log else oof_lin_xgb
    alt_scale_r2 = lin_r2 if use_log else log_r2

    # Additional cheap base models on active scale
    oof_huber = _cv_xgb(X, y, "reg:pseudohubererror", n_splits=n_splits, seed=random_state, groups=group_keys)
    oof_ridge = _cv_ridge(X, y, n_splits=n_splits, seed=random_state, groups=group_keys)
    knn = _knn_loo(prox, y, group_keys=group_keys, k=5)

    # Probes summary table
    probe_rows = [
        _probe_row("xgb_mse", scale_name, y, oof_xgb, y_std),
        _probe_row("xgb_huber", scale_name, y, oof_huber, y_std),
        _probe_row("ridge", scale_name, y, oof_ridge, y_std),
        _probe_row("knn", scale_name, y, knn["knn_pred"], y_std),
    ]
    if all_positive:
        y_alt = y_raw if use_log else np.log10(y_raw)
        pred_alt = oof_lin_xgb if use_log else oof_log_xgb
        probe_rows.append(_probe_row("xgb_mse", alt_scale_name, y_alt, pred_alt, float(np.std(y_alt))))
    probes_df = pd.DataFrame(probe_rows)

    xgb_r2 = float(probe_rows[0]["r2"])
    xgb_spearman = float(probe_rows[0]["spearman"])
    huber_r2 = float(probe_rows[1]["r2"])
    huber_spearman = float(probe_rows[1]["spearman"])
    ridge_r2 = float(probe_rows[2]["r2"])
    knn_r2 = float(probe_rows[3]["r2"])
    pred_std_ratio = float(probe_rows[0]["pred_std_ratio"])

    # Y-scrambling (5 permutations)
    rng = np.random.default_rng(random_state)
    scram_r2s = []
    if y_std > 0:
        for i in range(max(1, n_scrambles)):
            y_shuf = rng.permutation(y)
            oof_s = _cv_xgb(
                X,
                y_shuf,
                n_splits=min(n_splits, 5),
                n_estimators=80,
                max_depth=4,
                seed=random_state + 100 + i,
                groups=group_keys,
            )
            scram_r2s.append(float(r2_score(y_shuf, oof_s)))
    y_scramble_r2 = float(np.mean(scram_r2s)) if scram_r2s else float("nan")
    y_scramble_max = float(np.max(scram_r2s)) if scram_r2s else float("nan")

    # Repeated 4-point learning curve (25%, 50%, 75%, 100%); subsample by group when repeated keys exist
    lc_rows = []
    if y_std > 0:
        uniq_groups = np.unique(group_keys) if group_keys is not None else None
        for frac in (0.25, 0.50, 0.75):
            if uniq_groups is not None:
                g_sub = max(10, int(round(len(uniq_groups) * frac)))
                if g_sub >= len(uniq_groups):
                    continue
                rep_scores, rep_ns = [], []
                for rep in range(2):
                    chosen = rng.choice(uniq_groups, size=g_sub, replace=False)
                    idx_sub = np.where(np.isin(group_keys, chosen))[0]
                    if len(idx_sub) < 15 or np.std(y[idx_sub]) == 0:
                        continue
                    oof_sub = _cv_xgb(
                        X[idx_sub],
                        y[idx_sub],
                        n_splits=min(n_splits, 5),
                        n_estimators=100,
                        max_depth=5,
                        seed=random_state + 200 + rep,
                        groups=group_keys[idx_sub],
                    )
                    rep_scores.append(float(r2_score(y[idx_sub], oof_sub)))
                    rep_ns.append(len(idx_sub))
                if rep_scores:
                    lc_rows.append(
                        {
                            "fraction": frac,
                            "n": int(round(np.mean(rep_ns))),
                            "r2": float(np.mean(rep_scores)),
                            "r2_std": float(np.std(rep_scores)),
                        }
                    )
            else:
                m_sub = max(20, int(round(n * frac)))
                if m_sub >= n:
                    continue
                rep_scores = []
                for rep in range(2):
                    idx_sub = rng.choice(n, size=m_sub, replace=False)
                    if np.std(y[idx_sub]) == 0:
                        continue
                    oof_sub = _cv_xgb(
                        X[idx_sub],
                        y[idx_sub],
                        n_splits=min(n_splits, 5),
                        n_estimators=100,
                        max_depth=5,
                        seed=random_state + 200 + rep,
                    )
                    rep_scores.append(float(r2_score(y[idx_sub], oof_sub)))
                if rep_scores:
                    lc_rows.append(
                        {
                            "fraction": frac,
                            "n": m_sub,
                            "r2": float(np.mean(rep_scores)),
                            "r2_std": float(np.std(rep_scores)),
                        }
                    )
        lc_rows.append({"fraction": 1.0, "n": n, "r2": xgb_r2, "r2_std": 0.0})
    learning_curve_df = pd.DataFrame(lc_rows, columns=["fraction", "n", "r2", "r2_std"])

    # Landscape stats, semivariogram, and by-similarity breakdown
    nn1_spearman = _safe_spearman(y, knn["nn1_target"])
    local_sd = float(np.sqrt(np.mean(knn["nn1_diff"] ** 2) / 2.0))
    med_sim = float(np.median(knn["nn1_sim"]))
    p10_sim = float(np.percentile(knn["nn1_sim"], 10))
    variogram_df = _compute_variogram(prox, y, y_std, knn["nn1_dist"], group_keys=group_keys, seed=random_state)

    sim_rows = []
    for lo, hi, lbl in _SIM_BINS:
        m = (knn["nn1_sim"] >= lo) & (knn["nn1_sim"] < hi)
        if m.sum() >= 5 and np.std(y[m]) > 0:
            sim_rows.append(
                {
                    "bin": lbl,
                    "n": int(m.sum()),
                    "xgb_r2": float(r2_score(y[m], oof_xgb[m])),
                    "xgb_spearman": _safe_spearman(y[m], oof_xgb[m]),
                    "nn1_spearman": _safe_spearman(y[m], knn["nn1_target"][m]),
                    "local_sd": float(np.sqrt(np.mean(knn["nn1_diff"][m] ** 2) / 2.0)),
                }
            )
    by_sim_df = pd.DataFrame(sim_rows, columns=["bin", "n", "xgb_r2", "xgb_spearman", "nn1_spearman", "local_sd"])

    # Metadata residual shift audit (on Huber residuals so outliers don't mask group shifts)
    exclude_meta = set(key_cols) | set(rep_cols) | {target} | set(num_feats)
    if smiles_col:
        exclude_meta.add(smiles_col)
    meta_shifts_df = _metadata_shift_audit(work, y, y - oof_huber, y_std, exclude_meta, metadata_cols=metadata_cols)

    # Compound-level triage
    oof_residual = y - oof_huber
    abs_err = np.abs(oof_residual)
    mad = float(np.median(abs_err)) * 1.4826 + 1e-9
    oof_z = abs_err / mad

    # Cross-model directional agreement (XGBoost Huber, Ridge, and kNN all miss on same side)
    models_agree = (np.sign(y - oof_huber) == np.sign(y - oof_ridge)) & (
        np.sign(y - oof_huber) == np.sign(y - knn["knn_pred"])
    )

    # Power-of-10 unit suspect detection (positive targets)
    expected_raw = 10.0**oof_huber if use_log else oof_huber
    if all_positive or (y_raw > 0).any():
        tight_p10, log10_ratio, power10_counts = _detect_power10(y_raw, expected_raw)
        nearest_k = np.round(log10_ratio)
        # Only treat 10^+-1 as a unit cluster when baseline log10 error is tight (MAD < 0.25 dex)
        # and at least 5 rows cluster; 100x / 1000x (|k| >= 2) cluster at _POW10_CLUSTER_MIN (3).
        allow_10x = (not use_log) or (mad < 0.25)
        cluster_ks = set()
        for k_str, c in power10_counts.items():
            k_val = int(k_str.replace("10^", ""))
            if abs(k_val) >= 2 and c >= _POW10_CLUSTER_MIN:
                cluster_ks.add(k_val)
            elif abs(k_val) == 1 and allow_10x and c >= 5:
                cluster_ks.add(k_val)
        in_unit_cluster = tight_p10 & np.isin(np.nan_to_num(nearest_k, nan=0).astype(int), list(cluster_ks))
    else:
        tight_p10 = np.zeros(n, dtype=bool)
        log10_ratio = np.full(n, np.nan)
        power10_counts = {}
        nearest_k = np.full(n, np.nan)
        in_unit_cluster = np.zeros(n, dtype=bool)

    sim_cut = _TIGHT_FP_SIM if has_chem_sim else _TIGHT_FEAT_SIM
    tight_nbhd = knn["nn1_sim"] >= sim_cut
    consistent_nbhd = knn["neighbor_spread"] <= _CONSISTENT_NBHD_RATIO * y_std if y_std > 0 else np.ones(n, dtype=bool)
    disagrees_nbhd = np.abs(y - knn["neighbor_median"]) >= 2.0 * mad
    high_err = oof_z >= _HIGH_Z

    category = np.full(n, "ok", dtype=object)
    category[high_err & ~tight_nbhd] = "sparse_ood"
    category[high_err & tight_nbhd & ~consistent_nbhd] = "noisy_pocket"
    category[high_err & tight_nbhd & consistent_nbhd & ~disagrees_nbhd] = "model_miss"
    label_mask = high_err & tight_nbhd & consistent_nbhd & disagrees_nbhd & (models_agree | (oof_z >= 4.0))
    category[label_mask] = "label_suspect"
    # Unmatched tight/consistent/disagreeing rows below z=4 where models split fall to noisy_pocket
    split_mask = high_err & tight_nbhd & consistent_nbhd & disagrees_nbhd & ~models_agree & (oof_z < 4.0)
    category[split_mask] = "noisy_pocket"

    # Unit suspect: confirmed power-of-10 cluster supported by neighbors/models,
    # OR isolated 100x/1000x inside a tight, consistent neighborhood that disagrees with the row.
    iso_unit = (
        high_err
        & tight_p10
        & (np.abs(np.nan_to_num(nearest_k, nan=0)) >= 2)
        & tight_nbhd
        & consistent_nbhd
        & disagrees_nbhd
    )
    cluster_unit = (oof_z >= _CLUSTER_UNIT_Z) & in_unit_cluster & (disagrees_nbhd | models_agree)
    category[cluster_unit | iso_unit] = "unit_suspect"

    rows_data = {col: work[col].values for col in key_cols}
    rows_data.update(
        {
            "target": y_raw,
            "oof_pred": expected_raw,
            "ridge_pred": 10.0**oof_ridge if use_log else oof_ridge,
            "knn_pred": 10.0 ** knn["knn_pred"] if use_log else knn["knn_pred"],
            "oof_residual": oof_residual,
            "oof_z": oof_z,
            "models_agree": models_agree,
            "nn1_sim": knn["nn1_sim"],
            "neighbor_median": 10.0 ** knn["neighbor_median"] if use_log else knn["neighbor_median"],
            "neighbor_spread": knn["neighbor_spread"],
            "log10_ratio": log10_ratio,
            "category": category,
        }
    )
    rows_df = pd.DataFrame(rows_data).sort_values("oof_z", ascending=False, kind="stable").reset_index(drop=True)

    result = ModelReadiness(
        target=target,
        key_cols=key_cols,
        n_rows=n,
        log=use_log,
        feature_source=feature_source,
        probes=probes_df,
        xgb_r2=xgb_r2,
        xgb_spearman=xgb_spearman,
        huber_r2=huber_r2,
        huber_spearman=huber_spearman,
        ridge_r2=ridge_r2,
        knn_r2=knn_r2,
        alt_scale_r2=alt_scale_r2,
        pred_std_ratio=pred_std_ratio,
        y_scramble_r2=y_scramble_r2,
        y_scramble_max=y_scramble_max,
        learning_curve=learning_curve_df,
        nn1_spearman=nn1_spearman,
        local_sd=local_sd,
        global_sd=y_std,
        median_similarity=med_sim,
        p10_similarity=p10_sim,
        has_chemical_similarity=has_chem_sim,
        by_similarity=by_sim_df,
        metadata_shifts=meta_shifts_df,
        power10_counts=power10_counts,
        rows=rows_df,
        variogram=variogram_df,
        grouped_by=grouped_by,
    )
    result.findings = _synthesize_findings(result)
    return result
