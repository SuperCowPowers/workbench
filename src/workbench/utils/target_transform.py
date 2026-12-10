"""Target transforms: train in transformed space, serve predictions on the original scale.

A model's ``target_transform`` hyperparameter names an invertible, monotonic map. A model
script meets it at two points, both through a ``TargetAdapter``. On entry the target column
is forwarded once, and from there the model, its ensemble spread, UQ and the proximity
reference all work in the model's space with no transform-aware code. On exit ``report``
inverts the columns that sit on the target scale (the prediction, the ``q_*`` quantiles, the
truth) and applies ``prediction_bounds``. Spreads have no inverse, so ``prediction_std`` and
``expected_residual`` stay in the model's space. Metrics are computed on the reported frame,
so a transform never changes how a model is reported or compared.

Monotonicity is the contract: rank-based metrics (Spearman, Kendall) are identical with and
without a transform, and only placement-dependent metrics move.

A transform provides ``name``, ``forward``, ``inverse`` and ``__repr__``; is monotonic
increasing; takes JSON-serializable constructor arguments, since
``resolve_target_transform`` rebuilds it from ``hyperparameters.json`` inside the serving
container; and raises on out-of-domain input at training time rather than returning NaN.
``forward(y, strict=False)`` maps out-of-domain input to NaN instead, for display views of
predictions that a bound has clipped outside the domain.
Transforms live here rather than behind a plugin hook: plugins are not on the endpoint
import path, so a plugin-supplied transform would train and then fail to load at deployment.

numpy-only by design — this module is on the endpoint import path.
"""

import json
import logging
import os
from typing import Optional, Sequence, Union

import numpy as np

log = logging.getLogger("workbench")

TransformSpec = Union[None, str, dict]


class Identity:
    """No-op transform. The default for every model."""

    name = "identity"

    def forward(self, y: np.ndarray, strict: bool = True) -> np.ndarray:
        return np.asarray(y, dtype=float)

    def inverse(self, predictions: np.ndarray) -> np.ndarray:
        return np.asarray(predictions, dtype=float)

    def __repr__(self) -> str:
        return self.name


class Log10:
    """``log10(y + offset)``, for targets spanning orders of magnitude.

    ``offset`` shifts the target away from zero, and the assay's LLOQ is where it belongs:
    below that threshold the assay cannot separate values, so resolution spent there is spent
    on noise. What matters is the offset relative to the target's own range, not its absolute
    size — over a target confined to [0, 1], an offset of 1.0 gives the bottom decile 14% of
    the output range against a linear map's 10%, which is barely a transform at all.
    """

    name = "log10"

    def __init__(self, offset: float = 0.0):
        self.offset = float(offset)
        if not np.isfinite(self.offset):
            raise ValueError(f"target_transform 'log10' needs a finite offset, got {offset!r}")

    def forward(self, y: np.ndarray, strict: bool = True) -> np.ndarray:
        shifted = np.asarray(y, dtype=float) + self.offset
        known = np.isfinite(shifted)
        if not strict:
            known &= shifted > 0.0
        if (known & (shifted <= 0.0)).any():
            smallest = float(np.min(shifted[known])) - self.offset
            raise ValueError(
                f"target_transform 'log10' needs target + offset > 0, but the smallest target is "
                f"{smallest:g} with offset {self.offset:g}. Raise the offset to just under the assay's "
                f"lower limit, or use 'arcsinh', which has no domain restriction."
            )

        # A negative inside the offset transforms and inverts exactly, so it is usable rather
        # than wrong -- but a caller who did not expect negatives should hear about them
        original = np.asarray(y, dtype=float)
        if strict and (known & (original < 0.0)).any():
            log.warning(
                f"target_transform 'log10' is absorbing negative targets into offset {self.offset:g} "
                f"(smallest: {float(np.min(original[known])):g}); 'arcsinh' represents them directly."
            )

        result = np.full(shifted.shape, np.nan, dtype=float)
        np.log10(shifted, out=result, where=known)
        return result

    def inverse(self, predictions: np.ndarray) -> np.ndarray:
        return np.power(10.0, np.asarray(predictions, dtype=float)) - self.offset

    def __repr__(self) -> str:
        return f"{self.name}(offset={self.offset:g})"


class Logit:
    """``log10(y / (ceiling - y))``, for a target bounded at both ends.

    A percent-type target — oral bioavailability, percent unbound — is bounded at 0 and at
    100, and ``log10`` resolves only the low end: over %F it leaves the top decile 2.6% of the
    output range, so the model stops separating 84% from 100%. A logit keeps both tails, and
    ``ceiling`` sets the balance. Decile shares on %F, bottom/top, against a linear map's
    7.7%/16.4%: 54.6%/8.3% at ceiling 120, 48.3%/15.3% at 105, 39.9%/28.6% at 100.5.

    A ceiling above the physical bound leaves every measured value defined; one at the bound
    spends more range on the top tail but rejects anything reaching it. The domain is
    ``0 < y < ceiling`` and nothing is clamped here, so the map is exactly invertible and the
    target a model reports against is the one it was given. A sub-LLOQ or over-ceiling reading
    is capped or dropped in the FeatureSet, where it stays visible.

    ``inverse`` lands in ``(0, ceiling)`` by construction, so a logit model needs no
    ``prediction_bounds``. Bounds still apply after the inverse, so a high bound below the
    ceiling clips real predictions into a mass point.
    """

    name = "logit"

    def __init__(self, ceiling: float):
        self.ceiling = float(ceiling)
        if not np.isfinite(self.ceiling) or self.ceiling <= 0.0:
            raise ValueError(f"target_transform 'logit' needs a finite ceiling above zero, got {ceiling!r}")

    def forward(self, y: np.ndarray, strict: bool = True) -> np.ndarray:
        values = np.asarray(y, dtype=float)
        known = np.isfinite(values)
        if not strict:
            known &= (values > 0.0) & (values < self.ceiling)

        if (known & (values <= 0.0)).any():
            raise ValueError(
                f"target_transform 'logit' needs target > 0, but the smallest target is "
                f"{float(np.min(values[known])):g}. Clamp those rows up to the assay's lower limit or "
                f"drop them in the FeatureSet, or use 'arcsinh', which has no domain restriction."
            )

        if (known & (values >= self.ceiling)).any():
            raise ValueError(
                f"target_transform 'logit' needs target < ceiling, but the largest target is "
                f"{float(np.max(values[known])):g} with ceiling {self.ceiling:g}. Raise the ceiling "
                f"above the data — a percent reading exactly 100 needs a ceiling above 100 — or cap "
                f"those rows in the FeatureSet."
            )

        odds = np.full(values.shape, np.nan, dtype=float)
        np.divide(values, self.ceiling - values, out=odds, where=known)
        result = np.full(values.shape, np.nan, dtype=float)
        np.log10(odds, out=result, where=known)
        return result

    def inverse(self, predictions: np.ndarray) -> np.ndarray:
        # Sigmoid form with a clipped exponent, so an extreme prediction saturates inside
        # (0, ceiling) rather than overflowing to a NaN
        exponent = np.clip(-np.asarray(predictions, dtype=float), -300.0, 300.0)
        return self.ceiling / (1.0 + np.power(10.0, exponent))

    def __repr__(self) -> str:
        return f"{self.name}(ceiling={self.ceiling:g})"


class ArcSinh:
    """``asinh(y / scale)``, logarithmic above ``scale`` and linear below it.

    Defined for every real target, so it has no domain error and no offset to place against
    the assay's floor: exact zeros, sub-LLOQ noise and negative readings all pass through,
    which is what makes it usable where ``Log10`` is not — logD and anything else that goes
    below zero.

    ``scale`` is where resolution stops being spent, the role ``Log10``'s ``offset`` plays,
    and the two land in the same place: on a 0-1 target the bottom decile gets 29.4% of the
    output range under ``scale`` 0.1 against 28.9% under ``offset`` 0.1. What matters is
    ``scale`` against the target's own range — share of the output range given to the bottom
    decile, where a linear map gives 10%:

    | target range | scale 0.01 | scale 0.1 | scale 1 | scale 10 |
    |---|---|---|---|---|
    | 0 - 1 | 56.6% | 29.4% | 11.3% | 10.0% |
    | 0 - 100 | 76.7% | 69.7% | 56.6% | 29.4% |

    So the default of 1.0 is a plain ``asinh(y)``: a strong transform on a percentage, barely
    a transform on a fraction.
    """

    name = "arcsinh"

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"target_transform 'arcsinh' needs a finite scale above zero, got {scale!r}")

    def forward(self, y: np.ndarray, strict: bool = True) -> np.ndarray:
        return np.arcsinh(np.asarray(y, dtype=float) / self.scale)

    def inverse(self, predictions: np.ndarray) -> np.ndarray:
        return self.scale * np.sinh(np.asarray(predictions, dtype=float))

    def __repr__(self) -> str:
        return f"{self.name}(scale={self.scale:g})"


TRANSFORMS = {cls.name: cls for cls in (Identity, Log10, Logit, ArcSinh)}
Transform = Union[Identity, Log10, Logit, ArcSinh]


def resolve_target_transform(spec: TransformSpec) -> Transform:
    """Build a transform from a hyperparameter value.

    Accepts ``None`` (identity), a bare name (``"log10"``), or a name with arguments
    (``{"name": "log10", "offset": 0.001}``). Raises on anything else so a typo fails at
    training time rather than silently training on an untransformed target.

    Args:
        spec: The ``target_transform`` hyperparameter value.

    Returns:
        The resolved transform.
    """
    if spec is None:
        return Identity()
    if isinstance(spec, tuple(TRANSFORMS.values())):
        return spec
    if isinstance(spec, str):
        spec = {"name": spec}
    if not isinstance(spec, dict) or "name" not in spec:
        raise ValueError(
            f"target_transform must be None, a name, or a dict with a 'name' key, got {spec!r}. "
            f"Available transforms: {sorted(TRANSFORMS)}"
        )

    params = dict(spec)
    name = params.pop("name")
    if name not in TRANSFORMS:
        raise ValueError(f"Unknown target_transform {name!r}. Available transforms: {sorted(TRANSFORMS)}")
    try:
        return TRANSFORMS[name](**params)
    except TypeError as exc:
        raise ValueError(f"Bad arguments for target_transform {name!r}: {exc}") from exc


def _is_per_target_mapping(spec: TransformSpec, targets: Sequence[str]) -> bool:
    """True when every key names a target column, so the dict is a per-target mapping.

    Tested before the single-spec form, so a model with a target column called ``name`` reads
    ``{"name": ...}`` as that target rather than as a transform name.
    """
    return isinstance(spec, dict) and bool(spec) and all(key in targets for key in spec)


def resolve_target_transforms(spec: TransformSpec, targets: Sequence[str]) -> dict:
    """Resolve a transform for each target of a multi-target model.

    A dict whose every key is a target column is a ``{target_column: spec}`` mapping, and
    targets it omits get identity — multi-target models carry targets in different units, so
    a shared transform rarely suits all of them. Anything else is a single spec (``None``,
    ``"log10"``, or ``{"name": "log10", ...}``) applied to every target.

    Args:
        spec: The ``target_transform`` hyperparameter value.
        targets: The model's target columns.

    Returns:
        ``{target_column: transform}`` covering every target.
    """
    if _is_per_target_mapping(spec, targets):
        return {target: resolve_target_transform(spec.get(target)) for target in targets}
    if isinstance(spec, dict) and spec and "name" not in spec:
        unknown = [column for column in spec if column not in targets]
        raise ValueError(f"target_transform names columns that are not targets: {unknown}. Targets: {list(targets)}")

    shared = resolve_target_transform(spec)
    return {target: shared for target in targets}


def forward_predictions(df, transforms: dict, primary: str):
    """Map a prediction frame's targets and predictions into the space the model trained in.

    A display view: a value outside a transform's domain, such as a prediction clipped to a
    bound the transform cannot reach, becomes NaN rather than raising. Quantiles map exactly,
    and the spread columns (``prediction_std``, ``expected_residual``) are already in that
    space. ``residual`` is in original units, so it is dropped. Targets with the identity
    transform pass through untouched.

    Args:
        df: Prediction frame on the original scale.
        transforms: ``{target_column: transform}``, from ``resolve_target_transforms``.
        primary: The target the unprefixed ``prediction`` and ``q_*`` columns belong to.

    Returns:
        A transformed copy, or ``df`` itself when every transform is the identity.
    """
    active = {target: transform for target, transform in transforms.items() if not isinstance(transform, Identity)}
    if not active:
        return df

    out = df.copy()
    for target, transform in active.items():
        columns = [target, f"{target}_pred"] + [c for c in out.columns if c.startswith(f"{target}_q_")]
        if target == primary:
            columns += ["prediction"] + [c for c in out.columns if c.startswith("q_")]
        for column in columns:
            if column in out.columns:
                out[column] = transform.forward(out[column].to_numpy(dtype=float), strict=False)
    return out.drop(columns=[c for c in ["residual"] if c in out.columns and primary in active])


def resolve_prediction_bounds(spec, targets: Sequence[str]) -> dict:
    """Resolve prediction bounds for each target of a multi-target model.

    A single ``(low, high)`` applies to every target; a dict is a ``{target_column: (low,
    high)}`` mapping, and targets it omits are unbounded.

    Args:
        spec: The ``prediction_bounds`` hyperparameter value.
        targets: The model's target columns.

    Returns:
        ``{target_column: bounds_or_None}`` covering every target.
    """
    if spec is None:
        return {target: None for target in targets}
    if isinstance(spec, dict):
        unknown = [column for column in spec if column not in targets]
        if unknown:
            raise ValueError(
                f"prediction_bounds names columns that are not targets: {unknown}. Targets: {list(targets)}"
            )
        return {target: _validated_bounds(spec.get(target)) for target in targets}
    return {target: _validated_bounds(spec) for target in targets}


def check_target_domain(spec: TransformSpec, targets: Sequence[str], ranges: dict, label: str = "") -> None:
    """Raise when a target's range falls outside the domain of its transform.

    Every transform's domain is an interval, so a column's minimum and maximum decide it and
    no row-by-row scan is needed. Model creation calls this, which turns a spec that cannot
    work into a two-second error instead of a failed training job. The transform raises its
    own message, so the domain rules and their remedies live in one place.

    Args:
        spec: The ``target_transform`` hyperparameter value.
        targets: The model's target columns.
        ranges: ``{column: (minimum, maximum)}``, covering whichever targets are known.
        label: Names the data in the error, such as the FeatureSet.

    Raises:
        ValueError: When a target's extremes are outside its transform's domain.
    """
    for target, transform in resolve_target_transforms(spec, targets).items():
        extremes = ranges.get(target)
        if not extremes or any(value is None for value in extremes):
            continue
        minimum, maximum = (float(value) for value in extremes)
        if not (np.isfinite(minimum) and np.isfinite(maximum)):
            continue
        try:
            transform.forward(np.array([minimum, maximum]))
        except ValueError as exc:
            where = f"{label} column '{target}'" if label else f"column '{target}'"
            raise ValueError(f"{where}: {exc}") from exc


class OutputScaling:
    """Power-law output scaling: ``y * (df[column] / reference) ** exponent``.

    Used when a model trains on a condition-normalized target (e.g., Cmax or AUC
    normalized to a reference dose of 5 mg/kg) and serves predictions at a caller-supplied
    condition at inference time. When ``column`` is absent from the inference frame, or a
    row's value is missing (NaN), that row defaults to ``reference`` (scale factor 1.0),
    so callers that omit the column receive reference-condition predictions seamlessly.
    """

    def __init__(self, column: str, reference: float, exponent: float = 1.0):
        if not isinstance(column, str) or not column.strip():
            raise ValueError(f"output_scaling 'column' must be a non-empty string, got {column!r}")
        self.column = column
        self.reference = float(reference)
        if not np.isfinite(self.reference) or self.reference <= 0.0:
            raise ValueError(f"output_scaling 'reference' must be finite and > 0, got {reference!r}")
        self.exponent = float(exponent)
        if not np.isfinite(self.exponent):
            raise ValueError(f"output_scaling 'exponent' must be finite, got {exponent!r}")

    def factors(self, df) -> np.ndarray:
        """Compute per-row scale factors ``(value / reference) ** exponent`` from ``df``.

        Matches ``self.column`` exact-first, then case-insensitively. Missing column or
        NaN entries default to ``self.reference`` (factor 1.0). Raises ``ValueError`` on
        non-positive or non-finite non-null values.
        """
        n = len(df)
        if n == 0:
            return np.empty(0, dtype=float)

        col_name = None
        if self.column in df.columns:
            col_name = self.column
        else:
            target_lower = self.column.lower()
            for col in df.columns:
                if isinstance(col, str) and col.lower() == target_lower:
                    col_name = col
                    break

        if col_name is None:
            return np.ones(n, dtype=float)

        try:
            values = df[col_name].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"output_scaling column '{col_name}' must contain numeric values") from exc

        missing = np.isnan(values)
        present = ~missing
        if present.any():
            present_vals = values[present]
            if not np.isfinite(present_vals).all() or (present_vals <= 0.0).any():
                raise ValueError(
                    f"output_scaling column '{col_name}' requires finite values > 0 "
                    f"(got min={float(np.min(present_vals)):g}, max={float(np.max(present_vals)):g})"
                )

        filled = np.where(missing, self.reference, values)
        return np.power(filled / self.reference, self.exponent)

    def __repr__(self) -> str:
        return f"OutputScaling(column={self.column!r}, reference={self.reference:g}, exponent={self.exponent:g})"


def resolve_output_scaling(spec) -> Optional[OutputScaling]:
    """Build an :class:`OutputScaling` from a hyperparameter value.

    Accepts ``None``, an existing :class:`OutputScaling`, or a dict with ``column``,
    ``reference``, and optional ``exponent`` (default ``1.0``).
    """
    if spec is None:
        return None
    if isinstance(spec, OutputScaling):
        return spec
    if not isinstance(spec, dict) or "column" not in spec or "reference" not in spec:
        raise ValueError(
            f"output_scaling must be None or a dict with 'column' and 'reference' keys, got {spec!r}"
        )
    try:
        return OutputScaling(**spec)
    except TypeError as exc:
        raise ValueError(f"Bad arguments for output_scaling: {exc}") from exc


def resolve_output_scalings(spec, targets: Sequence[str]) -> dict:
    """Resolve output scaling for each target of a multi-target model.

    A dict whose every key is a target column is a ``{target_column: spec}`` mapping, and
    targets it omits are unscaled. Otherwise a single spec dict applies to every target.
    """
    if spec is None:
        return {target: None for target in targets}
    if _is_per_target_mapping(spec, targets):
        return {target: resolve_output_scaling(spec.get(target)) for target in targets}
    if isinstance(spec, dict) and spec and "column" not in spec:
        unknown = [column for column in spec if column not in targets]
        raise ValueError(f"output_scaling names columns that are not targets: {unknown}. Targets: {list(targets)}")

    shared = resolve_output_scaling(spec)
    return {target: shared for target in targets}


# UQ output columns that sit on the target scale, alongside the ``q_*`` quantiles
_LOCATION_COLUMNS = ("neighbor_target_mean",)

# The quantile columns a UQ model writes
QUANTILE_COLUMNS = ("q_025", "q_05", "q_10", "q_16", "q_25", "q_50", "q_75", "q_84", "q_90", "q_95", "q_975")


class TargetAdapter:
    """One target's path between the model's space and the scale a model reports on.

    A model script forwards its target once on the way in and calls ``report`` on each
    frame it hands back. Everything between those two points is in the model's space.
    """

    def __init__(
        self,
        transform: Optional[Transform] = None,
        bounds: Optional[Sequence[Optional[float]]] = None,
        scaling: Optional[OutputScaling] = None,
    ):
        """
        Args:
            transform: The target's transform; omit for an untransformed target.
            bounds: ``(low, high)`` on the reported scale, either side optional.
            scaling: Optional :class:`OutputScaling` applied at inference time before clipping.
        """
        self.transform = transform or Identity()
        self.bounds = _validated_bounds(bounds)
        self.scaling = resolve_output_scaling(scaling)

    def forward(self, y: np.ndarray) -> np.ndarray:
        """Map target values into the model's space."""
        return self.transform.forward(y)

    def report(
        self,
        df,
        prediction: str = "prediction",
        prefix: str = "",
        truth: Optional[str] = None,
        apply_scaling: bool = False,
    ) -> None:
        """Move a frame's target-scale columns from the model's space to the reported scale, in place.

        The prediction and the quantiles are inverted, optionally scaled when
        ``apply_scaling=True`` (inference time), and clipped to the bounds. A quantile
        predicts the target and the target obeys the bound, so clipping one cannot change
        interval coverage. Spread columns have no inverse and are left in the model's space.

        Args:
            df: Frame of model-space columns, modified in place.
            prediction: The point-prediction column.
            prefix: Prefix of this target's UQ columns (``"{target}_"`` in a multi-target frame).
            truth: The target column, when the frame carries it in the model's space. Omit
                for rows whose truth was never forwarded (held-out and inference rows).
            apply_scaling: When True, apply ``self.scaling`` (if configured) after the
                inverse transform and before ``prediction_bounds`` clipping. Set True at
                inference time; keep False for training OOF and held-out evaluation against
                reference-normalized targets.
        """
        bounded = {prediction, *(f"{prefix}{name}" for name in QUANTILE_COLUMNS)}
        unbounded = {truth, *(f"{prefix}{name}" for name in _LOCATION_COLUMNS)}
        scale = self.scaling.factors(df) if (apply_scaling and self.scaling is not None) else None
        for column in df.columns:
            if column in bounded:
                values = self.transform.inverse(df[column].to_numpy(dtype=float))
                if scale is not None:
                    values = values * scale
                df[column] = clip_to_bounds(values, self.bounds)
            elif column in unbounded:
                values = self.transform.inverse(df[column].to_numpy(dtype=float))
                if scale is not None and column != truth:
                    values = values * scale
                df[column] = values

    def __repr__(self) -> str:
        if self.scaling is not None:
            return f"TargetAdapter({self.transform!r}, bounds={self.bounds}, scaling={self.scaling!r})"
        return f"TargetAdapter({self.transform!r}, bounds={self.bounds})"


def resolve_target_adapter(hyperparameters: Optional[dict]) -> TargetAdapter:
    """The adapter for a single-target model, from its hyperparameters."""
    hyperparameters = hyperparameters or {}
    return TargetAdapter(
        resolve_target_transform(hyperparameters.get("target_transform")),
        hyperparameters.get("prediction_bounds"),
        resolve_output_scaling(hyperparameters.get("output_scaling")),
    )


def resolve_target_adapters(hyperparameters: Optional[dict], targets: Sequence[str]) -> dict:
    """``{target_column: adapter}`` for a multi-target model, from its hyperparameters."""
    hyperparameters = hyperparameters or {}
    transforms = resolve_target_transforms(hyperparameters.get("target_transform"), targets)
    bounds = resolve_prediction_bounds(hyperparameters.get("prediction_bounds"), targets)
    scalings = resolve_output_scalings(hyperparameters.get("output_scaling"), targets)
    return {target: TargetAdapter(transforms[target], bounds[target], scalings[target]) for target in targets}


def load_target_adapter(model_dir: str, targets: Optional[Sequence[str]] = None):
    """Resolve the adapter a trained model was fitted with.

    Reads the model's own ``hyperparameters.json``, so inference reports exactly as training
    did rather than trusting a separately-passed value.

    Args:
        model_dir: The model directory, as handed to ``model_fn``.
        targets: Target columns for a multi-target model. Omit for a single target.

    Returns:
        A ``TargetAdapter`` for a single target, or ``{target: adapter}`` when ``targets``
        is given.
    """
    hyperparameters = {}
    hyperparameters_path = os.path.join(model_dir, "hyperparameters.json")
    if os.path.exists(hyperparameters_path):
        with open(hyperparameters_path, encoding="utf-8") as file_handle:
            hyperparameters = json.load(file_handle)

    if targets is None:
        return resolve_target_adapter(hyperparameters)
    return resolve_target_adapters(hyperparameters, targets)


def _validated_bounds(bounds: Optional[Sequence[Optional[float]]]) -> Optional[tuple]:
    """Check a ``(low, high)`` pair, so a malformed bound fails at training time."""
    if bounds is None:
        return None
    if isinstance(bounds, str) or len(bounds) != 2:
        raise ValueError(f"prediction_bounds must be (low, high), got {bounds!r}")
    low, high = bounds
    if low is not None and high is not None and low >= high:
        raise ValueError(f"prediction_bounds low must be below high, got {bounds!r}")
    return (low, high)


def clip_to_bounds(values: np.ndarray, bounds: Optional[Sequence[Optional[float]]]) -> np.ndarray:
    """Clip predictions into a physically valid range.

    Independent of any transform — a non-negative or percentage target wants this under the
    identity transform too. Either side may be ``None`` to leave it unbounded. Values pile up
    as a mass point at a bound, destroying ordering among them, so bound only targets whose
    predictions should not reach the bound.

    Args:
        values: Predictions on the original scale.
        bounds: ``(low, high)``, either side optional, or ``None`` to leave values untouched.

    Returns:
        The clipped predictions.
    """
    if bounds is None:
        return np.asarray(values, dtype=float)
    low, high = _validated_bounds(bounds)
    return np.clip(np.asarray(values, dtype=float), low, high)
