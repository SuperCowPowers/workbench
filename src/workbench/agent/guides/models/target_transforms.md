# Target Transforms

> training on a transformed target: log10, logit, arcsinh, prediction_bounds, output_scaling

A skewed regression target often trains better in transformed space. The
transform lives on the **model**, as a hyperparameter: training applies it to
the target, inference inverts it. Predictions and metrics are always in the
original units, so a transformed model compares directly against an
untransformed one. Full write-up with figures and measured examples:
`docs/models/target_transforms.md`.

Works for XGBoost, PyTorch, ChemProp, TabICL and Atom-JEPA; regression only.

| transform | map | fits when the target |
|---|---|---|
| `log10` | `log10(y + offset)` | spans decades and stays positive |
| `logit` | `log10(y / (ceiling - y))` | is bounded at both ends (a percent) |
| `arcsinh` | `asinh(y / scale)` | has exact zeros or negatives |

## Setting one

```python
hyperparameters={
    "target_transform": "log10",                              # bare name
    "target_transform": {"name": "log10", "offset": 0.1},     # with arguments
    "target_transform": {"name": "logit", "ceiling": 120.0},
    "target_transform": {"name": "arcsinh", "scale": 0.1},
    "prediction_bounds": [0.0, 100.0],                        # either side may be None
}
```

- Defaults: `offset` 0, `scale` 1.0; `logit` needs a `ceiling`.
- `prediction_bounds` clips predictions and UQ quantiles after the inverse, and
  is independent of the transform. A `logit` model is bounded by construction.
- Multi-target: a `{target_column: spec}` mapping for either hyperparameter;
  targets left out get identity.
- `model.target_transform()` returns what a model was fitted with.

## Choosing the parameters

`offset` and `scale` are the same knob: where resolution stops being spent. The
assay's smallest reported value is the natural place for it, and it varies a lot
between assays, so it is worth reading from the data:

```python
y = fs.pull_dataframe()[target]
floor = y[y > 0].min()
```

A `logit` ceiling above the physical bound keeps every measured value in
domain; the closer it sits to the bound, the more range the top tail gets.

## Domains

`to_model()` checks the spec against the FeatureSet's cached min/max and raises
before any training job starts. The error names the fix.

| transform | rejects | fix |
|---|---|---|
| `log10` | `y + offset <= 0` | a larger offset |
| `logit` | `y <= 0` | clamp or drop those rows in the FeatureSet |
| `logit` | `y >= ceiling` | a higher ceiling, or cap the rows |
| `arcsinh` | nothing | |

## What changes and what doesn't

- Every map is monotonic, so rank metrics (Spearman, Kendall) are identical with
  and without one. MAE, RMSE and R² move because the model learned differently.
- The usual trade is better error in the low tail for somewhat worse RMSE, so
  the tail is the place to look when judging whether it helped.
- UQ is calibrated in transformed space. `confidence` ranks the error there and
  the `q_*` quantiles are inverted to original units, so read intervals from them.
- `prediction_std` and `expected_residual` are spreads in transformed units
  (under `log10`, 0.3 is about a factor of two) and are not clipped by
  `prediction_bounds`.

## Output scaling

When a model trains on a condition-normalized target (e.g., PK Cmax or AUC
normalized to a reference dose of 5 mg/kg), `output_scaling` applies
`(df[column] / reference) ** exponent` at inference time so consumers do not
need to know the model's internal normalization:

```python
hyperparameters={
    "target_transform": "log10",
    "output_scaling": {
        "column": "dose_mg_per_kg",   # optional input column (case-insensitive)
        "reference": 5.0,             # condition the model was trained at
        "exponent": 0.80,             # optional, defaults to 1.0 (linear)
    },
    "prediction_bounds": [0.0, None], # applied after scaling
}
```

- **Optional input**: if `column` is absent from the inference DataFrame (or
  `NaN` for a row), that row defaults to `reference` (scale factor `1.0`).
- **Pipeline order**: `inverse()` → `output_scaling` (inference only) →
  `prediction_bounds`. Training OOF and held-out evaluation do not apply
  scaling, keeping metrics on the reference-normalized target.
- **UQ & panels**: scales `prediction`, all `q_*` quantiles, and
  `neighbor_target_mean`, leaving model-space spreads (`prediction_std`,
  `expected_residual`) untouched. Works per-target in multi-target models and
  flows automatically through `MetaEndpoint` panels.
- **Target naming convention**: name targets using `output_scaling` for the
  *reported* quantity (e.g., `cmax_ng_per_ml`, `auc_ng_h_per_ml`) rather than
  baking the reference condition into the column name (avoid `_at_5mpk`), since
  the endpoint returns predictions at whatever condition the caller requests.

## Limits

- A transform on a classifier, or with a scikit-learn `model_class`, raises.
- Not HPO-searchable: it is a top-level hyperparameter, with the search run
  around it.
