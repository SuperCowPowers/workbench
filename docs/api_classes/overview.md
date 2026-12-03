# Overview
!!! tip inline end "Just Getting Started?"
    You're in the right place, the Workbench API Classes are the best way to get started with Workbench!

## Welcome to the Workbench API Classes

These classes provide high-level APIs for the Workbench package, they enable your team to build full AWS Machine Learning Pipelines. They handle all the details around updating and managing a complex set of AWS Services. Each class provides an essential component of the overall ML Pipline. Simply combine the classes to build production ready, AWS powered, machine learning pipelines. 

- **[DataSource](data_source.md):** Manages AWS Data Catalog and Athena
- **[FeatureSet](feature_set.md):** Manages AWS Feature Store and Feature Groups
- **[Model](model.md):** Manages the training and deployment of AWS Model Groups and Packages
- **[Endpoint](endpoint.md):** Manages the deployment and invocations/inference on AWS Endpoints (auto-routes to the async transport when deployed with `async_endpoint=True`)
- **[MetaEndpoint](../models/meta_endpoints.md):** Endpoint backed by a DAG of child endpoints + aggregation nodes — feature pipelines and ensembles
- **[Monitor](monitor.md):** Manages the setup and deployment of AWS Endpoint Monitors
- **[CachedMeta](../cached/cached_meta.md):** API to retrieve AWS metadata for the above artifacts (**recommended**)
- **[Meta](meta.md):** Direct, uncached metadata API — use when you need to bypass the cache
- **[InferenceCache](inference_cache.md):** Client-side S3 caching wrapper around an Endpoint's `inference()`
- **[ParameterStore](parameter_store.md):** Manages AWS Parameter Store (workbench-bucket config, model metadata, feature lists)
- **[DFStore](df_store.md):** Manages DataFrames in AWS S3 (Parquet/Snappy)
- **[ReportStore](report_store.md):** Manages PDF reports in AWS S3 (linked to artifacts and viewable in the Dashboard)
- **InferenceStore:** Manages inference results in Athena-queryable Parquet on S3
- **PublicData:** Read-only access to public S3 datasets (`comp_chem/*`)

![ML Pipeline](../images/workbench_concepts.png)

## Example ML Pipline

```py title="full_ml_pipeline.py"
from workbench.api import DataSource, FeatureSet, Model, ModelType, Endpoint

# Create the abalone_data DataSource
ds = DataSource("s3://workbench-public-data/common/abalone.csv")

# Now create a FeatureSet
ds.to_features("abalone_features", id_column="auto")

# Create the abalone_regression Model
fs = FeatureSet("abalone_features")
fs.to_model(
    name="abalone-regression",
    model_type=ModelType.REGRESSOR,
    target_column="class_number_of_rings",
    tags=["abalone", "regression"],
    description="Abalone Regression Model",
)

# Create the abalone_regression Endpoint
model = Model("abalone-regression")
model.to_endpoint(name="abalone-regression-end", tags=["abalone", "regression"])

# Now we'll run inference on the endpoint
endpoint = Endpoint("abalone-regression-end")

# Run inference on the Endpoint
results = endpoint.test_inference()
print(results[["class_number_of_rings", "prediction"]])
```

**Output**

```
Processing...
     class_number_of_rings  prediction
0                       12   10.477794
1                       11    11.11835
2                       14   13.605763
3                       12   11.744759
4                       17    15.55189
..                     ...         ...
826                      7    7.981503
827                     11   11.246113
828                      9    9.592911
829                      6    6.129388
830                      8    7.628252
```

!!! success "Full AWS ML Pipeline Achievement Unlocked!"
    Bing! You just built and deployed a full AWS Machine Learning Pipeline. You can now use the Workbench Dashboard web interface to inspect your AWS artifacts. A comprehensive set of Exploratory Data Analysis techniques and Model Performance Metrics are available for your entire team to review, inspect and interact with.
<img alt="workbench_new_light" src="https://github.com/SuperCowPowers/workbench/assets/4806709/ed2ed1bd-e2d8-49a1-b350-b2e19e2b7832">

!!! note "Examples"
    All of the Workbench Examples are in the Workbench Repository under the `examples/` directory. For a full code listing of any example please visit our [Workbench Examples](https://github.com/SuperCowPowers/workbench/blob/main/examples)
