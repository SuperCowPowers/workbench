"""ModelCore: Workbench ModelCore Class"""

import time
from datetime import datetime
import urllib.parse
from typing import Union, Optional, List, Dict, Tuple
import botocore
from botocore.exceptions import ClientError

import pandas as pd
import awswrangler as wr
from urllib.parse import urlparse
from awswrangler.exceptions import NoFilesFound
from sagemaker.core.resources import (
    TrainingJob,
    ModelPackageGroup,
)

# Workbench Imports
from workbench.core.artifacts.aws_artifact import AWSArtifact
from workbench.core.model_types import ModelType, ModelFramework  # noqa: F401 (re-exported)
from workbench.utils.aws_utils import newest_path, pull_s3_data, dict_to_aws_tags
from workbench.utils.metrics_utils import (
    default_inference_run,
    reorder_cm_df,
    reorder_metrics_df,
    resolve_primary_target,
)
from workbench.utils.s3_utils import compute_s3_object_hash, read_s3_json
from workbench.utils.shap_utils import get_shap_importance, get_shap_values, get_shap_feature_values
from workbench.utils.deprecated_utils import deprecated
from workbench.utils.target_transform import forward_predictions, resolve_target_transforms
from workbench.utils.model_utils import (
    get_model_hyperparameters,
    copy_model_artifacts,
    pull_oof_predictions,
)
from workbench.utils.training_job_utils import (
    get_hpo_importance,
    get_hpo_results,
    get_hpo_search_space,
    get_training_utilization,
)


class ModelImages:
    """Class for retrieving workbench inference images"""

    # Account ID
    ECR_PUBLIC_ACCOUNT_ID = "507740646243"

    # Image name mappings
    IMAGE_NAMES = {
        "base_training": "py312-base-training",
        "base_inference": "py312-base-inference",
        "pytorch_chem_training": "py312-pytorch-chem-training",
        "pytorch_chem_inference": "py312-pytorch-chem-inference",
        "pytorch_chem_gpu_inference": "py312-pytorch-chem-gpu-inference",
    }

    @classmethod
    def get_image_uri(cls, region: str, image_type: str, version: str = "latest", architecture: str = "x86_64") -> str:
        """
        Dynamically construct ECR image URI.

        Args:
            region (str): AWS region (e.g., 'us-east-1', 'us-west-2')
            image_type (str): Type of image (e.g., 'training', 'inference', 'pytorch_training')
            version (str): Image version (e.g., '0.1', '0.2' defaults to 'latest')
            architecture (str): CPU architecture (default: 'x86_64', currently unused but kept for compatibility)

        Returns:
            str: ECR image URI string
        """
        if image_type not in cls.IMAGE_NAMES:
            raise ValueError(f"Unknown image_type: {image_type}. Valid types: {list(cls.IMAGE_NAMES.keys())}")

        image_name = cls.IMAGE_NAMES[image_type]
        uri = f"{cls.ECR_PUBLIC_ACCOUNT_ID}.dkr.ecr.{region}.amazonaws.com/aws-ml-images/{image_name}:{version}"

        return uri


# Sentinel: endpoint_inference_path not computed yet (None is a valid computed value)
_UNSET = object()


class ModelCore(AWSArtifact):
    """ModelCore: Workbench ModelCore Class

    Common Usage:
        ```python
        my_model = ModelCore(model_name)
        my_model.summary()
        my_model.details()
        ```
    """

    def __init__(self, model_name: str, **kwargs):
        """ModelCore Initialization
        Args:
            model_name (str): Name of Model in Workbench.
            **kwargs: Additional keyword arguments
        """

        # Make sure the model name is valid
        self.is_name_valid(model_name, delimiter="-", lower_case=False)

        # Call SuperClass Initialization
        super().__init__(model_name, **kwargs)

        # Initialize our class attributes
        self.latest_model = None
        self.model_type = ModelType.UNKNOWN
        self.model_training_path = None
        self._endpoint_inference_path = None

        # Grab an Cloud Platform Meta object and pull information for this Model
        self.model_meta = self.meta.model(self.name)
        if self.model_meta is None:
            self.log.warning(f"Could not find model {self.name} within current visibility scope")
            return
        else:
            # Is this a model package group without any models?
            if len(self.model_meta["ModelPackageList"]) == 0:
                self.log.critical(f"Model Group {self.name} has no Model Packages!")
                self.latest_model = None
                self.training_job_name = None
                self.add_health_tag("model_not_found")
                return
            try:
                self.latest_model = self.model_meta["ModelPackageList"][0]
                self.description = self.latest_model.get("ModelPackageDescription", "-")
                self.training_job_name = self._extract_training_job_name()
                self.model_type = self._get_model_type()
                self.model_framework = self._get_model_framework()
            except (IndexError, KeyError):
                self.log.critical(f"Model {self.name} appears to be malformed. Delete and recreate it!")
                return

        # Set the Model Training S3 Path
        self.model_training_path = f"{self.models_s3_path}/{self.name}/training"

        # Endpoint Inference Path is computed lazily on first access (see property)
        self._endpoint_inference_path = _UNSET

        # Call SuperClass Post Initialization
        super().__post_init__()

        # All done
        self.log.info(f"Model Initialized: {self.name}")

    def refresh_meta(self):
        """Refresh the Artifact's metadata"""
        self.model_meta = self.meta.model(self.name)
        self.latest_model = self.model_meta["ModelPackageList"][0]
        self.description = self.latest_model.get("ModelPackageDescription", "-")
        self.training_job_name = self._extract_training_job_name()

    def exists(self) -> bool:
        """Does the model metadata exist in the AWS Metadata?"""
        if self.model_meta is None:
            self.log.info(f"Model {self.name} not found in AWS Metadata!")
            return False
        return True

    def health_check(self, deep: bool = False) -> list[str]:
        """Perform a health check on this model

        Args:
            deep (bool): If True, perform more extensive (expensive) health checks (default: False)

        Returns:
            list[str]: List of health issues
        """
        # Call the base class health check
        health_issues = super().health_check(deep=deep)

        # Check if the model exists
        if self.latest_model is None:
            health_issues.append("model_not_found")

        # Model Type
        if self._get_model_type() == ModelType.UNKNOWN:
            health_issues.append("model_type_unknown")
        else:
            self.remove_health_tag("model_type_unknown")

        # Deep checks (expensive API/S3 calls)
        if deep:
            # Model Performance Metrics
            needs_metrics = self.model_type in {
                ModelType.REGRESSOR,
                ModelType.UQ_REGRESSOR,
                ModelType.ENSEMBLE_REGRESSOR,
                ModelType.CLASSIFIER,
            }
            if needs_metrics and self.get_inference_metrics() is None:
                health_issues.append("metrics_needed")
            else:
                self.remove_health_tag("metrics_needed")

            # Endpoint
            if not self.endpoints():
                health_issues.append("no_endpoint")
            else:
                self.remove_health_tag("no_endpoint")

        return health_issues

    def sagemaker_model_object(self) -> dict:
        """Return info about the latest AWS Sagemaker Model for this Workbench Model

        Returns:
           dict: Model data URL and container image URI
        """
        return {
            "model_data_url": self.model_data_url(),
            "image_uri": self.container_image(),
        }

    def list_inference_runs(self) -> list[str]:
        """List the inference runs for this model

        Returns:
            list[str]: List of inference runs
        """

        # Check if we have a model (if not return empty list)
        if self.latest_model is None:
            return []

        # Check if we have model training metrics in our metadata
        have_training = True if self.workbench_meta().get("workbench_training_metrics") else False

        # Now grab the list of directories from our inference path
        inference_runs = []
        if self.endpoint_inference_path:
            directories = wr.s3.list_directories(path=self.endpoint_inference_path + "/")
            inference_runs = [urlparse(directory).path.split("/")[-2] for directory in directories]

        # We're going to add the training capture to the end of the list
        if have_training:
            inference_runs.append("training")
        return inference_runs

    def default_inference_run(self) -> Union[str, None]:
        """Resolve the default inference capture name for this model.

        Priority: full_cross_fold -> test_inference -> first available inference run.
        The training capture is excluded from this resolution.

        Returns:
            str | None: The capture name, or None if no inference runs exist.
        """
        return default_inference_run(self.list_inference_runs())

    def delete_inference_run(self, inference_run_name: str):
        """Delete the inference run for this model

        Args:
            inference_run_name (str): Name of the inference run
        """
        if inference_run_name in ("training", "validation"):
            self.log.warning("Cannot delete model training data!")
            return

        if self.endpoint_inference_path:
            full_path = f"{self.endpoint_inference_path}/{inference_run_name}"
            # Check if there are any objects at the path
            if wr.s3.list_objects(full_path):
                wr.s3.delete_objects(path=full_path)
                self.log.important(f"Deleted inference run {inference_run_name} for {self.name}")
            else:
                self.log.warning(f"Inference run {inference_run_name} not found for {self.name}!")
        else:
            self.log.important(f"No inference data found for {self.name}!")

    def get_inference_metrics(self, capture_name: str = "default") -> Union[pd.DataFrame, None]:
        """Retrieve the inference performance metrics for this model

        Args:
            capture_name (str, optional): Specific capture_name (default: "default")
        Returns:
            pd.DataFrame: DataFrame of the Model Metrics

        Note:
            With "default" this resolves via default_inference_run()
            (full_cross_fold -> test_inference -> first run).
        """
        # Resolve the default capture (full_cross_fold -> test_inference -> first run)
        if capture_name == "default":
            run = self.default_inference_run()
            if run:
                return self.get_inference_metrics(run)
            else:
                self.log.important(f"No performance metrics found for {self.name}!")
                return None

        # Grab the metrics captured during model training (could return None)
        if capture_name == "training":
            # Sanity check the workbench metadata
            if self.workbench_meta() is None:
                error_msg = f"Model {self.name} has no workbench_meta(). Either onboard() or delete this model!"
                self.log.critical(error_msg)
                raise ValueError(error_msg)

            metrics = self.workbench_meta().get("workbench_training_metrics")
            return pd.DataFrame.from_dict(metrics) if metrics else None

        else:  # Specific capture_name (could return None)
            s3_path = f"{self.endpoint_inference_path}/{capture_name}/inference_metrics.csv"
            metrics = pull_s3_data(s3_path)
            if metrics is not None:
                return metrics
            else:
                self.log.warning(f"Performance metrics {capture_name} not found for {self.name}!")
                return None

    def confusion_matrix(self, capture_name: str = "default") -> Union[pd.DataFrame, None]:
        """Retrieve the confusion_matrix for this model

        Args:
            capture_name (str, optional): Specific capture_name or "training" (default: "default")
        Returns:
            pd.DataFrame: DataFrame of the Confusion Matrix (might be None)
        """

        # Sanity check the workbench metadata
        if self.workbench_meta() is None:
            error_msg = f"Model {self.name} has no workbench_meta(). Either onboard() or delete this model!"
            self.log.critical(error_msg)
            raise ValueError(error_msg)

        # Resolve the default capture (full_cross_fold -> test_inference -> first run)
        if capture_name == "default":
            run = self.default_inference_run()
            return self.confusion_matrix(run) if run else None

        # Grab the confusion matrix captured during model training (could return None)
        if capture_name == "training":
            cm = self.workbench_meta().get("workbench_training_cm")
            return pd.DataFrame.from_dict(cm) if cm else None

        else:  # Specific capture_name
            s3_path = f"{self.endpoint_inference_path}/{capture_name}/inference_cm.csv"
            cm = pull_s3_data(s3_path)
            if cm is not None:
                return cm
            else:
                self.log.warning(f"Confusion Matrix {capture_name} not found for {self.name}!")
                return None

    def size(self) -> float:
        """Return the size of this data in MegaBytes"""
        return 0.0

    def aws_meta(self) -> dict:
        """Get ALL the AWS metadata for this artifact"""
        return self.model_meta

    def arn(self) -> str:
        """AWS ARN (Amazon Resource Name) for the Model Package Group"""
        return self.group_arn()

    def group_arn(self) -> Union[str, None]:
        """AWS ARN (Amazon Resource Name) for the Model Package Group"""
        return self.model_meta["ModelPackageGroupArn"] if self.model_meta else None

    def model_package_arn(self) -> Union[str, None]:
        """AWS ARN (Amazon Resource Name) for the Latest Model Package (within the Group)"""
        if self.latest_model is None:
            return None
        return self.latest_model["ModelPackageArn"]

    def container_info(self) -> Union[dict, None]:
        """Container Info for the Latest Model Package"""
        return self.latest_model["InferenceSpecification"]["Containers"][0] if self.latest_model else None

    def container_image(self) -> str:
        """Container Image for the Latest Model Package"""
        info = self.container_info()
        if info is None:
            raise ValueError(f"Model {self.name} has no registered packages — delete and recreate it")
        return info["Image"]

    def aws_url(self):
        """The AWS URL for looking at/querying this model"""
        return f"https://{self.aws_region}.console.aws.amazon.com/athena/home"

    def created(self) -> datetime:
        """Return the datetime when this artifact was created"""
        if self.latest_model is None:
            return "-"
        return self.latest_model["CreationTime"]

    def modified(self) -> datetime:
        """Return the datetime when this artifact was last modified"""
        if self.latest_model is None:
            return "-"
        return self.latest_model["CreationTime"]

    def hash(self) -> Optional[str]:
        """Return the hash for this artifact

        Returns:
            Optional[str]: The hash for this artifact
        """
        model_url = self.model_data_url()
        return compute_s3_object_hash(model_url, self.boto3_session)

    def register_endpoint(self, endpoint_name: str):
        """Add this endpoint to the set of registered endpoints for the model

        Args:
            endpoint_name (str): Name of the endpoint
        """
        self.log.important(f"Registering Endpoint {endpoint_name} with Model {self.name}...")
        registered_endpoints = set(self.workbench_meta().get("workbench_registered_endpoints", []))
        registered_endpoints.add(endpoint_name)
        self.upsert_workbench_meta({"workbench_registered_endpoints": list(registered_endpoints)})

        # Remove any health tags
        self.remove_health_tag("no_endpoint")

        # A new endpoint means our inference path is stale; recompute on next access
        time.sleep(2)  # Give the AWS Metadata a chance to update
        self._endpoint_inference_path = _UNSET

    def remove_endpoint(self, endpoint_name: str):
        """Remove this endpoint from the set of registered endpoints for the model

        Args:
            endpoint_name (str): Name of the endpoint
        """
        self.log.important(f"Removing Endpoint {endpoint_name} from Model {self.name}...")
        try:
            registered_endpoints = set(self.workbench_meta().get("workbench_registered_endpoints", []))
            registered_endpoints.discard(endpoint_name)
            self.upsert_workbench_meta({"workbench_registered_endpoints": list(registered_endpoints)})
        except AttributeError:
            self.log.warning(f"Model {self.name} probably doesn't exist, skipping endpoint removal")
            return

        # If we have NO endpionts, then set a health tags
        if not registered_endpoints:
            self.add_health_tag("no_endpoint")
            self.details()

        # A new endpoint means we need to refresh our inference path
        time.sleep(2)

    def endpoints(self) -> list[str]:
        """Get the list of registered endpoints for this Model

        Returns:
            list[str]: List of registered endpoints
        """
        return self.workbench_meta().get("workbench_registered_endpoints", [])

    @property
    def endpoint_inference_path(self) -> Union[str, None]:
        """S3 path for this model's endpoint inference data (lazy; None if no endpoints)"""
        if self._endpoint_inference_path is _UNSET:
            self._endpoint_inference_path = self.get_endpoint_inference_path()
        return self._endpoint_inference_path

    def get_endpoint_inference_path(self) -> Union[str, None]:
        """Get the S3 Path for the Inference Data

        Returns:
            str: S3 Path for the Inference Data (or None if not found)
        """

        # Look for any Registered Endpoints
        registered_endpoints = self.workbench_meta().get("workbench_registered_endpoints")
        if not registered_endpoints:
            self.log.info(f"No registered endpoints found for {self.name}!")
            return None

        # Note: We may have 0 to N endpoints, so we find the one with the most recent artifacts
        base = self.endpoints_s3_path
        endpoint_inference_paths = [f"{base}/{e}/inference" for e in registered_endpoints]
        return newest_path(endpoint_inference_paths, self.sm_session)

    def set_target(self, target_column: str):
        """Set the target for this Model

        Args:
            target_column (str): Target column for this Model
        """
        self.upsert_workbench_meta({"workbench_model_target": target_column})

    def set_features(self, feature_columns: list[str]):
        """Set the features for this Model

        Args:
            feature_columns (list[str]): List of feature columns
        """
        self.upsert_workbench_meta({"workbench_model_features": feature_columns})

    def target(self) -> Union[str, list[str], None]:
        """Return the target for this Model (if supervised, else None)

        Returns:
            Union[str, list[str], None]: Target column(s) for this Model (if supervised, else None)
        """
        return self.workbench_meta().get("workbench_model_target")  # Returns None if not found

    def features(self) -> Union[list[str], None]:
        """Return a list of features used for this Model

        Returns:
            list[str]: List of features used for this Model
        """
        return self.workbench_meta().get("workbench_model_features")  # Returns None if not found

    def class_labels(self) -> Union[list[str], None]:
        """Return the class labels for this Model (if it's a classifier)

        Returns:
            list[str]: List of class labels
        """
        if self.model_type == ModelType.CLASSIFIER:
            return self.workbench_meta().get("class_labels")  # Returns None if not found
        else:
            return None

    def set_class_labels(self, labels: list[str]):
        """Set the class labels for this Model (if it's a classifier)

        Also reorders existing inference artifacts (confusion matrix and inference
        metrics) and training-time metadata to match the new label order. Reordering
        is value-preserving: per-class metrics and OvR roc_auc don't depend on the
        order of the other classes.

        Args:
            labels (list[str]): List of class labels in the desired order
        """
        if self.model_type != ModelType.CLASSIFIER:
            self.log.error(f"Model {self.name} is not a classifier!")
            return

        self.upsert_workbench_meta({"class_labels": labels})
        self._reorder_class_artifacts(labels)

    def _reorder_class_artifacts(self, labels: list[str]):
        """Reorder CM and metrics artifacts (S3 + metadata) to match the new label order.

        Skips artifacts whose label set doesn't match the new labels (e.g., classes
        added/removed) and warns. Best-effort: per-artifact failures are logged and
        do not abort the overall reorder.
        """
        # S3 inference runs
        if self.endpoint_inference_path:
            try:
                directories = wr.s3.list_directories(path=self.endpoint_inference_path + "/")
                run_names = [urlparse(d).path.split("/")[-2] for d in directories]
            except Exception as e:
                self.log.warning(f"Could not list inference runs for reorder: {e}")
                run_names = []

            for run in run_names:
                self._reorder_inference_run(run, labels)

        # Training-time metadata
        self._reorder_training_metadata(labels)

    def _reorder_inference_run(self, run_name: str, labels: list[str]):
        """Reorder the CM and inference metrics CSVs for a single inference run."""
        # Confusion matrix
        cm_path = f"{self.endpoint_inference_path}/{run_name}/inference_cm.csv"
        try:
            cm = pull_s3_data(cm_path)
            if cm is not None:
                reordered = reorder_cm_df(cm, labels)
                if reordered is not None:
                    wr.s3.to_csv(reordered, cm_path, index=False)
                    self.log.info(f"Reordered confusion matrix for inference run '{run_name}'")
                else:
                    self.log.warning(f"Skipping CM reorder for '{run_name}': labels do not match new label set")
        except Exception as e:
            self.log.warning(f"Failed to reorder CM for '{run_name}': {e}")

        # Inference metrics
        metrics_path = f"{self.endpoint_inference_path}/{run_name}/inference_metrics.csv"
        try:
            metrics = pull_s3_data(metrics_path)
            if metrics is not None:
                reordered = reorder_metrics_df(metrics, labels)
                if reordered is not None:
                    wr.s3.to_csv(reordered, metrics_path, index=False)
                    self.log.info(f"Reordered inference metrics for inference run '{run_name}'")
                else:
                    self.log.warning(f"Skipping metrics reorder for '{run_name}': cannot identify label column")
        except Exception as e:
            self.log.warning(f"Failed to reorder metrics for '{run_name}': {e}")

    def _reorder_training_metadata(self, labels: list[str]):
        """Reorder workbench_training_metrics and workbench_training_cm in metadata."""
        meta = self.workbench_meta() or {}
        new_set = set(labels)

        cm_dict = meta.get("workbench_training_cm")
        if cm_dict:
            cm = pd.DataFrame.from_dict(cm_dict)
            # Migrate legacy format where labels were the index
            if "labels" not in cm.columns and set(cm.index) == new_set:
                cm = cm.reset_index().rename(columns={"index": "labels"})
            reordered = reorder_cm_df(cm, labels)
            if reordered is not None:
                self.upsert_workbench_meta({"workbench_training_cm": reordered.to_dict()})
                self.log.info("Reordered training-time confusion matrix")
            else:
                self.log.warning("Skipping training CM reorder: labels do not match new label set")

        metrics_dict = meta.get("workbench_training_metrics")
        if metrics_dict:
            metrics = pd.DataFrame.from_dict(metrics_dict)
            reordered = reorder_metrics_df(metrics, labels)
            if reordered is not None:
                self.upsert_workbench_meta({"workbench_training_metrics": reordered.to_dict()})
                self.log.info("Reordered training-time metrics")
            else:
                self.log.warning("Skipping training metrics reorder: cannot identify label column")

    def hyperparameters(self) -> Union[dict, None]:
        """The hyperparameters used to train this Model.

        Returns:
            dict: The hyperparameters used during training, or None if not found
        """
        return get_model_hyperparameters(self)

    def target_transform(self) -> Union[object, dict]:
        """The target transform this Model trained with (identity for a raw target).

        Returns:
            The transform for a single-target model, or ``{target: transform}`` for a
            multi-target one.
        """
        targets = self.target()
        target_list = targets if isinstance(targets, list) else [targets]
        transforms = resolve_target_transforms((self.hyperparameters() or {}).get("target_transform"), target_list)
        return transforms if isinstance(targets, list) else transforms[targets]

    def hpo_results(self) -> Union[dict, None]:
        """The hyperparameter-search results for this Model.

        A None return means this model was not hyperparameter-searched, so this doubles as
        the "was this an HPO model?" check.

        Returns:
            dict: The published config, the search's own values, and a ``trials``
                DataFrame. None if the model has no search artifacts.
        """
        return get_hpo_results(self)

    def hpo_search_space(self) -> Union[pd.DataFrame, None]:
        """The HPO search space for this Model's framework.

        What a search *would* explore, and where each knob sits untuned. This is the
        framework's full default space — for the space a particular search used, read the
        ``hyperparameters`` column of :meth:`hpo_results`' ``trials`` frame; to search a
        subset, set ``hpo["search_space"]`` at training time.

        Returns:
            pd.DataFrame: one row per knob with pinned ``knob`` / ``default`` / ``dist``
                columns, plus ``spec`` — a JSON object of the fields that ``dist`` has
                (bounds for a range, options for a categorical). None if the framework
                has no HPO support.
        """
        return get_hpo_search_space(self)

    def hpo_importance(self) -> Union[pd.DataFrame, None]:
        """Which knobs actually moved the objective in this Model's search.

        Read ``importance`` and ``effect`` together: importance is a share of the total and
        always sums to 1, so it ranks knobs but cannot tell you whether the total was worth
        anything. Effect is the absolute move as a percentage of the objective.

        Returns:
            pd.DataFrame: one row per searched knob, most important first, with ``knob``,
                ``importance``, ``effect``, and ``best``. None if the model was not
                searched, or had too few scored trials to estimate.
        """
        return get_hpo_importance(self)

    def training_utilization(self) -> Union[pd.DataFrame, None]:
        """Was this Model's training instance the right pick?

        A ``gpu_per_device`` median above ~70% means GPU-bound and sized about right; below
        ~30% means the GPU sat idle. High ``cpu_per_core`` beside low ``gpu_per_device``
        points at featurization rather than the model.

        Returns:
            pd.DataFrame: one row per metric with ``mean``, ``median``, and ``peak``, the
                hardware on the index name. None for a model copy, or a job past
                CloudWatch's 15-day retention of 1-minute data.
        """
        return get_training_utilization(self)

    def summary(self) -> dict:
        """Summary information about this Model

        Returns:
            dict: Dictionary of summary information about this Model
        """
        self.log.info("Computing Model Summary...")
        summary = super().summary()
        summary["hyperparameters"] = self.hyperparameters()
        return summary

    def details(self) -> dict:
        """Additional Details about this Model

        Returns:
            dict: Dictionary of details about this Model
        """
        self.log.info("Computing Model Details...")
        details = self.summary()
        details["pipeline"] = self.get_pipeline()
        details["model_type"] = self.model_type.value
        details["model_package_group_arn"] = self.group_arn()
        details["model_package_arn"] = self.model_package_arn()

        # Sanity check is we have models in the group
        if self.latest_model is None:
            self.log.warning(f"Model Package Group {self.name} has no models!")
            return details

        # Grab the Model Details
        details["description"] = self.latest_model.get("ModelPackageDescription", "-")
        details["version"] = self.latest_model["ModelPackageVersion"]
        details["status"] = self.latest_model["ModelPackageStatus"]
        details["approval_status"] = self.latest_model.get("ModelApprovalStatus", "unknown")
        details["image"] = self.container_image().split("/")[-1]  # Shorten the image uri
        details["hyperparameters"] = self.hyperparameters()

        # Grab the inference and container info
        inference_spec = self.latest_model["InferenceSpecification"]
        container_info = self.container_info()
        details["framework"] = container_info.get("Framework", "unknown")
        details["framework_version"] = container_info.get("FrameworkVersion", "unknown")
        details["inference_types"] = inference_spec.get("SupportedRealtimeInferenceInstanceTypes", [])
        details["transform_types"] = inference_spec.get("SupportedTransformInstanceTypes", [])
        details["content_types"] = inference_spec.get("SupportedContentTypes", ["text/csv"])
        details["response_types"] = inference_spec.get("SupportedResponseMIMETypes", ["text/csv"])

        # Grab the inference metadata
        details["inference_meta"] = self.get_inference_metadata()

        # Return the details
        return details

    # Training View for this model
    def training_view(self):
        """Get the training view for this model"""
        from workbench.core.artifacts.feature_set_core import FeatureSetCore
        from workbench.core.views import View
        from workbench.core.views.view_utils import create_model_training_view

        # Grab our FeatureSet
        fs = FeatureSetCore(self.get_input())

        # Get the model's training view name from metadata
        my_model_training_view = self.workbench_meta().get("workbench_training_view")
        if my_model_training_view:
            view = View(fs, my_model_training_view, auto_create_view=False)
            if view.exists():
                return view

        # No model-specific training view: create a default one (all rows, weight 1.0)
        self.log.error(f"No model training view for {self.name}, creating a default view...")
        default_view_name = f"{self.name.replace('-', '_')}_training_default".lower()
        aws_cols = ["write_time", "api_invocation_time", "is_deleted", "event_time"]
        feature_columns = [c for c in fs.columns if c not in aws_cols]
        create_model_training_view(fs.data_source, default_view_name, feature_columns, fs.id_column)
        self.upsert_workbench_meta({"workbench_training_view": default_view_name})
        return View(fs, default_view_name, auto_create_view=False)

    # Pipeline for this model
    def get_pipeline(self) -> str:
        """Get the pipeline for this model"""
        return self.workbench_meta().get("workbench_pipeline")

    def set_pipeline(self, pipeline: str):
        """Set the pipeline for this model

        Args:
            pipeline (str): Pipeline that was used to create this model
        """
        self.upsert_workbench_meta({"workbench_pipeline": pipeline})

    def expected_meta(self) -> list[str]:
        """Metadata we expect to see for this Model when it's ready
        Returns:
            list[str]: List of expected metadata keys
        """
        # Our current list of expected metadata, we can add to this as needed
        return ["workbench_status", "workbench_training_metrics", "workbench_training_cm"]

    def is_model_unknown(self) -> bool:
        """Is the Model Type unknown?"""
        return self.model_type == ModelType.UNKNOWN

    def _determine_model_type(self):
        """Internal: Determine the Model Type"""
        model_type = input("Model Type? (classifier, regressor, uq_regressor, unsupervised, transformer): ")
        if model_type == "classifier":
            self._set_model_type(ModelType.CLASSIFIER)
        elif model_type == "regressor":
            self._set_model_type(ModelType.REGRESSOR)
        elif model_type == "uq_regressor":
            self._set_model_type(ModelType.UQ_REGRESSOR)
        elif model_type == "ensemble_regressor":
            self._set_model_type(ModelType.ENSEMBLE_REGRESSOR)
        elif model_type == "proxmity":
            self._set_model_type(ModelType.PROXIMITY)
        elif model_type == "transformer":
            self._set_model_type(ModelType.TRANSFORMER)
        else:
            self.log.warning(f"Unknown Model Type {model_type}!")
            self._set_model_type(ModelType.UNKNOWN)

    def onboard(self, ask_everything=False) -> bool:
        """This is an interactive method that will onboard the Model (make it ready)

        Args:
            ask_everything (bool, optional): Ask for all the details. Defaults to False.

        Returns:
            bool: True if the Model is successfully onboarded, False otherwise
        """
        # Set the status to onboarding
        self.set_status("onboarding")

        # Determine the Model Type
        while self.is_model_unknown():
            self._determine_model_type()

        # Determine the Target Column (can be None)
        target_column = self.target()
        if target_column is None or ask_everything:
            target_column = input("Target Column? (for unsupervised/transformer just type None): ")
            if target_column in ["None", "none", ""]:
                target_column = None

        # Determine the Feature Columns
        feature_columns = self.features()
        if feature_columns is None or ask_everything:
            feature_columns = input("Feature Columns? (use commas): ")
            feature_columns = [e.strip() for e in feature_columns.split(",")]
            if feature_columns in [["None"], ["none"], [""]]:
                feature_columns = None

        # Registered Endpoints?
        endpoints = self.endpoints()
        if not endpoints or ask_everything:
            endpoints = input("Register Endpoints? (use commas for multiple): ")
            endpoints = [e.strip() for e in endpoints.split(",")]
            if endpoints in [["None"], ["none"], [""]]:
                endpoints = None

        # Model Owner?
        owner = self.get_owner()
        if owner in [None, "unknown"] or ask_everything:
            owner = input("Model Owner: ")
            if owner in ["None", "none", ""]:
                owner = "unknown"

        # Model Class Labels (if it's a classifier)
        if self.model_type == ModelType.CLASSIFIER:
            class_labels = self.class_labels()
            if class_labels is None or ask_everything:
                class_labels = input("Class Labels? (use commas): ")
                class_labels = [e.strip() for e in class_labels.split(",")]
                if class_labels in [["None"], ["none"], [""]]:
                    class_labels = None
            self.set_class_labels(class_labels)

        # Now that we have all the details, let's onboard the Model with all the args
        return self.onboard_with_args(self.model_type, target_column, feature_columns, endpoints, owner)

    def onboard_with_args(
        self,
        model_type: ModelType,
        target_column: str = None,
        feature_list: list = None,
        endpoints: list = None,
        owner: str = None,
    ) -> bool:
        """Onboard the Model with the given arguments

        Args:
            model_type (ModelType): Model Type
            target_column (str): Target Column
            feature_list (list): List of Feature Columns
            endpoints (list, optional): List of Endpoints. Defaults to None.
            owner (str, optional): Model Owner. Defaults to None.
        Returns:
            bool: True if the Model is successfully onboarded, False otherwise
        """
        # Set the status and all the details in one write (each upsert is its own AWS call)
        self.model_type = model_type
        details = {"workbench_status": "onboarding", "workbench_model_type": model_type.value}
        if target_column:
            details["workbench_model_target"] = target_column
        if feature_list:
            details["workbench_model_features"] = feature_list
        if owner:
            details["workbench_owner"] = owner
        self.upsert_workbench_meta(details)
        if endpoints:
            for endpoint in endpoints:
                self.register_endpoint(endpoint)

        # Load the training metrics
        self._load_training_metrics()

        # Load the hyperparameters
        self._load_hyperparameters()

        # Clear the onboarding health tags and mark ready in one write
        onboarding_tags = {"needs_onboard", "model_type_unknown"}
        health_tags = [tag for tag in self.get_health_tags() if tag not in onboarding_tags]
        self.upsert_workbench_meta(
            {"workbench_health_tags": self.tag_delimiter.join(health_tags), "workbench_status": "ready"}
        )

        # Run a health check and refresh the meta
        time.sleep(2)  # Give the AWS Metadata a chance to update
        self.health_check(deep=True)
        self.refresh_meta()
        self.details()
        self.generate_auto_report()
        return True

    def model_data_url(self) -> Optional[str]:
        """Retrieve the ModelDataUrl from the model's AWS metadata.

        Returns:
            Optional[str]: The ModelDataUrl if available, otherwise None.
        """
        meta = self.aws_meta()
        try:
            return meta["ModelPackageList"][0]["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
        except (KeyError, IndexError, TypeError):
            return None

    @deprecated(version="0.9")
    def source_dir_url(self) -> Optional[str]:
        """Retrieve the model source directory from the model's AWS metadata.

        Returns:
            Optional[str]: The model source directory if available, otherwise None.
        """
        meta = self.aws_meta()
        try:
            return meta["ModelPackageList"][0]["InferenceSpecification"]["Containers"][0]["Environment"][
                "SAGEMAKER_SUBMIT_DIRECTORY"
            ]
        except (KeyError, IndexError, TypeError):
            return None

    @deprecated(version="0.9")
    def entry_point(self) -> Optional[str]:
        """Retrieve the entry point from the model's AWS metadata.

        Returns:
            Optional[str]: The entry point if available, otherwise None.
        """
        meta = self.aws_meta()
        try:
            return meta["ModelPackageList"][0]["InferenceSpecification"]["Containers"][0]["Environment"][
                "SAGEMAKER_PROGRAM"
            ]
        except (KeyError, IndexError, TypeError):
            return None

    def shap_importance(self) -> Optional[List[Tuple[str, float]]]:
        """Retrieve the SHAP Feature Importance for this model.

        Returns:
            Optional[List[Tuple[str, float]]]: List of tuples containing feature names and their importance scores
        """
        return get_shap_importance(self.model_training_path)

    def shap_values(self) -> Optional[Union[pd.DataFrame, Dict[str, pd.DataFrame]]]:
        """Retrieve the SHAP values (contributions) for this model.

        Returns:
            Optional[Union[pd.DataFrame, dict]]: SHAP values (DataFrame or dict of DataFrames for multiclass)
        """
        return get_shap_values(self.model_training_path, self.class_labels())

    def shap_feature_values(self) -> Optional[pd.DataFrame]:
        """Retrieve the feature values for SHAP sample rows (used for plot coloring).

        Returns:
            Optional[pd.DataFrame]: Feature values for SHAP sample rows
        """
        return get_shap_feature_values(self.model_training_path)

    def supported_inference_instances(self) -> Optional[list]:
        """Retrieve the supported endpoint inference instance types

        Returns:
            Optional[list]: List of supported inference instance types
        """
        meta = self.aws_meta()
        try:
            return meta["ModelPackageList"][0]["InferenceSpecification"]["SupportedRealtimeInferenceInstanceTypes"]
        except (KeyError, IndexError, TypeError):
            return None

    # Source-bound metadata that must NOT carry to a copy: its endpoints, transient
    # health tags, and its training view (managed_delete uses workbench_training_view,
    # so carrying it would make deleting the copy drop the SOURCE's Athena view).
    _COPY_META_SKIP = {
        "workbench_registered_endpoints",
        "workbench_health_tags",
        "workbench_training_view",
        "workbench_reports",
    }

    def copy(self, dst_name: str, owner: str = None) -> "ModelCore":
        """Copy this model to a new model group (no retraining).

        Clones the model package (container spec + a frozen copy of the model
        artifact), the workbench metadata, and the training-capture files
        (oof_predictions.csv, val_predictions.csv + SHAP) so cross_fold_inference resolves on
        the copy. Used to snapshot a winning challenger into a stable, date-stamped
        promoted model. Overwrites dst if it exists.

        Args:
            dst_name (str): Name of the new model group
            owner (str, optional): Owner for the copy; overrides the source's owner
                (e.g. a promoted copy is "Pro-{owner}", not the source's "DT")

        Returns:
            ModelCore: The newly created model (same class as the receiver -- an api
                Model when called on one, so it has to_endpoint() etc.)
        """
        if self.latest_model is None:
            raise ValueError(f"Cannot copy {self.name}: no registered model package")

        # Capture source container/metadata before any dst mutations
        src_spec = self.latest_model["InferenceSpecification"]
        src_meta = self.workbench_meta() or {}

        # Overwrite-safe: no-op if dst is absent, else clears the group + its S3 dir
        ModelCore.managed_delete(dst_name)

        # Stage the copy's S3 artifacts (frozen model.tar.gz + training-capture files)
        # under the copy's own training dir; returns the frozen artifact URL.
        frozen_url = copy_model_artifacts(self, dst_name)

        # Rebuild the container from create-valid fields only, repointing the artifact
        # URL to the frozen copy and skipping describe's read-only fields (ModelDataETag,
        # IsCheckpoint). The image is addressed by the source's digest, so the copy serves
        # on the image its model script was generated against wherever the tag points.
        src_container = src_spec["Containers"][0]
        image = src_container["Image"]
        if src_container.get("ImageDigest"):
            repository, _, name = image.split("@")[0].rpartition("/")
            image = f"{repository}/{name.split(':')[0]}@{src_container['ImageDigest']}"
        container = {"Image": image, "ModelDataUrl": frozen_url}
        for field in ("Environment", "Framework", "FrameworkVersion"):
            if field in src_container:
                container[field] = src_container[field]

        # Carry source metadata (incl. type/framework/status) as group tags so the copy
        # lands fully typed and ready -- set at create time to avoid the init flagging it
        # unknown/needs_onboard before tags exist.
        carried = {k: v for k, v in src_meta.items() if k not in self._COPY_META_SKIP}
        if owner:
            carried["workbench_owner"] = owner
        ModelPackageGroup.create(
            model_package_group_name=dst_name,
            model_package_group_description=self.description,
            tags=dict_to_aws_tags(carried),
            session=self.boto3_session,
        )
        # boto3 (not the V3 SDK) -- see create_and_register_model for the SDK bug
        self.sm_client.create_model_package(
            ModelPackageGroupName=dst_name,
            ModelPackageDescription=self.description,
            InferenceSpecification={
                "Containers": [container],
                "SupportedContentTypes": src_spec.get("SupportedContentTypes", ["text/csv"]),
                "SupportedResponseMIMETypes": src_spec.get("SupportedResponseMIMETypes", ["text/csv"]),
            },
            ModelApprovalStatus="Approved",
        )
        self.log.important(f"Copied model {self.name} -> {dst_name}")
        # Same class as the receiver, so Model(...).copy() returns an api Model (with
        # to_endpoint etc.), not a bare ModelCore.
        return type(self)(dst_name)

    def delete(self):
        """Delete the Model Packages and the Model Group"""
        if not self.exists():
            self.log.warning(f"Trying to delete a Model that doesn't exist: {self.name}")

        # Call the Class Method to delete the Model Group
        ModelCore.managed_delete(model_group_name=self.name)

    @classmethod
    def managed_delete(cls, model_group_name: str):
        """Delete the Model Packages, Model Group, and S3 Storage Objects

        Args:
            model_group_name (str): The name of the Model Group to delete
        """
        # Check if the model group exists in SageMaker
        try:
            model_group = ModelPackageGroup.get(model_group_name, session=cls.boto3_session)
        except ClientError as e:
            if e.response["Error"]["Code"] in ["ValidationException", "ResourceNotFound"]:
                cls.log.info(f"Model Group {model_group_name} not found!")
                return
            else:
                raise  # Re-raise unexpected errors

        # Clean up model-owned training view and weights table (before deleting model metadata)
        cls._delete_model_training_artifacts(model_group_name)

        # FIXME: V3 SDK Bug — ModelPackage.get_all() iterator calls refresh() on each package,
        # which does describe_model_package(ModelPackageName=None) because the versioned package
        # object never gets its model_package_name populated (same root cause as the create bug).
        # Using boto3 as workaround.
        # No existing GitHub issue — consider filing on https://github.com/aws/sagemaker-core/issues
        try:
            packages = cls.sm_client.list_model_packages(ModelPackageGroupName=model_group_name)
            for package in packages.get("ModelPackageSummaryList", []):
                package_arn = package["ModelPackageArn"]
                cls.log.info(f"Deleting Model Package {package_arn}...")
                cls.sm_client.delete_model_package(ModelPackageName=package_arn)
        except ClientError as e:
            cls.log.error(f"Error while deleting model packages: {e}")
            raise

        # Delete the Model Package Group
        cls.log.info(f"Deleting Model Group {model_group_name}...")
        model_group.delete()

        # Delete S3 training artifacts (the model's entire dir; trailing slash keeps it
        # prefix-safe). Also clear the legacy copy location used by older model.copy()s.
        for s3_delete_path in (
            f"{cls.models_s3_path}/{model_group_name}/",
            f"{cls.models_s3_path}/training/{model_group_name}/",
        ):
            cls.log.info(f"Deleting S3 Objects at {s3_delete_path}...")
            wr.s3.delete_objects(s3_delete_path, boto3_session=cls.boto3_session)

        # Delete any dataframes that were stored in the Dataframe Cache
        cls.log.info("Deleting Dataframe Cache Entries...")
        cls.df_cache.delete_recursive(model_group_name)

        # Delete any dataframes that were stored in the Dataframe Store
        cls.log.info("Deleting Dataframe Store Entries...")
        cls.df_store.delete_recursive(f"workbench/models/{model_group_name}")

        # Delete anything we might have stored in the Parameter Store
        cls.log.info("Deleting Parameter Store Entries...")
        cls.param_store.delete_recursive(f"/workbench/models/{model_group_name}")

        # Delete this Model's auto report (if any)
        cls._delete_auto_report("models", model_group_name)

    @classmethod
    def _delete_model_training_artifacts(cls, model_group_name: str):
        """Delete the model's training view and weights table from the FeatureSet's Athena database.

        Args:
            model_group_name (str): The name of the Model Group
        """
        try:
            from workbench.core.artifacts.feature_set_core import FeatureSetCore
            from workbench.core.views.view_utils import delete_table

            # Get the model's input FeatureSet and training view name
            model = cls(model_group_name)
            model_view_name = model.workbench_meta().get("workbench_training_view")
            if not model_view_name:
                return

            fs_name = model.get_input()
            fs = FeatureSetCore(fs_name)
            if not fs.exists():
                return

            base_table = fs.data_source.table
            model_view_table = f"{base_table}___{model_view_name}"
            model_roles_table = f"_{base_table}___{model_view_name}_roles"

            # Delete the model's per-row roles table
            cls.log.info(f"Deleting model roles table: {model_roles_table}")
            delete_table(model_roles_table, fs.data_source.database, cls.boto3_session)

            # Delete the model's training view
            cls.log.info(f"Deleting model training view: {model_view_table}")
            drop_view_sql = f'DROP VIEW "{model_view_table}"'
            try:
                fs.data_source.execute_statement(drop_view_sql, silence_errors=True)
            except Exception:
                cls.log.info(f"Model training view {model_view_table} not found, skipping...")
        except Exception as e:
            cls.log.warning(f"Could not clean up model training artifacts: {e}")

    def _set_model_type(self, model_type: ModelType):
        """Internal: Set the Model Type for this Model"""
        self.model_type = model_type
        self.upsert_workbench_meta({"workbench_model_type": self.model_type.value})
        self.remove_health_tag("model_type_unknown")

    def _get_model_type(self) -> ModelType:
        """Internal: Query the Workbench Metadata to get the model type
        Returns:
            ModelType: The ModelType of this Model
        Notes:
            This is an internal method that should not be called directly
            Use the model_type attribute instead
        """
        model_type = self.workbench_meta().get("workbench_model_type")
        try:
            return ModelType(model_type)
        except ValueError:
            self.log.important(f"Could not determine model type for {self.name}!")
            return ModelType.UNKNOWN

    def _set_model_framework(self, model_framework: ModelFramework):
        """Internal: Set the Model Framework for this Model"""
        self.model_framework = model_framework
        self.upsert_workbench_meta({"workbench_model_framework": self.model_framework.value})
        self.remove_health_tag("model_framework_unknown")

    def _get_model_framework(self) -> ModelFramework:
        """Internal: Query the Workbench Metadata to get the model framework
        Returns:
            ModelFramework: The ModelFramework of this Model
        Notes:
            This is an internal method that should not be called directly
            Use the model_framework attribute instead
        """
        model_framework = self.workbench_meta().get("workbench_model_framework")
        try:
            return ModelFramework(model_framework)
        except ValueError:
            self.log.important(f"Could not determine model framework for {self.name}!")
            return ModelFramework.UNKNOWN

    def _load_training_metrics(self):
        """Internal: Retrieve the training metrics and Confusion Matrix for this model
                     and load the data into the Workbench Metadata

        Notes:
            This may or may not exist based on whether we have access to TrainingJobAnalytics
        """
        # A model copy has no training job of its own, so it keeps the metrics carried over with it
        if self.training_job_name is None:
            self.log.important(f"No training job for {self.name}, keeping existing training metrics")
            return

        try:
            # V3: Use TrainingJob.get() and final_metric_data_list
            training_job = TrainingJob.get(self.training_job_name, session=self.boto3_session)
            metrics = training_job.final_metric_data_list
            if not metrics:
                df = pd.DataFrame()
            else:
                df = pd.DataFrame(
                    [{"metric_name": m.metric_name, "value": m.value, "timestamp": m.timestamp} for m in metrics]
                )
            if df.empty:
                self.log.important(f"No training job metrics found for {self.training_job_name}")
                self.upsert_workbench_meta({"workbench_training_metrics": None, "workbench_training_cm": None})
                return
            if self.model_type in [ModelType.REGRESSOR, ModelType.UQ_REGRESSOR, ModelType.ENSEMBLE_REGRESSOR]:
                if "timestamp" in df.columns:
                    df = df.drop(columns=["timestamp"])

                # We're going to pivot the DataFrame to get the desired structure
                reg_metrics_df = df.set_index("metric_name").T

                # Store and return the metrics in the Workbench Metadata
                self.upsert_workbench_meta(
                    {"workbench_training_metrics": reg_metrics_df.to_dict(), "workbench_training_cm": None}
                )
                return

        except (KeyError, botocore.exceptions.ClientError):
            self.log.important(f"No training job metrics found for {self.training_job_name}")
            # Store and return the metrics in the Workbench Metadata
            self.upsert_workbench_meta({"workbench_training_metrics": None, "workbench_training_cm": None})
            return

        # We need additional processing for classification metrics
        if self.model_type == ModelType.CLASSIFIER:
            metrics_df, cm_df = self._process_classification_metrics(df)

            # Store and return the metrics in the Workbench Metadata
            self.upsert_workbench_meta(
                {"workbench_training_metrics": metrics_df.to_dict(), "workbench_training_cm": cm_df.to_dict()}
            )

    def _load_hyperparameters(self):
        """Internal: Read hyperparameters.json from the training S3 path into Workbench meta.

        Newer training jobs write hyperparameters.json to the metrics path, letting the
        Model load them from a cheap tag read rather than downloading the model artifact.
        Legacy models predate this and are backfilled lazily in get_model_hyperparameters().
        """
        s3_path = f"{self.model_training_path}/hyperparameters.json"
        hyperparameters = read_s3_json(s3_path, self.boto3_session)
        if hyperparameters is not None:
            self.upsert_workbench_meta({"workbench_hyperparameters": hyperparameters})
        else:
            self.log.info(f"No hyperparameters.json at {s3_path} (legacy model?)")

    def get_inference_metadata(self, capture_name: str = "default") -> Union[pd.DataFrame, None]:
        """Retrieve the inference metadata for this model

        Args:
            capture_name (str, optional): A specific capture_name, or "default" to
                resolve via default_inference_run() (default: "default")

        Returns:
            dict: Dictionary of the inference metadata (might be None)
        Notes:
            Basically when Endpoint inference was run, name of the dataset, the MD5, etc
        """
        # Sanity check the inference path (which may or may not exist)
        if self.endpoint_inference_path is None:
            return None

        # Resolve the default capture (full_cross_fold -> test_inference -> first run)
        if capture_name == "default":
            capture_name = self.default_inference_run()
            if capture_name is None:
                return None

        # Check for the training capture_name
        if capture_name == "training":
            # Create a DataFrame with the training metadata
            meta_df = pd.DataFrame(
                [
                    {
                        "name": "AWS Training Capture",
                        "data_hash": "N/A",
                        "num_rows": "-",
                        "description": "-",
                    }
                ]
            )
            return meta_df

        # Pull the inference metadata
        try:
            s3_path = f"{self.endpoint_inference_path}/{capture_name}/inference_meta.json"
            return wr.s3.read_json(s3_path)
        except NoFilesFound:
            self.log.info(f"Could not find model inference meta at {s3_path}...")
            return None

    def get_inference_predictions(
        self, capture_name: str = "default", transformed: bool = False
    ) -> Union[pd.DataFrame, None]:
        """Retrieve the captured prediction results for this model

        Args:
            capture_name (str, optional): A specific capture_name, "training" (out-of-fold
                predictions), "validation" (held-out validation_ids rows, scored by the full
                model), or "default" to resolve via default_inference_run() (default: "default")
            transformed (bool, optional): Map targets and predictions into the model's
                target_transform space; spread columns are dropped (default: False)

        Returns:
            pd.DataFrame: DataFrame of the Captured Predictions (might be None)
        """
        # Sanity check that the model should have predictions
        has_predictions = self.model_type in [
            ModelType.CLASSIFIER,
            ModelType.REGRESSOR,
            ModelType.UQ_REGRESSOR,
            ModelType.ENSEMBLE_REGRESSOR,
        ]
        if not has_predictions:
            self.log.warning(f"No Predictions for {self.name}...")
            return None

        # Resolve the default capture (full_cross_fold -> test_inference -> first run)
        if capture_name == "default":
            capture_name = self.default_inference_run()
            if capture_name is None:
                self.log.warning(f"No inference runs for {self.name}...")
                return None
        self.log.important(f"Grabbing {capture_name} predictions for {self.name}...")

        # Training-job captures live with the model's training artifacts
        if capture_name == "training":
            df = self._get_oof_predictions()
        elif capture_name == "validation":
            df = self._get_val_predictions()
        else:
            df = pull_s3_data(f"{self.endpoint_inference_path}/{capture_name}/inference_predictions.csv")

        if df is None or not transformed:
            return df
        return self._forward_predictions(df)

    def _forward_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Internal: Map a prediction frame into this model's target_transform space

        An endpoint capture carries exactly one target column, the one its unprefixed
        prediction columns belong to; a training capture carries every target, aliased to
        the primary one.
        """
        targets = self.target()
        transforms = self.target_transform()
        if not isinstance(targets, list):
            transforms = {targets: transforms}
        present = [target for target in transforms if target in df.columns]
        primary = present[0] if len(present) == 1 else resolve_primary_target(targets)
        return forward_predictions(df, transforms, primary)

    def _get_oof_predictions(self) -> Union[pd.DataFrame, None]:
        """Internal: Retrieve the out-of-fold predictions captured during training

        Each row is scored by the one fold model that held it out, so these are
        leak-free single-model predictions.

        Returns:
            pd.DataFrame: DataFrame of the out-of-fold predictions (might be None)
        """
        # Sanity check the training path (which may or may not exist)
        if self.model_training_path is None:
            self.log.warning(f"No out-of-fold predictions for {self.name}...")
            return None
        self.log.important(f"Grabbing out-of-fold predictions for {self.name}...")
        return pull_oof_predictions(self)

    def _get_val_predictions(self) -> Union[pd.DataFrame, None]:
        """Internal: Retrieve the held-out validation predictions captured during training

        These rows are scored by the full ensemble and are only present when the model
        was trained with validation_ids.

        Returns:
            pd.DataFrame: DataFrame of the held-out validation predictions (might be None)
        """
        return self._get_training_predictions("val_predictions.csv")

    def _get_training_predictions(self, file_name: str) -> Union[pd.DataFrame, None]:
        """Internal: Pull a prediction capture from this model's training path

        Args:
            file_name (str): Capture file name (e.g. "oof_predictions.csv")

        Returns:
            pd.DataFrame: DataFrame of the captured predictions (might be None)
        """
        # Sanity check the training path (which may or may not exist)
        if self.model_training_path is None:
            self.log.warning(f"No {file_name} for {self.name}...")
            return None
        self.log.important(f"Grabbing {file_name} for {self.name}...")
        return pull_s3_data(f"{self.model_training_path}/{file_name}")

    def _extract_training_job_name(self) -> Union[str, None]:
        """Internal: Extract the training job name from the ModelDataUrl

        SageMaker writes a training job's artifact to <training_path>/<job_name>/output/model.tar.gz.
        A promoted model copy holds a frozen artifact directly in its training dir, so it has no
        training job of its own and returns None.
        """
        info = self.container_info()
        model_data_url = info.get("ModelDataUrl") if info else None
        if model_data_url is None:
            self.log.warning(f"No ModelDataUrl for {self.name}, cannot determine training job")
            return None

        parts = urllib.parse.urlparse(model_data_url).path.lstrip("/").split("/")
        if len(parts) >= 3 and parts[-2] == "output":
            return parts[-3]
        self.log.info(f"No training job in the artifact path for {self.name}: {model_data_url}")
        return None

    @staticmethod
    def _process_classification_metrics(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
        """Internal: Process classification metrics into a more reasonable format
        Args:
            df (pd.DataFrame): DataFrame of training metrics
        Returns:
            (pd.DataFrame, pd.DataFrame): Tuple of DataFrames. Metrics and confusion matrix
        """
        # Split into two DataFrames based on 'metric_name'
        metrics_df = df[df["metric_name"].str.startswith("Metrics:")].copy()
        cm_df = df[df["metric_name"].str.startswith("ConfusionMatrix:")].copy()

        # Split the 'metric_name' into different parts
        metrics_df["class"] = metrics_df["metric_name"].str.split(":").str[1]
        metrics_df["metric_type"] = metrics_df["metric_name"].str.split(":").str[2]

        # Pivot the DataFrame to get the desired structure
        metrics_df = metrics_df.pivot(index="class", columns="metric_type", values="value").reset_index()
        metrics_df = metrics_df.rename_axis(None, axis=1)

        # Now process the confusion matrix
        cm_df["row_class"] = cm_df["metric_name"].str.split(":").str[1]
        cm_df["col_class"] = cm_df["metric_name"].str.split(":").str[2]

        # Pivot the DataFrame to create a form suitable for the heatmap
        cm_df = cm_df.pivot(index="row_class", columns="col_class", values="value")

        # Convert the values in cm_df to integers
        cm_df = cm_df.astype(int)

        # Move labels out of the index into a regular "labels" column
        cm_df = cm_df.reset_index().rename(columns={"row_class": "labels"})
        cm_df = cm_df.rename_axis(None, axis=1)

        return metrics_df, cm_df


if __name__ == "__main__":
    """Exercise the ModelCore Class"""
    from pprint import pprint

    # Grab a ModelCore object and pull some information from it
    my_model = ModelCore("abalone-regression")

    # Let's do a check/validation of the Model
    print(f"Model Check: {my_model.exists()}")

    # Make sure the model is 'ready'
    my_model.onboard()

    # Get the ARN of the Model Group
    print(f"Model Group ARN: {my_model.group_arn()}")
    print(f"Model Package ARN: {my_model.arn()}")

    # Get the container info
    print("Container Info:")
    pprint(my_model.container_info())

    # Get the tags associated with this Model
    print(f"Tags: {my_model.get_tags()}")

    # Get the Workbench metadata associated with this Model
    print("Workbench Meta:")
    pprint(my_model.workbench_meta())

    # Get creation time
    print(f"Created: {my_model.created()}")

    # Get training job name
    print(f"Training Job: {my_model.training_job_name}")

    # List any inference runs
    print(f"Inference Runs: {my_model.list_inference_runs()}")

    # Get any captured metrics from the training job
    print("Model Metrics:")
    print(my_model.get_inference_metrics())

    print("Confusion Matrix: (might be None)")
    print(my_model.confusion_matrix())

    # Grab our regression predictions from S3
    print("Captured Predictions: (might be None)")
    print(my_model.get_inference_predictions())

    # Grab our Shapley Feature Importance
    print("Shapley Feature Importance:")
    print(my_model.shap_importance())

    # Grab our Shapley Values
    print("Shapley Values:")
    print(my_model.shap_values())

    # Get the Workbench metadata associated with this Model
    print(f"Workbench Meta: {my_model.workbench_meta()}")

    # Get the latest model object (sagemaker.model.Model)
    print(f"Latest Model Object: {my_model.sagemaker_model_object()}")

    # Get the Class Labels (if it's a classifier)
    my_model = ModelCore("wine-classification")
    print(f"Class Labels: {my_model.class_labels()}")

    # Get various metadata about the model
    print(my_model.model_data_url())
    print(my_model.supported_inference_instances())

    # Delete the Model
    # ModelCore.managed_delete("wine-classification")

    # Check the training view logic
    model = ModelCore("wine-class-test-251112-BW")
    training_view = model.training_view()
    print(f"Training View Name: {training_view.name}")

    # Check for a model that doesn't exist
    ModelCore("empty-model-group")
