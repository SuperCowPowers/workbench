"""FeatureSet: Workbench Feature Set accessible through Athena"""

import re
import sys
import time
from datetime import datetime, timezone

import botocore.exceptions
import pandas as pd
import awswrangler as wr

from sagemaker.core.resources import FeatureGroup

# Workbench Imports
from workbench.core.artifacts.aws_artifact import AWSArtifact
from workbench.core.artifacts.data_source_factory import DataSourceFactory
from workbench.core.artifacts.athena_source import AthenaSource

from typing import TYPE_CHECKING

from workbench.utils.aws_utils import aws_throttle

if TYPE_CHECKING:
    from workbench.core.views import View


class FeatureSetCore(AWSArtifact):
    """FeatureSetCore: Workbench FeatureSetCore Class

    Common Usage:
        ```python
        my_features = FeatureSetCore(feature_name)
        my_features.summary()
        my_features.details()
        ```
    """

    def __init__(self, feature_set_name: str, **kwargs):
        """FeatureSetCore Initialization

        Args:
            feature_set_name (str): Name of Feature Set
        """

        # Make sure the feature_set name is valid
        self.is_name_valid(feature_set_name)

        # Call superclass init
        super().__init__(feature_set_name, **kwargs)

        # Get our FeatureSet metadata
        self.feature_meta = self.meta.feature_set(self.name)

        # Sanity check and then set up our FeatureSet attributes
        if self.feature_meta is None:
            self.log.warning(f"Could not find feature set {self.name} within current visibility scope")
            self.data_source = None
            return
        else:
            self.id_column = self.feature_meta["RecordIdentifierFeatureName"]
            self.event_time = self.feature_meta["EventTimeFeatureName"]

            # Pull Athena and S3 Storage information from metadata
            self.athena_table = self.feature_meta["workbench_meta"]["athena_table"]
            self.athena_database = self.feature_meta["workbench_meta"]["athena_database"]
            self.s3_storage = self.feature_meta["workbench_meta"].get("s3_storage")

            # Create our internal DataSource (hardcoded to Athena for now)
            self.data_source = AthenaSource(self.athena_table, self.athena_database)

            # Check our DataSource (AWS Metadata refresh can fix)
            if not self.data_source.exists():
                self.log.warning(
                    f"FS: Data Source {self.athena_table} not found, sleeping and refreshing AWS Metadata..."
                )
                time.sleep(3)
                self.refresh_meta()

        # Note: FeatureStore class was removed in SageMaker V3
        #       FeatureGroup and standalone functions replace its functionality

        # Call superclass post_init
        super().__post_init__()

        # All done
        self.log.info(f"FeatureSet Initialized: {self.name}...")

    @property
    def table(self) -> str:
        """Get the base table name for this FeatureSet"""
        return self.data_source.table

    def refresh_meta(self):
        """Internal: Refresh our internal AWS Feature Store metadata"""
        self.log.info(f"Calling refresh_meta() on the FeatureSet {self.name}")
        self.feature_meta = self.meta.feature_set(self.name)
        self.id_column = self.feature_meta["RecordIdentifierFeatureName"]
        self.event_time = self.feature_meta["EventTimeFeatureName"]
        self.athena_table = self.feature_meta["workbench_meta"]["athena_table"]
        self.athena_database = self.feature_meta["workbench_meta"]["athena_database"]
        self.s3_storage = self.feature_meta["workbench_meta"].get("s3_storage")
        self.data_source = AthenaSource(self.athena_table, self.athena_database)
        self.log.info(f"Calling refresh_meta() on the DataSource {self.data_source.name}")
        self.data_source.refresh_meta()

    def exists(self) -> bool:
        """Does the feature_set_name exist in the AWS Metadata?"""
        if self.feature_meta is None:
            self.log.debug(f"FeatureSet {self.name} not found in AWS Metadata!")
            return False
        return True

    def health_check(self, deep: bool = False) -> list[str]:
        """Perform a health check on this FeatureSet

        Args:
            deep (bool): If True, perform more extensive (expensive) health checks (default: False)

        Returns:
            list[str]: List of health issues
        """
        # Call the base class health check
        health_issues = super().health_check(deep=deep)

        # If we have a 'needs_onboard' in the health check then just return
        if "needs_onboard" in health_issues:
            return health_issues

        # Check our DataSource
        if not self.data_source.exists():
            self.log.critical(f"Data Source check failed for {self.name}")
            self.log.critical("Delete this Feature Set and recreate it to fix this issue")
            health_issues.append("data_source_missing")
        return health_issues

    def aws_meta(self) -> dict:
        """Get ALL the AWS metadata for this artifact"""
        return self.feature_meta

    def arn(self) -> str:
        """AWS ARN (Amazon Resource Name) for this artifact"""
        return self.feature_meta["FeatureGroupArn"]

    def size(self) -> float:
        """Return the size of the internal DataSource in MegaBytes"""
        return self.data_source.size()

    @property
    def columns(self) -> list[str]:
        """Return the column names of the Feature Set"""
        return list(self.column_details().keys())

    @property
    def column_types(self) -> list[str]:
        """Return the column types of the Feature Set"""
        return list(self.column_details().values())

    def column_details(self) -> dict:
        """Return the column details of the Feature Set

        Returns:
            dict: The column details of the Feature Set

        Notes:
            We can't call just call self.data_source.column_details() because FeatureSets have different
            types, so we need to overlay that type information on top of the DataSource type information
        """
        fs_details = {item["FeatureName"]: item["FeatureType"] for item in self.feature_meta["FeatureDefinitions"]}
        ds_details = self.data_source.column_details()

        # Overlay the FeatureSet type information on top of the DataSource type information
        for col, dtype in ds_details.items():
            ds_details[col] = fs_details.get(col, dtype)
        return ds_details

    def views(self) -> list[str]:
        """Return the views for this Data Source"""
        from workbench.core.views.view_utils import list_views

        return list_views(self.data_source)

    def supplemental_data(self) -> list[str]:
        """Return the supplemental data for this Data Source"""
        from workbench.core.views.view_utils import list_supplemental_data

        return list_supplemental_data(self.data_source)

    def view(self, view_name: str) -> "View":
        """Return a DataFrame for a specific view
        Args:
            view_name (str): The name of the view to return
        Returns:
            pd.DataFrame: A DataFrame for the specified view
        """
        from workbench.core.views import View

        return View(self, view_name)

    def set_display_columns(self, display_columns: list[str]):
        """Set the display columns for this Data Source

        Args:
            display_columns (list[str]): The display columns for this Data Source
        """
        # Check mismatch of display columns to computation columns
        c_view = self.view("computation")
        computation_columns = c_view.columns
        mismatch_columns = [col for col in display_columns if col not in computation_columns]
        if mismatch_columns:
            self.log.monitor(f"Display View/Computation mismatch: {mismatch_columns}")

        self.log.important(f"Setting Display Columns...{display_columns}")
        from workbench.core.views import DisplayView

        # Create a NEW display view
        DisplayView.create(self, source_table=c_view.table, column_list=display_columns)

    def set_computation_columns(self, computation_columns: list[str], reset_display: bool = True):
        """Set the computation columns for this FeatureSet

        Args:
            computation_columns (list[str]): The computation columns for this FeatureSet
            reset_display (bool): Also reset the display columns to match (default: True)
        """
        self.log.important(f"Setting Computation Columns...{computation_columns}")
        from workbench.core.views import ComputationView

        # Create a NEW computation view
        ComputationView.create(self, column_list=computation_columns)
        self.recompute_stats()

        # Reset the display columns to match the computation columns
        if reset_display:
            self.set_display_columns(computation_columns)

    def set_compressed_features(self, compressed_columns: list[str]):
        """Set the compressed features for this FeatureSet

        Args:
            compressed_columns (list[str]): The compressed columns for this FeatureSet
        """
        # Ensure that the compressed features are a subset of the columns
        if not set(compressed_columns).issubset(set(self.columns)):
            self.log.warning(
                f"Compressed columns {compressed_columns} are not a subset of the columns {self.columns}. "
            )
            return

        # Set the compressed features in our FeatureSet metadata
        self.log.important(f"Setting Compressed Columns...{compressed_columns}")
        self.upsert_workbench_meta({"compressed_features": compressed_columns})

    def get_compressed_features(self) -> list[str]:
        """Get the compressed features for this FeatureSet

        Returns:
            list[str]: The compressed columns for this FeatureSet
        """
        # Get the compressed features from our FeatureSet metadata
        return self.workbench_meta().get("compressed_features", [])

    def num_columns(self) -> int:
        """Return the number of columns of the Feature Set"""
        return len(self.columns)

    def num_rows(self) -> int:
        """Return the number of rows of the internal DataSource"""
        return self.data_source.num_rows()

    def query(self, query: str, overwrite: bool = True) -> pd.DataFrame:
        """Query the internal DataSource

        Args:
            query (str): The query to run against the DataSource
            overwrite (bool): Overwrite the table name in the query (default: True)

        Returns:
            pd.DataFrame: The results of the query
        """
        if overwrite:
            # Whole-word match, so the name resolves wherever it appears: end of string,
            # before a newline, or quoted. An already-suffixed table name won't re-match.
            query = re.sub(rf"\b{re.escape(self.name)}\b", self.athena_table, query)
        return self.data_source.query(query)

    def pull_dataframe(self, limit: int = 100000, include_aws_columns=False) -> pd.DataFrame:
        """Return a DataFrame of ALL the data from this FeatureSet

        Args:
            limit (int): Limit the number of rows returned (default: 100000)
            include_aws_columns (bool): Include the AWS columns in the DataFrame (default: False)

        Returns:
            pd.DataFrame: A DataFrame of all the data from this FeatureSet up to the limit
        """

        # Get the table associated with the data
        self.log.info(f"Pulling data from {self.name}...")
        pull_query = f'SELECT * FROM "{self.athena_table}" LIMIT {limit}'
        df = self.query(pull_query)

        # Drop any columns generated from AWS
        if not include_aws_columns:
            aws_cols = ["write_time", "api_invocation_time", "is_deleted", "event_time"]
            df = df.drop(columns=aws_cols, errors="ignore")
        return df

    def aws_url(self):
        """The AWS URL for looking at/querying the underlying data source"""
        workbench_details = self.data_source.workbench_meta().get("workbench_details", {})
        return workbench_details.get("aws_url", "unknown")

    def created(self) -> datetime:
        """Return the datetime when this artifact was created"""
        return self.feature_meta["CreationTime"]

    def modified(self) -> datetime:
        """Return the datetime when this artifact was last modified"""
        # Note: We can't currently figure out how to this from AWS Metadata
        return self.feature_meta["CreationTime"]

    def hash(self) -> str:
        """Return the hash for the set of Parquet files for this artifact"""
        return self.data_source.hash()

    def table_hash(self) -> str:
        """Return the hash for the Athena table"""
        return self.data_source.table_hash()

    def get_data_source(self) -> DataSourceFactory:
        """Return the underlying DataSource object"""
        return self.data_source

    def get_feature_store(self):
        """Deprecated: FeatureStore class was removed in SageMaker V3.
        Use FeatureGroup resource class and standalone functions from sagemaker.mlops.feature_store instead.
        See: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-create-a-dataset.html
        """
        self.log.warning("get_feature_store() is deprecated in SageMaker V3. Use FeatureGroup directly.")
        return None

    def create_s3_training_data(self, source_table: str) -> str:
        """Create some Training Data (S3 CSV) from a Feature Set using standard options. If you want
        additional options/features use the get_feature_store() method and see AWS docs for all
        the details: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-create-a-dataset.html

        Args:
            source_table (str): The table/view to query for training data

        Returns:
            str: The full path/file for the CSV file created by Feature Store create_dataset()
        """

        # Throwaway dump for the training job — written under the scratch root and
        # deleted after training. See AWSArtifact.temp_s3_path.
        date_time = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        s3_output_path = self.temp_s3_path + f"/training_data/{self.name}/all_{date_time}"

        # sagemaker.mlops creates boto3 clients at import (needs an AWS region), so import on use
        from sagemaker.mlops.feature_store import create_athena_query

        # Athena promises no row order without ORDER BY, and row order decides CV fold
        # assignment in workbench.training.splits — sort so folds reproduce across retrains.
        query = f'SELECT * FROM "{source_table}" ORDER BY "{self.id_column}"'
        athena_query = create_athena_query(feature_group_name=self.name, session=self.sm_session)
        athena_query.run(query, output_location=s3_output_path)
        athena_query.wait()
        query_execution = athena_query.get_query_execution()

        # Get the full path to the S3 files with the results
        full_s3_path = s3_output_path + f"/{query_execution['QueryExecution']['QueryExecutionId']}.csv"
        return full_s3_path

    def snapshot_query(self, table_name: str = None) -> str:
        """An Athena query to get the latest snapshot of features

        Args:
            table_name (str): The name of the table to query (default: None)

        Returns:
            str: The Athena query to get the latest snapshot of features
        """
        # Remove FeatureGroup metadata columns that might have gotten added
        columns = self.columns
        filter_columns = ["write_time", "api_invocation_time", "is_deleted"]
        columns = ", ".join(['"' + x + '"' for x in columns if x not in filter_columns])

        query = (
            f"SELECT {columns} "
            f"    FROM (SELECT *, row_number() OVER (PARTITION BY {self.id_column} "
            f"        ORDER BY {self.event_time} desc, api_invocation_time DESC, write_time DESC) AS row_num "
            f'        FROM "{table_name}") '
            "    WHERE row_num = 1 and NOT is_deleted;"
        )
        return query

    def details(self) -> dict[dict]:
        """Additional Details about this FeatureSet Artifact

        Returns:
            dict(dict): A dictionary of details about this FeatureSet
        """

        self.log.info(f"Computing FeatureSet Details ({self.name})...")
        details = self.summary()
        details["aws_url"] = self.aws_url()

        # Store the AWS URL in the Workbench Metadata
        # FIXME: We need to revisit this but doing an upsert just for aws_url is silly
        # self.upsert_workbench_meta({"aws_url": details["aws_url"]})

        # Now get a summary of the underlying DataSource
        details["storage_summary"] = self.data_source.summary()

        # Number of Columns
        details["num_columns"] = self.num_columns()

        # Number of Rows
        details["num_rows"] = self.num_rows()

        # Additional Details
        details["workbench_status"] = self.get_status()
        details["workbench_input"] = self.get_input()
        details["workbench_tags"] = self.tag_delimiter.join(self.get_tags())

        # Underlying Storage Details
        details["storage_type"] = "athena"  # TODO: Add RDS support
        details["storage_name"] = self.data_source.name

        # Add the column details and column stats
        details["column_details"] = self.column_details()
        details["column_stats"] = self.column_stats()

        # Return the details data
        return details

    def delete(self):
        """Instance Method: Delete the Feature Set: Feature Group, Catalog Table, and S3 Storage Objects"""
        # Make sure the AthenaSource exists
        if not self.exists():
            self.log.warning(f"Trying to delete an FeatureSet that doesn't exist: {self.name}")

        # Call the Class Method to delete the FeatureSet
        FeatureSetCore.managed_delete(self.name)

    @classmethod
    def managed_delete(cls, feature_set_name: str):
        """Class Method: Delete the Feature Set: Feature Group, Catalog Table, and S3 Storage Objects

        Args:
            feature_set_name (str): The Name of the FeatureSet to delete
        """

        # See if the FeatureSet exists
        try:
            fg = FeatureGroup.get(feature_set_name, session=cls.boto3_session)
        except (botocore.exceptions.ClientError, Exception):
            cls.log.info(f"FeatureSet {feature_set_name} not found!")
            return

        # Extract database and table information from the response
        offline_config = fg.offline_store_config
        database = (
            offline_config.data_catalog_config.database
            if offline_config and offline_config.data_catalog_config
            else None
        )
        offline_table = (
            offline_config.data_catalog_config.table_name
            if offline_config and offline_config.data_catalog_config
            else None
        )
        data_source_name = offline_table  # Our offline storage IS a DataSource

        # Delete the Feature Group and ensure that it gets deleted
        cls.log.important(f"Deleting FeatureSet {feature_set_name}...")
        remove_fg = cls.aws_feature_group_delete(feature_set_name)
        cls.ensure_feature_group_deleted(remove_fg)

        # Delete our underlying DataSource and views (skip if the offline store never materialized)
        if data_source_name and database:
            AthenaSource.managed_delete(data_source_name, database=database)
            cls.delete_views(offline_table, database)
        else:
            cls.log.warning(f"FeatureSet {feature_set_name} has no offline store config, skipping DataSource delete")

        # Feature Sets can often have a lot of cruft so delete the entire bucket/prefix
        s3_delete_path = cls.feature_sets_s3_path + f"/{feature_set_name}/"
        cls.log.info(f"Deleting All FeatureSet S3 Storage Objects {s3_delete_path}")
        wr.s3.delete_objects(s3_delete_path, boto3_session=cls.boto3_session)

        # Delete any dataframes that were stored in the Dataframe Cache
        cls.log.info("Deleting Dataframe Cache...")
        cls.df_cache.delete_recursive(feature_set_name)

        # Delete this FeatureSet's auto report (if any)
        cls._delete_auto_report("feature_sets", feature_set_name)

    @classmethod
    @aws_throttle
    def aws_feature_group_delete(cls, feature_set_name):
        remove_fg = FeatureGroup.get(feature_set_name, session=cls.boto3_session)
        remove_fg.delete()
        return remove_fg

    @classmethod
    def ensure_feature_group_deleted(cls, feature_group):
        status = "Deleting"
        while status == "Deleting":
            cls.log.debug("FeatureSet being Deleted...")
            try:
                feature_group.refresh()
                status = feature_group.feature_group_status
            except botocore.exceptions.ClientError as error:
                # For ResourceNotFound/ValidationException, this is fine, otherwise raise all other exceptions
                if error.response["Error"]["Code"] in ["ResourceNotFound", "ValidationException"]:
                    break
                else:
                    raise error
            time.sleep(1)
        cls.log.info(f"FeatureSet {feature_group.get_name()} successfully deleted")

    def temporal_split(self, date_column: str, end_date: str) -> list:
        """Compute a temporal holdout: the ids of rows strictly after end_date.

        Args:
            date_column (str): The name of the date/datetime column to split on.
            end_date (str): Rows strictly after this date become the holdout set.

        Returns:
            list: The ids of the holdout rows (rows after end_date). Pass to
                ``to_model(validation_ids=...)`` — those rows are held out of training and
                scored as an honest OOD validation set. Pair with
                ``endpoint.ts_inference(..., after_date=end_date)`` for the endpoint-side read.
        """

        # Validate the date column
        if date_column not in self.columns:
            self.log.error(f"Date column '{date_column}' not found in columns: {self.columns}")
            return []

        # Pull the ID and date columns, then delegate to pandas_utils.temporal_split
        from workbench.utils.pandas_utils import temporal_split

        df = self.query(f'SELECT {self.id_column}, {date_column} FROM "{self.athena_table}"')
        _train_df, holdout_df = temporal_split(df, date_column, end_date=end_date)
        holdout_ids = holdout_df[self.id_column].tolist()
        self.log.important(f"Temporal Split: end_date={end_date} ({len(holdout_ids)} holdout rows)")
        return holdout_ids

    @classmethod
    def delete_views(cls, table: str, database: str):
        """Delete any views associated with this FeatureSet

        Args:
            table (str): Name of Athena Table
            database (str): Athena Database Name
        """
        from workbench.core.views.view_utils import delete_views_and_supplemental_data

        delete_views_and_supplemental_data(table, database, cls.boto3_session)

    def descriptive_stats(self) -> dict:
        """Get the descriptive stats for the numeric columns of the underlying DataSource

        Returns:
            dict: A dictionary of descriptive stats for the numeric columns
        """
        return self.data_source.descriptive_stats()

    def sample(self) -> pd.DataFrame:
        """Get a sample of the data from the underlying DataSource

        Returns:
            pd.DataFrame: A sample of the data from the underlying DataSource
        """
        return self.data_source.sample()

    def outliers(self, scale: float = 1.5) -> pd.DataFrame:
        """Compute outliers for all the numeric columns in a DataSource

        Args:
            scale (float): The scale to use for the IQR (default: 1.5)
        Returns:
            pd.DataFrame: A DataFrame of outliers from this DataSource
        Notes:
            Uses the IQR * 1.5 (~= 2.5 Sigma) method to compute outliers
            The scale parameter can be adjusted to change the IQR multiplier
        """
        return self.data_source.outliers(scale=scale)

    def smart_sample(self) -> pd.DataFrame:
        """Get a SMART sample dataframe from this FeatureSet

        Returns:
            pd.DataFrame: A combined DataFrame of sample data + outliers
        """
        return self.data_source.smart_sample()

    def value_counts(self) -> dict:
        """Get the value counts for the string columns of the underlying DataSource

        Returns:
            dict: A dictionary of value counts for the string columns
        """
        return self.data_source.value_counts()

    def correlations(self) -> dict:
        """Get the correlations for the numeric columns of the underlying DataSource

        Returns:
            dict: A dictionary of correlations for the numeric columns
        """
        return self.data_source.correlations()

    def column_stats(self) -> dict[dict]:
        """Compute Column Stats for all the columns in the FeatureSets underlying DataSource

        Returns:
            dict(dict): A dictionary of stats for each column this format
            NB: String columns will NOT have num_zeros and descriptive_stats
                {'col1': {'dtype': 'string', 'unique': 4321, 'nulls': 12},
                 'col2': {'dtype': 'int', 'unique': 4321, 'nulls': 12, 'num_zeros': 100, 'descriptive_stats': {...}},
                 ...}
        """

        # Grab the column stats from our DataSource
        ds_column_stats = self.data_source.column_stats()

        # Map the types from our DataSource to the FeatureSet types
        fs_type_mapper = self.column_details()
        for col, details in ds_column_stats.items():
            details["fs_dtype"] = fs_type_mapper.get(col, "unknown")

        return ds_column_stats

    def ready(self) -> bool:
        """Is the FeatureSet ready? Is initial setup complete and expected metadata populated?
        Note: Since FeatureSet is a composite of DataSource and FeatureGroup, we need to
           check both to see if the FeatureSet is ready."""

        # Check if our parent class (AWSArtifact) is ready
        if not super().ready():
            return False

        # Okay now call/return the DataSource ready() method
        return self.data_source.ready()

    def onboard(self) -> bool:
        """This is a BLOCKING method that will onboard the FeatureSet (make it ready)"""

        # Set our status to onboarding
        self.log.important(f"Onboarding {self.name}...")
        self.set_status("onboarding")
        self.remove_health_tag("needs_onboard")

        # Call our underlying DataSource onboard method
        self.data_source.refresh_meta()
        if not self.data_source.exists():
            self.log.critical(f"Data Source check failed for {self.name}")
            self.log.critical("Delete this Feature Set and recreate it to fix this issue")
            return False
        if not self.data_source.ready():
            self.data_source.onboard()

        # Run a health check and refresh the meta
        time.sleep(2)  # Give the AWS Metadata a chance to update
        self.health_check(deep=True)
        self.refresh_meta()
        self.details()
        self.set_status("ready")
        self.refresh_meta()
        self.generate_auto_report()
        return True

    def recompute_stats(self) -> bool:
        """This is a BLOCKING method that will recompute the stats for the FeatureSet"""

        # Call our underlying DataSource recompute stats method
        self.log.important(f"Recomputing Stats {self.name}...")
        self.data_source.recompute_stats()
        self.details()
        return True


if __name__ == "__main__":
    """Exercise for FeatureSet Class"""
    from pprint import pprint

    # Setup Pandas output options
    pd.set_option("display.max_colwidth", 50)
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)

    # Grab a FeatureSet object and pull some information from it
    my_features = FeatureSetCore("abalone_features")
    if not my_features.exists():
        print("FeatureSet not found!")
        sys.exit(1)

    # Call the various methods
    # What's my AWS ARN and URL
    print(f"AWS ARN: {my_features.arn()}")
    print(f"AWS URL: {my_features.aws_url()}")

    # Let's do a check/validation of the feature set
    print(f"Feature Set Check: {my_features.exists()}")

    # How many rows and columns?
    num_rows = my_features.num_rows()
    num_columns = my_features.num_columns()
    print(f"Rows: {num_rows} Columns: {num_columns}")

    # What are the column names?
    print(my_features.columns)

    # Get the metadata and tags associated with this feature set
    print(f"Workbench Meta: {my_features.workbench_meta()}")
    print(f"Workbench Tags: {my_features.get_tags()}")

    # Get a summary for this Feature Set
    print("\nSummary:")
    pprint(my_features.summary())

    # Get the details for this Feature Set
    print("\nDetails:")
    pprint(my_features.details())

    # Now do deep dive on storage
    storage = my_features.get_data_source()
    print("\nStorage Details:")
    pprint(storage.details())

    # Get a sample of the data
    df = my_features.sample()
    print(f"Sample Data: {df.shape}")
    print(df)

    # Get descriptive stats for all the columns
    stat_info = my_features.descriptive_stats()
    print("Descriptive Stats")
    pprint(stat_info)

    # Get outliers for all the columns
    outlier_df = my_features.outliers()
    print(outlier_df)

    # Now delete the AWS artifacts associated with this Feature Set
    # print("Deleting Workbench Feature Set...")
    # my_features.delete()
    # print("Done")
