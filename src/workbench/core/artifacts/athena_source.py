"""AthenaSource: Workbench Data Source accessible through Athena"""

from typing import Union
import pandas as pd
import awswrangler as wr
from datetime import datetime
import json
import time
import botocore
from pprint import pprint

# Workbench Imports
from workbench.core.artifacts.data_source_abstract import DataSourceAbstract
from workbench.utils.datetime_utils import convert_all_to_iso8601
from workbench.algorithms import sql
from workbench.utils.json_utils import CustomEncoder
from workbench.utils.aws_utils import decode_value
from workbench.utils.athena_utils import compute_athena_table_hash
from workbench.utils.s3_utils import compute_parquet_hash
from workbench.core.cloud_platform.aws.cache_dataframe import cache_dataframe


class AthenaSource(DataSourceAbstract):
    """AthenaSource: Workbench Data Source accessible through Athena

    Common Usage:
        ```python
        my_data = AthenaSource(data_name, database="workbench")
        my_data.summary()
        my_data.details()
        df = my_data.query(f"select * from {data_name} limit 5")
        ```
    """

    def __init__(self, data_name, database="workbench", **kwargs):
        """AthenaSource Initialization

        Args:
            data_name (str): Name of Athena Table
            database (str): Athena Database Name (default: workbench)
        """
        # Ensure the data_name is a valid name/id
        self.is_name_valid(data_name)

        # Call superclass init
        super().__init__(data_name, database, **kwargs)

        # Grab our metadata from the Meta class
        self.log.info(f"Retrieving metadata for: {self.name}...")
        self.data_source_meta = self.meta.data_source(data_name, database=database)
        if self.data_source_meta is None:
            self.log.error(f"Unable to find {database}:{self.table} in Glue Catalogs...")
            return

        # Call superclass post init
        super().__post_init__()

        # All done
        self.log.debug(f"AthenaSource Initialized: {database}.{self.table}")

    def refresh_meta(self):
        """Refresh our internal AWS Broker catalog metadata"""
        self.data_source_meta = self.meta.data_source(self.name, database=self.database)

    def exists(self) -> bool:
        """Validation Checks for this Data Source"""

        # Are we able to pull AWS Metadata for this table_name?"""
        # Do we have a valid data_source_meta?
        if getattr(self, "data_source_meta", None) is None:
            self.log.debug(f"AthenaSource {self.table} not found in Workbench Metadata...")
            return False
        return True

    def arn(self) -> str:
        """AWS ARN (Amazon Resource Name) for this artifact"""
        # Grab our Workbench Role Manager, get our AWS account id, and region for ARN creation
        account_id = self.aws_account_clamp.account_id
        region = self.aws_account_clamp.region
        arn = f"arn:aws:glue:{region}:{account_id}:table/{self.database}/{self.table}"
        return arn

    def workbench_meta(self) -> dict:
        """Get the Workbench specific metadata for this Artifact"""

        # Sanity Check if we have invalid AWS Metadata
        if self.data_source_meta is None:
            if not self.exists():
                self.log.error(f"DataSource {self.name} doesn't appear to exist...")
            else:
                self.log.critical(f"Unable to get AWS Metadata for {self.table}")
                self.log.critical("Malformed Artifact! Delete this Artifact and recreate it!")
            return {}

        # Get the Workbench Metadata from the 'Parameters' section of the DataSource Metadata
        params = self.data_source_meta.get("Parameters", {})
        return {key: decode_value(value) for key, value in params.items() if "workbench" in key}

    def upsert_workbench_meta(self, new_meta: dict):
        """Add Workbench specific metadata to this Artifact

        Args:
            new_meta (dict): Dictionary of new metadata to add
        """
        self.log.important(f"Upserting Workbench Metadata {self.name}:{str(new_meta)[:50]}...")

        # Give a warning message for keys that don't start with workbench_
        for key in new_meta.keys():
            if not key.startswith("workbench_"):
                self.log.error("NOT STORING META: Append 'workbench_' to key names to avoid overwriting AWS meta data")

        # Now convert any non-string values to JSON strings
        for key, value in new_meta.items():
            if not isinstance(value, str):
                new_meta[key] = json.dumps(value, cls=CustomEncoder)

        # Store our updated metadata
        try:
            wr.catalog.upsert_table_parameters(
                parameters=new_meta,
                database=self.database,
                table=self.table,
                boto3_session=self.boto3_session,
            )
        except botocore.exceptions.ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "InvalidInputException":
                self.log.error(f"Unable to upsert metadata for {self.table}")
                self.log.error("Probably because the metadata is too large")
                self.log.error(new_meta)
            elif error_code == "ConcurrentModificationException":
                self.log.warning("ConcurrentModificationException... trying again...")
                time.sleep(5)
                wr.catalog.upsert_table_parameters(
                    parameters=new_meta,
                    database=self.database,
                    table=self.table,
                    boto3_session=self.boto3_session,
                )
            else:
                self.log.critical(f"Failed to upsert metadata: {e}")
                self.log.critical(f"{self.name} is Malformed! Delete this Artifact and recreate it!")
                return
        except Exception as e:
            self.log.critical(f"Failed to upsert metadata: {e}")
            self.log.critical(f"{self.name} is Malformed! Delete this Artifact and recreate it!")
            return

        # Poke the modified registry so caches know this artifact changed
        from workbench.cached.cached_meta import CachedMeta

        CachedMeta().update_modified_timestamp(self)

    def size(self) -> float:
        """Return the size of this data in MegaBytes"""
        size_in_bytes = sum(wr.s3.size_objects(self.s3_storage_location(), boto3_session=self.boto3_session).values())
        size_in_mb = size_in_bytes / 1_000_000
        return size_in_mb

    def aws_meta(self) -> dict:
        """Get the FULL AWS metadata for this artifact"""
        return self.data_source_meta

    def aws_url(self):
        """The AWS URL for looking at/querying this data source"""
        workbench_details = self.workbench_meta().get("workbench_details", {})
        return workbench_details.get("aws_url", "unknown")

    def created(self) -> datetime:
        """Return the datetime when this artifact was created"""
        return self.data_source_meta["CreateTime"]

    def modified(self) -> datetime:
        """Return the datetime when this artifact was last modified"""
        return self.data_source_meta["UpdateTime"]

    def hash(self) -> str:
        """Get the hash for the set of Parquet files used for this Artifact"""
        s3_uri = self.s3_storage_location()
        return compute_parquet_hash(s3_uri, self.boto3_session)

    def table_hash(self) -> str:
        """Get the table hash for this AthenaSource"""
        s3_scratch = f"{self.temp_s3_path}/athena_output"
        return compute_athena_table_hash(self.database, self.table, self.boto3_session, s3_scratch)

    def num_rows(self) -> int:
        """Return the number of rows for this Data Source"""
        count_df = self.query(f'select count(*) AS workbench_count from "{self.database}"."{self.table}"')
        return count_df["workbench_count"][0] if count_df is not None else 0

    def num_columns(self) -> int:
        """Return the number of columns for this Data Source"""
        return len(self.columns)

    @property
    def columns(self) -> list[str]:
        """Return the column names for this Athena Table"""
        return [item["Name"] for item in self.data_source_meta["StorageDescriptor"]["Columns"]]

    @property
    def column_types(self) -> list[str]:
        """Return the column types of the internal AthenaSource"""
        return [item["Type"] for item in self.data_source_meta["StorageDescriptor"]["Columns"]]

    def query(self, query: str) -> Union[pd.DataFrame, None]:
        """Query the AthenaSource

        Args:
            query (str): The query to run against the AthenaSource

        Returns:
            pd.DataFrame: The results of the query
        """

        # Call internal class _query method
        return self.database_query(self.database, query)

    @classmethod
    def database_query(cls, database: str, query: str) -> Union[pd.DataFrame, None]:
        """Specify the Database and Query the Athena Service

        Args:
            database (str): The Athena Database to query
            query (str): The query to run against the AthenaSource

        Returns:
            pd.DataFrame: The results of the query
        """
        cls.log.debug(f"Executing Query: {query}...")
        try:
            df = wr.athena.read_sql_query(
                sql=query,
                database=database,
                ctas_approach=False,
                boto3_session=cls.boto3_session,
            )
            scanned_bytes = df.query_metadata["Statistics"]["DataScannedInBytes"]
            if scanned_bytes > 0:
                cls.log.debug(f"Athena Query successful (scanned bytes: {scanned_bytes})")
            return df
        except wr.exceptions.QueryFailed as e:
            cls.log.critical(f"Failed to execute query: {e}")
            return None

    def execute_statement(self, query: str, silence_errors: bool = False):
        """Execute a non-returning SQL statement in Athena with retries.

        Args:
            query (str): The query to run against the AthenaSource
            silence_errors (bool): Silence errors (default: False)
        """
        attempt = 0
        max_retries = 5
        retry_delay = 30
        while attempt < max_retries:
            try:
                # Start the query execution
                query_execution_id = wr.athena.start_query_execution(
                    sql=query,
                    database=self.database,
                    boto3_session=self.boto3_session,
                )
                self.log.debug(f"QueryExecutionId: {query_execution_id}")

                # Wait for the query to complete
                wr.athena.wait_query(query_execution_id=query_execution_id, boto3_session=self.boto3_session)
                self.log.debug(f"Query executed successfully: {query_execution_id}")
                break  # If successful, exit the retry loop
            except wr.exceptions.QueryFailed as e:
                if "AlreadyExistsException" in str(e):
                    self.log.warning(f"Table already exists: {e} \nIgnoring...")
                    break  # No need to retry for this error
                elif "ConcurrentModificationException" in str(e) or "OperationTimeoutException" in str(e):
                    self.log.warning(f"Exception {e}\nRetrying...")
                    attempt += 1
                    if attempt < max_retries:
                        time.sleep(retry_delay)
                    else:
                        if not silence_errors:
                            self.log.critical(f"Failed to execute query after {max_retries} attempts: {query}")
                            self.log.critical(f"Error: {e}")
                        raise
                else:
                    if not silence_errors:
                        self.log.critical(f"Failed to execute query: {query}")
                        self.log.critical(f"Error: {e}")
                    raise

    def s3_storage_location(self) -> str:
        """Get the S3 Storage Location for this Data Source"""
        return self.data_source_meta["StorageDescriptor"]["Location"]

    def athena_test_query(self):
        """Validate that Athena Queries are working"""
        query = f'select count(*) as workbench_count from "{self.table}"'
        df = wr.athena.read_sql_query(
            sql=query,
            database=self.database,
            ctas_approach=False,
            boto3_session=self.boto3_session,
        )
        scanned_bytes = df.query_metadata["Statistics"]["DataScannedInBytes"]
        self.log.info(f"Athena TEST Query successful (scanned bytes: {scanned_bytes})")

    def descriptive_stats(self) -> dict[dict]:
        """Compute Descriptive Stats for all the numeric columns in a DataSource

        Returns:
            dict(dict): A dictionary of descriptive stats for each column in the form
                 {'col1': {'min': 0, 'q1': 1, 'median': 2, 'q3': 3, 'max': 4},
                  'col2': ...}
        """

        # First check if we have already computed the descriptive stats
        stat_dict = self.workbench_meta().get("workbench_descriptive_stats")
        if stat_dict:
            self.log.info("Returning precomputed meta(workbench_descriptive_stats)")
            return stat_dict

        # Call the SQL function to compute descriptive stats
        stat_dict = sql.descriptive_stats(self)

        # Push the descriptive stat data into our DataSource Metadata
        self.upsert_workbench_meta({"workbench_descriptive_stats": stat_dict})

        # Return the descriptive stats
        return stat_dict

    @cache_dataframe("sample")
    def sample(self, rows: int = 100) -> pd.DataFrame:
        """Pull a sample of rows from the DataSource

        Args:
            rows (int): Number of rows to sample (default: 100)

        Returns:
            pd.DataFrame: A sample DataFrame for an Athena DataSource
        """

        # Call the SQL function to pull a sample of the rows
        return sql.sample_rows(self, rows=rows)

    @cache_dataframe("outliers")
    def outliers(self, scale: float = 1.5, use_stddev=False) -> pd.DataFrame:
        """Compute outliers for all the numeric columns in a DataSource

        Args:
            scale (float): The scale to use for the IQR (default: 1.5)
            use_stddev (bool): Use Standard Deviation instead of IQR (default: False)

        Returns:
            pd.DataFrame: A DataFrame of outliers from this DataSource

        Notes:
            Uses the IQR * 1.5 (~= 2.5 Sigma) (use 1.7 for ~= 3 Sigma)
            The scale parameter can be adjusted to change the IQR multiplier
        """

        # Compute outliers using the SQL Outliers class
        sql_outliers = sql.outliers.Outliers()
        return sql_outliers.compute_outliers(self, scale=scale, use_stddev=use_stddev)

    @cache_dataframe("smart_sample")
    def smart_sample(self, rows: int = 100) -> pd.DataFrame:
        """Get a smart sample dataframe for this DataSource

        Args:
            rows (int): Number of rows to sample (default: 100)

        Returns:
            pd.DataFrame: A combined DataFrame of sample data + outliers
        """

        # Compute/recompute the smart sample
        self.log.important(f"Computing Smart Sample {self.name}...")

        # Outliers DataFrame
        outlier_rows = self.outliers()

        # Sample DataFrame
        sample_rows = self.sample(rows=rows)
        sample_rows["outlier_group"] = "sample"

        # Combine the sample rows with the outlier rows (filter empty to avoid FutureWarning)
        frames = [df for df in [outlier_rows, sample_rows] if not df.empty]
        all_rows = pd.concat(frames).reset_index(drop=True) if frames else sample_rows.iloc[:0].copy()

        # Drop duplicates
        all_except_outlier_group = [col for col in all_rows.columns if col != "outlier_group"]
        all_rows = all_rows.drop_duplicates(subset=all_except_outlier_group, ignore_index=True)

        # Return the smart_sample data
        return all_rows

    def correlations(self) -> dict[dict]:
        """Compute Correlations for all the numeric columns in a DataSource

        Returns:
            dict(dict): A dictionary of correlations for each column in this format
                 {'col1': {'col2': 0.5, 'col3': 0.9, 'col4': 0.4, ...},
                  'col2': {'col1': 0.5, 'col3': 0.8, 'col4': 0.3, ...}}
        """

        # First check if we have already computed the correlations
        correlations_dict = self.workbench_meta().get("workbench_correlations")
        if correlations_dict:
            return correlations_dict

        # Call the SQL function to compute correlations
        correlations_dict = sql.correlations(self)

        # Push the correlation data into our DataSource Metadata
        self.upsert_workbench_meta({"workbench_correlations": correlations_dict})

        # Return the correlation data
        return correlations_dict

    def column_stats(self) -> dict[dict]:
        """Compute Column Stats for all the columns in a DataSource

        Returns:
            dict(dict): A dictionary of stats for each column this format
            NB: String columns will NOT have num_zeros, descriptive_stats or correlation data
                {'col1': {'dtype': 'string', 'unique': 4321, 'nulls': 12},
                 'col2': {'dtype': 'int', 'unique': 4321, 'nulls': 12, 'num_zeros': 100,
                          'descriptive_stats': {...}, 'correlations': {...}},
                 ...}
        """

        # First check if we have already computed the column stats
        columns_stats_dict = self.workbench_meta().get("workbench_column_stats")
        if columns_stats_dict:
            return columns_stats_dict

        # Call the SQL function to compute column stats
        column_stats_dict = sql.column_stats(self)

        # Push the column stats data into our DataSource Metadata
        self.upsert_workbench_meta({"workbench_column_stats": column_stats_dict})

        # Return the column stats data
        return column_stats_dict

    def value_counts(self) -> dict[dict]:
        """Compute 'value_counts' for all the string columns in a DataSource

        Returns:
            dict(dict): A dictionary of value counts for each column in the form
                 {'col1': {'value_1': 42, 'value_2': 16, 'value_3': 9,...},
                  'col2': ...}
        """

        # First check if we have already computed the value counts
        value_counts_dict = self.workbench_meta().get("workbench_value_counts")
        if value_counts_dict:
            return value_counts_dict

        # Call the SQL function to compute value_counts
        value_count_dict = sql.value_counts(self)

        # Push the value_count data into our DataSource Metadata
        self.upsert_workbench_meta({"workbench_value_counts": value_count_dict})

        # Return the value_count data
        return value_count_dict

    def details(self) -> dict[dict]:
        """Additional Details about this AthenaSource Artifact

        Returns:
            dict(dict): A dictionary of details about this AthenaSource
        """
        self.log.info(f"Computing DataSource Details ({self.name})...")

        # Get the details from the base class
        details = super().details()

        # Compute additional details
        details["s3_storage_location"] = self.s3_storage_location()
        details["storage_type"] = "athena"

        # Compute our AWS URL
        query = f'select * from "{self.database}.{self.table}" limit 10'
        query_exec_id = wr.athena.start_query_execution(
            sql=query, database=self.database, boto3_session=self.boto3_session
        )
        base_url = "https://console.aws.amazon.com/athena/home"
        details["aws_url"] = f"{base_url}?region={self.aws_region}#query/history/{query_exec_id}"

        # Push the aws_url data into our DataSource Metadata
        # FIXME: We need to revisit this but doing an upsert just for aws_url is silly
        # self.upsert_workbench_meta({"workbench_details": {"aws_url": details["aws_url"]}})

        # Convert any datetime fields to ISO-8601 strings
        details = convert_all_to_iso8601(details)

        # Add the column stats
        details["column_stats"] = self.column_stats()

        # Return the details data
        return details

    def delete(self):
        """Instance Method: Delete the AWS Data Catalog Table and S3 Storage Objects"""

        # Make sure the AthenaSource exists
        if not self.exists():
            self.log.warning(f"Trying to delete an AthenaSource that doesn't exist: {self.name}")

        # Call the Class Method to delete the AthenaSource
        AthenaSource.managed_delete(self.name, database=self.database)

    @classmethod
    def managed_delete(cls, data_source_name: str, database: str = "workbench"):
        """Class Method: Delete the AWS Data Catalog Table and S3 Storage Objects

        Note:
            Callers that bypass instance creation (e.g. bulk_delete) get the default
            "workbench" database. A DataSource in a non-default database must be
            deleted via its instance (delete() passes self.database).

        Args:
            data_source_name (str): Name of DataSource (AthenaSource)
            database (str): Athena Database Name (default: workbench)
        """
        table = data_source_name  # The table name is the same as the data_source_name

        # The base table can already be gone (SageMaker drops a FeatureSet's offline table when
        # the Feature Group is deleted) while its views and supplemental data are still around.
        if not wr.catalog.does_table_exist(database, table, boto3_session=cls.boto3_session):
            cls.log.info(f"DataSource {table} not found in {database}, cleaning up derived tables...")
            try:
                cls.delete_views(table, database)
            except Exception as e:
                cls.log.error(f"Failure when trying to delete views for {data_source_name}: {e}")
            return

        try:
            # Delete the S3 data first. Under the Builder role this DeleteObject is
            # denied, so aborting here leaves the catalog table and views intact
            # rather than dropping them and orphaning the (protected) data.
            s3_path = wr.catalog.get_table_location(database, table, boto3_session=cls.boto3_session)
            s3_path = s3_path if s3_path.endswith("/") else f"{s3_path}/"
            cls.log.info(f"Deleting S3 Storage Objects: {s3_path}...")
            wr.s3.delete_objects(s3_path, boto3_session=cls.boto3_session)

            # Data is gone -- now drop the derived views and the catalog table
            cls.delete_views(table, database)
            cls.log.info(f"Deleting DataCatalog Table: {database}.{table}...")
            wr.catalog.delete_table_if_exists(database, table, boto3_session=cls.boto3_session)

            # Delete any dataframes that were stored in the Dataframe Cache
            cls.log.info("Deleting Dataframe Cache...")
            cls.df_cache.delete_recursive(data_source_name)

            # Delete this DataSource's auto report (if any)
            cls._delete_auto_report("data_sources", data_source_name)
        except Exception as e:
            cls.log.error(f"Failure when trying to delete {data_source_name}: {e}")

    @classmethod
    def delete_views(cls, table: str, database: str):
        """Delete any views associated with this FeatureSet

        Args:
            table (str): Name of Athena Table
            database (str): Athena Database Name
        """
        from workbench.core.views.view_utils import delete_views_and_supplemental_data

        delete_views_and_supplemental_data(table, database, cls.boto3_session)


if __name__ == "__main__":
    """Exercise the AthenaSource Class"""
    import logging

    log = logging.getLogger("workbench")
    log.setLevel(logging.DEBUG)

    # Retrieve a Data Source
    my_data = AthenaSource("abalone_data")

    # Verify that the Athena Data Source exists
    assert my_data.exists()

    # Are we ready?
    print(f"Ready: {my_data.ready()}")

    # What's my Workbench Name
    print(f"Name: {my_data.name}")

    # What's my AWS ARN
    print(f"AWS ARN: {my_data.arn()}")

    # Get the S3 Storage for this Data Source
    print(f"S3 Storage: {my_data.s3_storage_location()}")

    # What's the size of the data?
    print(f"Size of Data (MB): {my_data.size()}")

    # When was it created and last modified?
    print(f"Created: {my_data.created()}")
    print(f"Modified: {my_data.modified()}")

    # Column Names and Types
    print(f"Column Names: {my_data.columns}")
    print(f"Column Types: {my_data.column_types}")
    print(f"Column Details: {my_data.column_details()}")

    # Get the input for this Artifact
    print(f"Input: {my_data.get_input()}")

    # Get Tags associated with this Artifact
    print(f"Tags: {my_data.get_tags()}")

    # Test Queries
    my_data.query(f"select * from {my_data.table} limit 5")

    # Get a sample of the data
    my_df = my_data.sample()
    print(f"Sample Data: {my_df.shape}")
    print(my_df)

    # Get a larger sample of the data
    my_df = my_data.sample(rows=1000)
    print(f"Sample Data: {my_df.shape}")
    print(my_df)

    # Get the Workbench Metadata for this Data Source
    meta = my_data.workbench_meta()
    print("\nWorkbench Meta")
    pprint(meta)

    # Get details for this Data Source
    my_details = my_data.details()
    print("\nDetails")
    pprint(my_details)

    # Get outliers for numeric columns
    my_outlier_df = my_data.outliers()
    print("\nOutliers")
    print(my_outlier_df)

    # Get a smart sample for numeric columns
    smart_sample = my_data.smart_sample()
    print("\nSmart Sample")
    print(smart_sample)

    # Get a larger smart sample of the data
    smart_sample = my_data.smart_sample(rows=1000)
    print(f"Smart Sample: {smart_sample.shape}")
    print(smart_sample)

    # Get descriptive stats for numeric columns
    stat_info = my_data.descriptive_stats()
    print("\nDescriptive Stats")
    pprint(stat_info)

    # Get value_counts for string columns
    value_count_info = my_data.value_counts()
    print("\nValue Counts")
    pprint(value_count_info)

    # Get correlations for numeric columns
    my_correlation_df = my_data.correlations()
    print("\nCorrelations")
    print(my_correlation_df)

    # Get ALL the AWS Metadata associated with this Artifact
    print("\n\nALL Meta")
    pprint(my_data.aws_meta())

    # Get the display columns
    print("\n\nDisplay Columns")
    print(my_data.view("display").columns)

    # Set the computation columns
    # print("\n\nSet Computation Columns")
    # print(my_data.set_computation_columns(my_data.columns))

    # Get the computation columns
    print("\n\nComputation Columns")
    print(my_data.view("computation").columns)

    # Test a Data Source that doesn't exist
    print("\n\nTesting a Data Source that does not exist...")
    my_data = AthenaSource("does_not_exist")
    assert not my_data.exists()
    my_data.workbench_meta()

    # Test Delete
    # print("\n\nTesting Delete...")
    # AthenaSource.managed_delete("test_data")
