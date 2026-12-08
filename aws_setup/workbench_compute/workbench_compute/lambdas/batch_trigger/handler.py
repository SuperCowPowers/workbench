"""Batch Trigger Lambda: Processes SQS messages and submits jobs to AWS Batch.

This Lambda handles job dependencies by:
1. Reading the artifact outputs/inputs from the SQS message body
2. Querying Batch for active jobs and the artifacts they produce
3. Skipping the submit when an active job already produces one of this job's outputs
4. Submitting with dependsOn to ensure proper execution order
"""

import json
import os
import boto3
from datetime import datetime

batch = boto3.client("batch")

WORKBENCH_BUCKET = os.environ["WORKBENCH_BUCKET"]
JOB_QUEUE = os.environ["JOB_QUEUE"]
JOB_DEFINITIONS = {
    "small": os.environ["JOB_DEF_SMALL"],
    "medium": os.environ["JOB_DEF_MEDIUM"],
    "large": os.environ["JOB_DEF_LARGE"],
}


def active_jobs_by_output() -> dict[str, list[str]]:
    """Map each artifact ref to the active Batch jobs that produce it.

    Covers every job in SUBMITTED, PENDING, RUNNABLE, STARTING, or RUNNING status, reading
    the refs from the PIPELINE_OUTPUTS variable in the job's container environment.

    Returns:
        dict[str, list[str]]: artifact ref (e.g., "fs:aqsol_features") -> job IDs producing it
    """
    job_ids = []
    paginator = batch.get_paginator("list_jobs")
    for status in ["SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING"]:
        for page in paginator.paginate(jobQueue=JOB_QUEUE, jobStatus=status):
            job_ids.extend(job["jobId"] for job in page["jobSummaryList"])

    producers: dict[str, list[str]] = {}
    for i in range(0, len(job_ids), 100):  # describe_jobs takes at most 100 IDs
        for job in batch.describe_jobs(jobs=job_ids[i : i + 100])["jobs"]:
            for env in job.get("container", {}).get("environment", []):
                if env.get("name") == "PIPELINE_OUTPUTS":
                    for ref in filter(None, env.get("value", "").split(",")):
                        producers.setdefault(ref, []).append(job["jobId"])
    return producers


def lambda_handler(event, context):
    """Process SQS messages and submit Batch jobs with dependencies."""

    for record in event["Records"]:
        try:
            message = json.loads(record["body"])
            script_path = message["script_path"]  # s3://bucket/path/to/script.py
            size = message.get("size", "small")
            extra_env = message.get("environment", {})

            # Read dependency info from message
            outputs = message.get("outputs", [])
            inputs = message.get("inputs", [])

            # An active job already produces these outputs: a second one would only rebuild
            # the same artifacts and collide with the first when it registers them
            producers = active_jobs_by_output()
            duplicates = sorted({job_id for ref in outputs for job_id in producers.get(ref, [])})
            if duplicates:
                print(f"Skipping {script_path}: active job(s) {duplicates} already produce {outputs}")
                continue

            script_name = script_path.rstrip("/").rsplit("/", 1)[-1].removesuffix(".py")
            job_name = f"workbench_{script_name}_{datetime.now():%Y%m%d_%H%M%S}"

            # Get job definition name from environment variables
            job_def_name = JOB_DEFINITIONS.get(size, JOB_DEFINITIONS["small"])

            # Build environment variables
            env_vars = [
                {"name": "ML_PIPELINE_S3_PATH", "value": script_path},
                {"name": "WORKBENCH_BUCKET", "value": WORKBENCH_BUCKET},
                *[{"name": k, "value": v} for k, v in extra_env.items()],
            ]

            # Add outputs to environment for dependency tracking (comma-separated)
            if outputs:
                env_vars.append({"name": "PIPELINE_OUTPUTS", "value": ",".join(outputs)})

            # Build job submission parameters
            submit_params = {
                "jobName": job_name,
                "jobQueue": JOB_QUEUE,
                "jobDefinition": job_def_name,
                "containerOverrides": {"environment": env_vars},
            }

            # If this job has inputs, look for jobs that produce those outputs
            if inputs:
                dependency_job_ids = sorted({job_id for ref in inputs for job_id in producers.get(ref, [])})

                if dependency_job_ids:
                    # Add dependencies (up to 20 supported by AWS Batch)
                    submit_params["dependsOn"] = [
                        {"jobId": job_id, "type": "SEQUENTIAL"} for job_id in dependency_job_ids[:20]
                    ]
                    print(f"Job {job_name} will depend on {len(dependency_job_ids)} job(s): {dependency_job_ids}")

            # Submit Batch job
            response = batch.submit_job(**submit_params)
            print(f"Submitted job: {job_name} ({response['jobId']})")
            if outputs:
                print(f"  Outputs: {outputs}")
            if inputs:
                print(f"  Inputs: {inputs}")

        except Exception as e:
            print(f"Error processing message: {e}")
            raise  # Let SQS retry via DLQ

    return {"statusCode": 200}
