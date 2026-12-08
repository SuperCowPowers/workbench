"""Tests for the Batch trigger Lambda (aws_setup/workbench_compute/.../lambdas/batch_trigger/handler.py).

The handler is loaded from its file and run against a stubbed Batch client: no AWS calls.
"""

import importlib.util
import json
from pathlib import Path

import pytest

HANDLER_PATH = (
    Path(__file__).parents[2] / "aws_setup/workbench_compute/workbench_compute/lambdas/batch_trigger/handler.py"
)
N_FILLER = 250  # RUNNABLE jobs, enough for three list_jobs pages


class FakeBatch:
    """Batch client stub: a fixed set of active jobs, paged 100 at a time."""

    def __init__(self):
        # job ID -> (status, PIPELINE_OUTPUTS value or None)
        self.jobs = {f"filler{i}": ("RUNNABLE", f"model:filler{i}") for i in range(N_FILLER)}
        self.jobs["A"] = ("RUNNING", "model:a-dt,model:a-extra")
        self.jobs["X"] = ("PENDING", "fs:x")
        self.jobs["no_outputs"] = ("RUNNABLE", None)
        self.submitted = []

    def get_paginator(self, operation):
        assert operation == "list_jobs"
        return self

    def paginate(self, jobQueue, jobStatus):
        ids = [job_id for job_id, (status, _) in self.jobs.items() if status == jobStatus]
        for i in range(0, max(len(ids), 1), 100):
            yield {"jobSummaryList": [{"jobId": job_id} for job_id in ids[i : i + 100]]}

    def describe_jobs(self, jobs):
        assert len(jobs) <= 100
        details = []
        for job_id in jobs:
            outputs = self.jobs[job_id][1]
            env = [{"name": "PIPELINE_OUTPUTS", "value": outputs}] if outputs else []
            details.append({"jobId": job_id, "container": {"environment": env}})
        return {"jobs": details}

    def submit_job(self, **kwargs):
        self.submitted.append(kwargs)
        return {"jobId": "new"}


@pytest.fixture
def trigger(monkeypatch):
    """The handler module wired to a FakeBatch; returns (module, fake)."""
    for name in ["WORKBENCH_BUCKET", "JOB_QUEUE", "JOB_DEF_SMALL", "JOB_DEF_MEDIUM", "JOB_DEF_LARGE"]:
        monkeypatch.setenv(name, name.lower())
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    spec = importlib.util.spec_from_file_location("batch_trigger_handler", HANDLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fake = FakeBatch()
    monkeypatch.setattr(module, "batch", fake)
    return module, fake


def send(module, **message):
    module.lambda_handler({"Records": [{"body": json.dumps(message)}]}, None)


def test_active_jobs_by_output_sees_every_page(trigger):
    module, _ = trigger
    producers = module.active_jobs_by_output()
    assert producers["model:a-dt"] == ["A"]
    assert producers["model:a-extra"] == ["A"]
    assert producers["fs:x"] == ["X"]
    assert all(producers[f"model:filler{i}"] == [f"filler{i}"] for i in range(N_FILLER))


def test_skips_when_an_active_job_produces_the_output(trigger):
    module, fake = trigger
    send(module, script_path="s3://b/a.py", outputs=["model:a-dt"], inputs=["fs:x"])
    assert fake.submitted == []


def test_skips_duplicate_beyond_the_first_page(trigger):
    module, fake = trigger
    send(module, script_path="s3://b/f.py", outputs=[f"model:filler{N_FILLER - 1}"], inputs=[])
    assert fake.submitted == []


def test_submits_with_depends_on_active_producers(trigger):
    module, fake = trigger
    send(module, script_path="s3://b/b.py", outputs=["model:b-dt"], inputs=["fs:x", "model:a-dt", "fs:static"])
    assert len(fake.submitted) == 1
    job = fake.submitted[0]
    assert sorted(dep["jobId"] for dep in job["dependsOn"]) == ["A", "X"]
    env = {e["name"]: e["value"] for e in job["containerOverrides"]["environment"]}
    assert env["PIPELINE_OUTPUTS"] == "model:b-dt"
    assert env["ML_PIPELINE_S3_PATH"] == "s3://b/b.py"


def test_job_without_outputs_always_submits(trigger):
    module, fake = trigger
    send(module, script_path="s3://b/d.py", outputs=[], inputs=[])
    assert len(fake.submitted) == 1
    assert "dependsOn" not in fake.submitted[0]
