"""Offline checks for the Bosco Bedrock setup command."""

import importlib.util
from pathlib import Path

import pytest

# Admin scripts are outside the installed Workbench package in tox.
SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts/admin/agents/bedrock.py"
spec = importlib.util.spec_from_file_location("bedrock_admin", SCRIPT_PATH)
bedrock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bedrock)


@pytest.fixture
def account(monkeypatch):
    state = dict(status="eligible", modes={"us-east-1": "none", "us-west-2": "inherit"}, agreements=set(), writes=[])

    def aws(profile, region, service, op, *args):
        if op == "get-caller-identity":
            return {"Account": "123456789012"}
        if op == "get-inference-profile":
            model = args[-1].removeprefix("us.")
            return {
                "status": "ACTIVE",
                "models": [{"modelArn": f"arn:aws:bedrock:us-west-2::foundation-model/{model}"}],
            }
        if op == "get-trusted-access-program":
            return {"status": state["status"]}
        if op == "get-account-data-retention":
            return {"mode": state["modes"][region]}
        if op == "get-foundation-model-availability":
            return {
                "agreementAvailability": {"status": "AVAILABLE" if args[-1] in state["agreements"] else "NOT_AVAILABLE"}
            }
        state["writes"].append((profile, region, op))
        if op == "put-trusted-access-program-account-enrollment":
            state["status"] = args[-1]
        elif op == "put-account-data-retention":
            state["modes"][region] = args[-1]
        elif op == "converse":
            assert args[1].startswith("us.")
            assert set(state["modes"].values()) == {"none"}
            if args[1].startswith("us.openai."):
                assert state["status"] == "enabled"
            if not state.get("pending"):
                state["agreements"].add(args[1].removeprefix("us."))
            return {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "READY"}]}}}
        else:
            pytest.fail(op)

    monkeypatch.setattr(bedrock, "aws", aws)
    monkeypatch.setattr(bedrock, "profile_region", lambda p: "us-west-2" if p == "west" else "us-east-1")
    monkeypatch.setenv("AWS_PROFILE", "test-admin")
    from types import SimpleNamespace

    state["elapsed"] = 0

    def sleep(delay):
        state["elapsed"] += delay

    monkeypatch.setattr(bedrock, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: state["elapsed"]))
    return state


def test_read_only_and_identity_guard(account):
    assert bedrock.main([]) == 1
    assert bedrock.main(["--apply", "--account-id", "000000000000"]) == 1
    assert not account["writes"]


def test_full_setup_and_repeat(account):
    assert bedrock.main(["--apply"]) == 0
    assert account["agreements"] == set(bedrock.MODELS)
    assert len(account["writes"]) == 7
    account["writes"].clear()
    assert bedrock.main([]) == 0
    assert bedrock.main(["--apply"]) == 0
    assert not account["writes"]


@pytest.mark.parametrize("status", ["requestable", "pending"])
def test_blocked_gpt_still_sets_up_claude(account, status):
    account["status"] = status
    assert bedrock.main(["--apply"]) == 1
    assert account["agreements"] == {m for m in bedrock.MODELS if m.startswith("anthropic.")}
    assert account["status"] == status


def test_incomplete_retention_blocks_inference(account, monkeypatch):
    real = bedrock.aws

    def stale(profile, region, service, op, *args):
        if op == "get-account-data-retention":
            return {"mode": "inherit"}
        return real(profile, region, service, op, *args)

    monkeypatch.setattr(bedrock, "aws", stale)
    assert bedrock.main(["--apply"]) == 1
    assert not account["agreements"]


def test_pending_subscription_and_profile_regions(account, capsys):
    account["pending"] = True
    assert bedrock.main(["--apply", "--profile", "west", "east", "--models", "anthropic.claude-sonnet-5"]) == 1
    assert account["elapsed"] == 900
    assert capsys.readouterr().out.count("TIMEOUT") == 2
    assert [(p, r) for p, r, op in account["writes"] if op == "converse"] == [
        ("west", "us-west-2"),
        ("east", "us-east-1"),
    ]


@pytest.mark.parametrize("denied", [True, False])
def test_agreement_eventually_available_without_reinvocation(account, monkeypatch, capsys, denied):
    account["pending"] = True
    real = bedrock.aws

    def delayed(profile, region, service, op, *args):
        if op == "get-foundation-model-availability" and account["elapsed"] >= 60:
            account["agreements"].add(args[-1])
        response = real(profile, region, service, op, *args)
        if op == "converse" and denied:
            raise RuntimeError("AccessDeniedException: aws-marketplace:Subscribe")
        return response

    monkeypatch.setattr(bedrock, "aws", delayed)
    assert bedrock.main(["--apply", "--models", "openai.gpt-5.5"]) == 0
    assert account["elapsed"] == 60
    assert sum(op == "converse" for _, _, op in account["writes"]) == 1
    assert "openai.gpt-5.5: AVAILABLE" in capsys.readouterr().out.split("Final Marketplace agreement status")[-1]


def test_only_unresolved_agreements_polled(account, monkeypatch):
    calls = []

    def read(profile, region, service, op, *args):
        assert op == "get-foundation-model-availability"
        calls.append(profile)
        if profile == "west" and account["elapsed"] == 0:
            raise RuntimeError("temporary read error")
        return {"agreementAvailability": {"status": "AVAILABLE"}}

    monkeypatch.setattr(bedrock, "aws", read)
    results = {(p, "us-east-1", "openai.gpt-5.5"): "PENDING" for p in ["west", "east"]}
    bedrock.poll_agreements(results)
    assert calls == ["east", "west", "west"]
    assert set(results.values()) == {"AVAILABLE"}


def test_unrelated_denial_is_not_polled(account, monkeypatch):
    real = bedrock.aws

    def denied(profile, region, service, op, *args):
        if op == "converse":
            raise RuntimeError("AccessDeniedException: bedrock:InvokeModel")
        return real(profile, region, service, op, *args)

    monkeypatch.setattr(bedrock, "aws", denied)
    assert bedrock.main(["--apply"]) == 1
    assert account["elapsed"] == 0


def test_dry_run_does_not_wait(account):
    account["modes"]["us-west-2"] = "none"
    account["status"] = "enabled"
    assert bedrock.main([]) == 1
    assert not account["writes"]
    assert account["elapsed"] == 0
