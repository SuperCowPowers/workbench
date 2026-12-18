"""Offline checks for the cross-account Astra setup utility."""

import pytest

from scripts.admin import enable_gpt_astra as setup


@pytest.fixture
def account(monkeypatch):
    state = dict(status="eligible", modes={"us-east-1": "none", "us-west-2": "inherit"}, changes=[])

    def aws(profile, region, service, operation, *args):
        assert profile == "test-admin"
        if operation == "get-caller-identity":
            return {"Account": "123456789012"}
        if operation == "get-inference-profile":
            assert args[-1] == setup.PROFILE
            return {
                "status": "ACTIVE",
                "models": [{"modelArn": "arn:aws:bedrock:us-west-2::foundation-model/openai.gpt-6.3-astra"}],
            }
        if operation == "get-trusted-access-program":
            return {"status": state["status"]}
        if operation == "get-account-data-retention":
            return {"mode": state["modes"][region]}
        state["changes"].append((operation, region))
        if operation == "put-trusted-access-program-account-enrollment":
            state["status"] = args[-1]
        elif operation == "put-account-data-retention":
            state["modes"][region] = args[-1]
        elif operation == "converse":
            assert state["status"] == "enabled" and set(state["modes"].values()) == {"none"}
            assert args[1] == setup.PROFILE
            return {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "READY"}]}}}
        else:
            pytest.fail(operation)

    monkeypatch.setenv("AWS_PROFILE", "test-admin")
    monkeypatch.setattr(setup, "aws", aws)
    return state


def test_dry_run_and_account_guard(account):
    assert setup.main([]) == 1
    with pytest.raises(RuntimeError, match="Account mismatch"):
        setup.main(["--apply", "--account-id", "000000000000"])
    with pytest.raises(SystemExit):
        setup.main(["--invoke"])
    assert account["changes"] == []


def test_repeat_apply_and_explicit_invocation(account):
    assert setup.main(["--apply"]) == 0
    assert account["changes"] == [
        ("put-trusted-access-program-account-enrollment", "us-east-1"),
        ("put-account-data-retention", "us-west-2"),
    ]
    account["changes"].clear()
    assert setup.main([]) == 0
    assert setup.main(["--apply", "--invoke"]) == 0
    assert account["changes"] == [("converse", "us-east-1")]


@pytest.mark.parametrize("status", ["requestable", "pending"])
def test_blocked_enrollment(account, status):
    account["status"] = status
    with pytest.raises(RuntimeError, match="OpenAI ZDR"):
        setup.main(["--apply", "--invoke"])
    assert account["changes"] == []


def test_unconfirmed_retention_blocks_activation(account, monkeypatch):
    monkeypatch.setattr(setup.time, "sleep", lambda _: None)
    real = setup.aws

    def stale(profile, region, service, operation, *args):
        if operation == "get-account-data-retention":
            return {"mode": "inherit"}
        return real(profile, region, service, operation, *args)

    monkeypatch.setattr(setup, "aws", stale)
    with pytest.raises(RuntimeError, match="not confirmed"):
        setup.main(["--apply", "--invoke"])
    assert not any(op == "converse" for op, _ in account["changes"])
