"""Offline GPT adapter, IAM preflight, and verifier tests."""

from unittest.mock import MagicMock
import sys

import boto3
import pytest
from botocore.validate import validate_parameters

from workbench.agent import bosco, openai
from workbench.agent.tools import TOOL_SCHEMAS
from workbench.scripts import bedrock_verify
from workbench.utils.config_manager import ConfigManager


@pytest.fixture
def aws(monkeypatch):
    control = MagicMock()
    control.get_account_data_retention.return_value = {"mode": "none"}
    control.get_trusted_access_program.return_value = {"status": "enabled"}
    control.get_inference_profile.return_value = {"status": "ACTIVE"}
    clamp = MagicMock(region="us-east-1")
    monkeypatch.setattr(openai, "bedrock_client", lambda: control)
    monkeypatch.setattr(openai, "llm_provider", lambda: "bedrock")
    monkeypatch.setattr("workbench.core.cloud_platform.aws.aws_account_clamp.AWSAccountClamp", lambda: clamp)
    monkeypatch.setattr(bedrock_verify, "AWSAccountClamp", lambda: clamp)
    return control, clamp.boto3_session.client.return_value


def tail(reason):
    return [
        {"messageStop": {"stopReason": reason}},
        {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 2}}},
    ]


def send(history):
    return openai.GPT().send(
        model=openai.MODEL,
        system="test",
        history=history,
        tools=TOOL_SCHEMAS,
        effort="medium",
        max_tokens=512,
        on_phase=lambda *_: None,
    )


def test_tool_roundtrip(aws):
    control, runtime = aws
    stream = runtime.converse_stream.return_value["stream"]
    stream.__iter__.return_value = [
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "abc", "name": "lookup"}}}},
        *[
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": chunk}}}}
            for chunk in ('{"x":', "1}")
        ],
        {"contentBlockStop": {"contentBlockIndex": 0}},
        *tail("tool_use"),
    ]
    history = [{"role": "user", "content": "test"}]
    result = send(history)
    assert result.content[0].input == {"x": 1}
    assert result.cost_usd == pytest.approx(0.0002211)
    assert result.counts["cache_read"] == 2
    history.extend(
        [
            {"role": "assistant", "content": result.content},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "abc", "content": "ok"}]},
        ]
    )
    stream.__iter__.return_value = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        *tail("end_turn"),
    ]
    assert send(history).content[0].text == "done"
    request = runtime.converse_stream.call_args.kwargs
    shape = boto3.Session()._session.get_service_model("bedrock-runtime").operation_model("ConverseStream").input_shape
    validate_parameters(request, shape)
    assert request["modelId"] == "us.openai.gpt-5.5"
    assert request["outputConfig"]["effort"] == "medium"
    assert request["messages"][-1]["content"][0]["toolResult"]["toolUseId"] == "abc"
    assert request["messages"][-2]["content"][0]["toolUse"]["input"] == {"x": 1}
    assert control.get_account_data_retention.call_count == 2


@pytest.mark.parametrize(
    "method,result",
    [
        ("get_account_data_retention", {"mode": "default"}),
        ("get_trusted_access_program", {"status": "eligible"}),
        ("get_inference_profile", {"status": "INACTIVE"}),
    ],
)
def test_verifier_blocks_unverified_requests(aws, monkeypatch, method, result):
    control, runtime = aws
    getattr(control, method).return_value = result
    monkeypatch.setattr(sys, "argv", ["bedrock_verify", openai.PROFILE])
    with pytest.raises(SystemExit) as exc:
        bedrock_verify.main()
    assert exc.value.code == 1
    runtime.converse_stream.assert_not_called()


@pytest.mark.parametrize("model", [openai.MODEL, openai.ASTRA, "us." + openai.ASTRA])
def test_configured_verifier(aws, monkeypatch, capsys, model):
    _, runtime = aws
    monkeypatch.setattr(ConfigManager(), "config", {"BOSCO_MODEL": model})
    assert bosco.MODELS[bosco._model()].fallback is None
    monkeypatch.setattr(sys, "argv", ["bedrock_verify"])
    runtime.converse_stream.return_value["stream"].__iter__.return_value = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "READY"}}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        *tail("end_turn"),
    ]
    bedrock_verify.main()
    expected = "us." + model.removeprefix("us.")
    assert runtime.converse_stream.call_args.kwargs["modelId"] == expected
    aws[0].get_inference_profile.assert_called_once_with(inferenceProfileIdentifier=expected)
    assert "Success: READY" in capsys.readouterr().out


def test_no_direct_api(aws, monkeypatch):
    monkeypatch.setattr(openai, "llm_provider", lambda: "anthropic")
    with pytest.raises(RuntimeError, match="AWS account"):
        send([])
    aws[1].converse_stream.assert_not_called()


def test_filtered_and_truncated_events():
    for reason, expected in [("content_filtered", "refusal"), ("max_tokens", "max_tokens")]:
        events = [
            {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"name": "test", "toolUseId": "a"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": "{"}}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            *tail(reason),
        ]
        reply = openai._reply(events, lambda *_: None)
        assert reply.stop_reason == expected
        assert not reply.content
    with pytest.raises(RuntimeError, match="Incomplete"):
        openai._reply([], lambda *_: None)


@pytest.mark.parametrize("tokens,price", [(272000, 8.80), (272001, 17.60)])
def test_astra_context_pricing(tokens, price):
    events = tail("end_turn")
    events[-1]["metadata"]["usage"] = {"inputTokens": tokens, "outputTokens": 0}
    reply = openai._reply(events, lambda *_: None, openai.ASTRA)
    assert reply.cost_usd == pytest.approx(tokens * price / 1e6)
