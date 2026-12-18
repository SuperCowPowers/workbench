"""GPT models via US Bedrock Runtime only. No OpenAI key or direct API path."""

import json
from contextlib import closing

from botocore.config import Config

from workbench.agent.model_api import Block, Decline, Reply
from workbench.utils.llm_utils import bedrock_client, llm_provider

MODEL = "openai.gpt-5.5"
PROFILE = "us." + MODEL
ASTRA = "openai.gpt-6.3-astra"
# US cross-region Standard USD per million tokens: input, output, cache read, cache write.
# Each model has short and long (>272K input) rates.
RATES = {
    MODEL: ((5.50, 33, 0.55, 5.50), (11, 49.50, 1.10, 11)),
    ASTRA: ((8.80, 44, 0.44, 11), (17.60, 66, 0.88, 22)),
}


def resolve(name):
    """Accept either a Bosco model name or the matching US inference profile."""
    bare = name.removeprefix("us.") if isinstance(name, str) else None
    return bare if bare in RATES else None


def _enrollment(client, session):
    if hasattr(client, "get_trusted_access_program"):
        return client.get_trusted_access_program(programIdentifier="openai-zdr")["status"]

    # Workbench's aiobotocore pin can predate this control-plane operation.
    # Sign the same read-only request with the assumed role, never the shell profile.
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.httpsession import URLLib3Session

    url = client.meta.endpoint_url + "/trusted-access-programs/openai-zdr"
    request = AWSRequest(method="GET", url=url)
    credentials = session.get_credentials().get_frozen_credentials()
    SigV4Auth(credentials, "bedrock", client.meta.region_name).add_auth(request)
    with closing(URLLib3Session(timeout=10)) as http:
        response = http.send(request.prepare())
        if response.status_code != 200:
            raise RuntimeError(
                f"Cannot verify OpenAI ZDR (HTTP {response.status_code}, bedrock:GetTrustedAccessProgram)"
            )
        return json.loads(response.content)["status"]


def check_access(clamp, profile, report=None):
    """Require affirmative checks on the same account and region before inference."""
    client = bedrock_client()
    errors = []
    checks = {
        "Runtime retention": (lambda: client.get_account_data_retention()["mode"], "none"),
        "OpenAI ZDR": (lambda: _enrollment(client, clamp.boto3_session), "enabled"),
        profile: (lambda: client.get_inference_profile(inferenceProfileIdentifier=profile)["status"], "ACTIVE"),
    }
    for name, (read, expected) in checks.items():
        try:
            value = read()
        except Exception as exc:
            if report is None:
                raise
            value = str(exc)
        if report:
            report(f"{name}: {value}")
        if value != expected:
            errors.append(f"{name} requires {expected}, got {value}")
    if errors:
        raise RuntimeError(f"{profile} blocked. " + " | ".join(errors))


def _messages(history):
    messages = []
    for message in history:
        content = message["content"]
        if isinstance(content, str):
            parts = [{"text": content}]
        elif message["role"] == "user":
            parts = [
                {"toolResult": {"toolUseId": b["tool_use_id"], "content": [{"text": b["content"] or "(empty)"}]}}
                for b in content
            ]
        else:
            parts = []
            for b in content:
                if b.type == "text" and b.text.strip():
                    parts.append({"text": b.text})
                elif b.type == "tool_use":
                    parts.append({"toolUse": {"toolUseId": b.id, "name": b.name, "input": b.input}})
        if parts:
            messages.append({"role": message["role"], "content": parts})
    return messages


def _reply(events, on_phase, model=MODEL):
    blocks = []
    pending = {}
    reason = None
    usage = None
    for event in events:
        key, data = next(iter(event.items()))
        if key.endswith("Exception"):
            raise RuntimeError(f"Bedrock stream failed: {key}")
        if key == "contentBlockStart" and "toolUse" in data["start"]:
            tool = data["start"]["toolUse"]
            pending[data["contentBlockIndex"]] = (tool, [])
            on_phase("tool_use", tool["name"])
        elif key == "contentBlockDelta":
            index, delta = data["contentBlockIndex"], data["delta"]
            if "text" in delta:
                if index not in pending:
                    on_phase("text", None)
                pending.setdefault(index, (None, []))[1].append(delta["text"])
            elif "toolUse" in delta:
                pending[index][1].append(delta["toolUse"]["input"])
            elif "reasoningContent" in delta and index not in pending:
                on_phase("thinking", None)
                pending[index] = (None, [])
        elif key == "contentBlockStop":
            tool, chunks = pending.pop(data["contentBlockIndex"], (None, []))
            blocks.append((tool, "".join(chunks)))
        elif key == "messageStop":
            reason = data["stopReason"]
        elif key == "metadata":
            usage = data["usage"]

    if not reason or usage is None:
        raise RuntimeError("Incomplete Bedrock stream")
    counts = dict(
        input=usage["inputTokens"],
        output=usage["outputTokens"],
        cache_read=usage.get("cacheReadInputTokens", 0),
        cache_write=usage.get("cacheWriteInputTokens", 0),
    )
    context = counts["input"] + counts["cache_read"] + counts["cache_write"]
    rates = RATES[model][1 if context > 272000 else 0]
    keys = ("input", "output", "cache_read", "cache_write")
    cost = sum(counts[key] * rate for key, rate in zip(keys, rates)) / 1e6
    if reason in ("guardrail_intervened", "content_filtered", "refusal"):
        return Reply([], "refusal", counts, cost, Decline(reason, None))
    if reason not in ("end_turn", "stop_sequence", "tool_use", "max_tokens", "model_context_window_exceeded"):
        raise RuntimeError(f"Unexpected GPT stop reason: {reason}")
    if reason == "model_context_window_exceeded":
        reason = "max_tokens"
    content = []
    for tool, text in blocks:
        if tool and reason == "tool_use":
            args = json.loads(text or "{}")
            if not isinstance(args, dict):
                raise ValueError("Invalid GPT tool arguments")
            content.append(Block("tool_use", id=tool["toolUseId"], name=tool["name"], input=args))
        elif not tool and text:
            content.append(Block("text", text=text))
    if reason != "max_tokens" and (
        pending or (reason == "tool_use" and not any(b.type == "tool_use" for b in content))
    ):
        raise RuntimeError("Incomplete GPT content or tool call")
    return Reply(content, reason, counts, cost)


class GPT:
    label = "GPT"
    fallback = None

    def send(self, *, model, system, history, tools, effort, max_tokens, on_phase, report=None):
        if model not in RATES or llm_provider() != "bedrock":
            raise RuntimeError("GPT requires a connected Workbench AWS account")
        from workbench.core.cloud_platform.aws.aws_account_clamp import AWSAccountClamp

        clamp = AWSAccountClamp()
        profile = "us." + model
        check_access(clamp, profile, report)
        client = clamp.boto3_session.client(
            "bedrock-runtime", region_name=clamp.region, config=Config(read_timeout=600)
        )
        request = dict(
            modelId=profile,
            messages=_messages(history),
            inferenceConfig={"maxTokens": max_tokens},
            outputConfig={"effort": "xhigh" if effort == "max" else effort},
        )
        if system:
            request["system"] = [{"text": system}]
        if tools:
            request["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": t["name"],
                            "description": t["description"],
                            "inputSchema": {"json": t["input_schema"]},
                        }
                    }
                    for t in tools
                ]
            }
        with closing(client.converse_stream(**request)["stream"]) as events:
            return _reply(events, on_phase, model)


MODELS = dict.fromkeys(RATES, GPT())
