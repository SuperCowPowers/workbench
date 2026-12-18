"""
Verify that Bosco on Bedrock is reachable from this AWS account.

Usage:
    bedrock_verify [model_id]
    bedrock_verify --list

Example:
    bedrock_verify
    bedrock_verify --list
    bedrock_verify openai.gpt-5.5

Runs a tiny round-trip against Bedrock using the Workbench assumed role and
region. See docs/bosco/security.md for setup.
"""

import sys

# Workbench Imports
from workbench.agent import openai
from workbench.utils.config_manager import ConfigManager
from workbench.utils.repl_utils import cprint
from workbench.utils.llm_utils import bedrock_client, default_model, ping_model
from workbench.core.cloud_platform.aws.aws_account_clamp import AWSAccountClamp

DOC_HINT = "See docs/bosco/security.md for setup and model availability."


def list_models():
    """List catalog entries, which do not imply permission to invoke."""
    client = bedrock_client()
    cprint("lightpurple", "Foundation models:")
    for item in client.list_foundation_models()["modelSummaries"]:
        if item["modelId"].startswith(("anthropic.", "openai.")):
            cprint("lightblue", "  " + item["modelId"])
    cprint("lightpurple", "Inference profiles:")
    params = {}
    while True:
        page = client.list_inference_profiles(**params)
        for item in page["inferenceProfileSummaries"]:
            if any(name in item["inferenceProfileId"] for name in ("anthropic.", "openai.")):
                cprint("lightblue", "  " + item["inferenceProfileId"])
        if not page.get("nextToken"):
            break
        params["nextToken"] = page["nextToken"]


def verify_gpt():
    """Exercise the actual adapter and assumed role with synthetic content only."""
    try:
        reply = openai.MODELS[openai.MODEL].send(
            model=openai.MODEL,
            system="",
            history=[{"role": "user", "content": "Reply with READY only."}],
            tools=[],
            effort="low",
            max_tokens=512,
            on_phase=lambda *_: None,
            report=lambda line: cprint("lightblue", line),
        )
        text = "".join(b.text for b in reply.content).strip()
        if reply.stop_reason != "end_turn" or not text:
            raise RuntimeError(f"No completed text response ({reply.stop_reason})")
        cprint("lightgreen", f"Success: {text}")
    except Exception as exc:
        cprint("red", f"GPT-5.5 verification failed: {exc}")
        cprint("lightblue", DOC_HINT)
        sys.exit(1)


def main():
    if "--list" in sys.argv:
        list_models()
        return

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    configured = ConfigManager().get_config("BOSCO_MODEL")
    model_id = (
        args[0] if args else (configured if configured in (openai.MODEL, openai.PROFILE) else default_model("bedrock"))
    )

    clamp = AWSAccountClamp()
    cprint("lightpurple", f"Region: {clamp.region}")
    cprint("lightpurple", f"Model:  {model_id}")

    if model_id in (openai.MODEL, openai.PROFILE):
        return verify_gpt()
    if "openai." in model_id:
        sys.exit(f"Unsupported OpenAI model. Use {openai.MODEL}.")
    ok, detail = ping_model(model_id, provider="bedrock")
    if not ok:
        cprint("red", f"Bedrock call failed: {detail}")
        if "marketplace" in detail.lower():
            cprint("lightblue", "AWS is still enabling this model for your account. Wait a few minutes")
            cprint("lightblue", "and try again; if it keeps failing, contact Workbench support.")
        else:
            cprint("lightblue", "Run 'bedrock_verify --list' to see available models.")
        cprint("lightblue", DOC_HINT)
        sys.exit(1)

    cprint("lightgreen", f"Success: {detail}")


if __name__ == "__main__":
    main()
