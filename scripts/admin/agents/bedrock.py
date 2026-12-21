"""Set up all five Bosco models on US Bedrock Runtime with AWS CLI v2.42+.

    python scripts/admin/agents/bedrock.py
    python scripts/admin/agents/bedrock.py --profile sandbox-admin stage-admin --apply

Defaults to AWS_PROFILE and each profile's configured region. No Workbench config needed.
Without --apply, only report readiness. Exit 1 if any checks fail or agreements are pending.
With --apply, enable account-wide OpenAI ZDR when eligible, enforce account Runtime
retention of none in source and destination regions, and invoke models missing agreements.
This can block other workloads requiring retention. First use is billable and can accept
model terms and start Marketplace subscriptions. Only apply if authorized.
After activation, check pending Marketplace agreements together every 30 seconds for
up to 15 minutes. Polling never invokes a model or repeats a write. No changes to IAM,
stacks, Mantle, or user preferences.
"""

import argparse
import json
import os
import subprocess
import sys
import time

POLL_SECONDS = 30
WAIT_SECONDS = 15 * 60
PROGRAM = ("--program-identifier", "openai-zdr")


MODELS = (
    "anthropic.claude-sonnet-5",
    "openai.gpt-5.5",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-opus-5",
    "openai.gpt-6.3-astra",
)
ERRORS = (RuntimeError, OSError, subprocess.TimeoutExpired, KeyError, ValueError)


def aws(profile, region, *args):
    cmd = ["aws", "--profile", profile, "--region", region, "--output", "json", "--no-cli-pager", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{region} {args[1]} failed: {result.stderr.strip()}")
    return json.loads(result.stdout or "{}")


def wait_for(read, expected, label):
    """Allow a bounded propagation delay without repeating writes."""
    for attempt in range(13):
        if attempt:
            time.sleep(5)
        if read() == expected:
            return
    raise RuntimeError(f"{label} not confirmed as {expected}. Wait a few minutes and rerun.")


def profile_region(profile):
    result = subprocess.run(
        ["aws", "configure", "get", "region", "--profile", profile], capture_output=True, text=True, timeout=15
    )
    if result.returncode or not result.stdout.strip():
        raise RuntimeError("Cannot resolve profile region. Check --profile or provide --region.")
    return result.stdout.strip()


def destinations(call, model):
    inference_id = "us." + model
    info = call("bedrock", "get-inference-profile", "--inference-profile-identifier", inference_id)
    if info["status"] != "ACTIVE" or not info["models"]:
        raise RuntimeError("No active US inference profile")
    regions = set()
    for destination in info["models"]:
        arn = destination["modelArn"].split(":", 5)
        if len(arn) != 6 or not arn[3].startswith("us-") or arn[5] != "foundation-model/" + model:
            raise RuntimeError(f"Unexpected inference destination: {destination['modelArn']}")
        regions.add(arn[3])
    return regions


def agreement(call, model):
    info = call("bedrock", "get-foundation-model-availability", "--model-id", model)
    return info["agreementAvailability"]["status"]


def invoke(call, model):
    inference_id = "us." + model
    reply = call(
        "bedrock-runtime",
        "converse",
        "--model-id",
        inference_id,
        "--messages",
        json.dumps([{"role": "user", "content": [{"text": "Reply with READY only."}]}]),
        "--inference-config",
        "maxTokens=512",
    )
    if reply["stopReason"] != "end_turn" or not any(
        part.get("text", "").strip() for part in reply["output"]["message"]["content"]
    ):
        raise RuntimeError(f"Activation test did not return completed text ({reply['stopReason']})")


def check_agreement(call, model, apply):
    """Only a confirmed agreement counts as available, even if the first invocation succeeded."""
    state = agreement(call, model)
    if state == "AVAILABLE" or not apply:
        return state
    if state == "PENDING":
        return "PENDING"
    if state != "NOT_AVAILABLE":
        return f"Unexpected agreement state {state}"
    try:
        invoke(call, model)
    except RuntimeError as exc:
        # Marketplace can deny the initial request while provisioning access.
        # Do not mask an unrelated IAM denial or retry the paid invocation.
        if "AccessDeniedException" not in str(exc) or "marketplace" not in str(exc).lower():
            raise
        print(f"  {model}: Marketplace denied the initial invocation; checking agreement", flush=True)
    return "PENDING"


def poll_agreements(results):
    """Share one deadline across all accounts. Only recheck unresolved agreements."""
    pending = {key for key, value in results.items() if value == "PENDING"}
    deadline = time.monotonic() + WAIT_SECONDS
    last = {}
    while pending:
        for key in sorted(pending):
            profile, region, model = key
            try:
                state = agreement(lambda *args: aws(profile, region, *args), model)
            except ERRORS as exc:
                last[key] = f"status check failed: {exc}"
                continue
            if state in ("NOT_AVAILABLE", "PENDING"):
                last[key] = state
                continue
            results[key] = state
            pending.remove(key)
            print(f"  {profile} {model}: {state}", flush=True)
        if not pending:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            for key in pending:
                results[key] = f"TIMEOUT ({last[key]}); check Marketplace permissions and subscription status"
            break
        delay = min(POLL_SECONDS, remaining)
        print(f"Waiting for {len(pending)} Marketplace agreement(s). Next check in {delay:.0f}s.", flush=True)
        time.sleep(delay)


def setup_account(profile, region, models, apply, results):
    def call(*command, target=region):
        return aws(profile, target, *command)

    def enrollment():
        return call("bedrock", "get-trusted-access-program", *PROGRAM)["status"]

    def retention(target):
        return call("bedrock", "get-account-data-retention", target=target)["mode"]

    routes = {}
    failures = {}
    for model in models:
        try:
            routes[model] = {region} | destinations(call, model)
        except ERRORS as exc:
            failures[model] = str(exc)

    # Read all affected regions before any writes. Check each shared region once.
    modes = {r: retention(r) for r in sorted(set().union(*routes.values()))}
    gpt = [m for m in routes if m.startswith("openai.")]
    if gpt:
        try:
            status = enrollment()
            print(f"  OpenAI ZDR: {status}", flush=True)
            if apply and status in ("eligible", "disabled"):
                call("bedrock", "put-trusted-access-program-account-enrollment", *PROGRAM, "--opt-in", "enabled")
                wait_for(enrollment, "enabled", "OpenAI ZDR")
                status = "enabled"
                print("  OpenAI ZDR enabled")
            if status != "enabled":
                hint = "Contact your AWS account team." if status == "requestable" else "Enrollment required."
                raise RuntimeError(f"OpenAI ZDR {status}. {hint}")
        except ERRORS as exc:
            failures.update({model: str(exc) for model in gpt})

    for target, mode in modes.items():
        affected = [m for m, regions in routes.items() if target in regions and m not in failures]
        print(f"  Runtime retention {target}: {mode}", flush=True)
        if mode == "none" or not affected:
            continue
        try:
            if not apply:
                raise RuntimeError(f"{target} requires retention none")
            call("bedrock", "put-account-data-retention", "--mode", "none", target=target)
            wait_for(lambda r=target: retention(r), "none", target)
            print(f"  {target} retention set to none")
        except ERRORS as exc:
            failures.update({model: str(exc) for model in affected})

    for model in models:
        key = (profile, region, model)
        if model in failures:
            results[key] = f"SKIPPED ({failures[model]})"
            print(f"  {model}: {results[key]}")
            continue
        try:
            if apply:
                if model in gpt and enrollment() != "enabled":
                    raise RuntimeError("OpenAI ZDR no longer confirmed")
                if any(retention(r) != "none" for r in sorted(routes[model])):
                    raise RuntimeError("Retention no longer confirmed")
            results[key] = check_agreement(call, model, apply)
        except ERRORS as exc:
            results[key] = f"ERROR ({exc})"
        print(f"  {model}: {results[key]}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", nargs="+", help="One or more admin profile names (default AWS_PROFILE)")
    parser.add_argument("--region", help="Override the configured source region for all selected profiles")
    parser.add_argument("--account-id", help="Require this account ID (single profile only)")
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Optional subset of Bosco model IDs")
    parser.add_argument("--apply", action="store_true", help="Apply ZDR settings and activate missing agreements")
    args = parser.parse_args(argv)
    profiles = args.profile or [os.getenv("AWS_PROFILE")]
    if not profiles[0] or (args.account_id and len(profiles) != 1):
        parser.error("Provide --profile or AWS_PROFILE. With --account-id select exactly one profile.")
    models = list(dict.fromkeys(args.models or MODELS))
    results = {}
    for profile in dict.fromkeys(profiles):
        region = args.region or "unknown"
        try:
            region = args.region or profile_region(profile)
            account = aws(profile, region, "sts", "get-caller-identity")["Account"]
            print(f"{'APPLY' if args.apply else 'DRY RUN'}  {profile}  {account}  {region}", flush=True)
            if args.account_id and account != args.account_id:
                raise RuntimeError("Account mismatch. No invocation attempted.")
            setup_account(profile, region, models, args.apply, results)
        except ERRORS as exc:
            for model in models:
                results.setdefault((profile, region, model), f"ERROR ({exc})")
    if args.apply:
        poll_agreements(results)
    print("\nFinal Marketplace agreement status")
    for (profile, region, model), status in results.items():
        print(f"  {profile}  {region}  {model}: {status}")
    return int(any(status != "AVAILABLE" for status in results.values()))


if __name__ == "__main__":
    sys.exit(main())
