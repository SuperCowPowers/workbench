"""Enable GPT-6.3 Astra for Bosco on US Bedrock Runtime using AWS CLI v2.42+.

    python scripts/admin/enable_gpt_astra.py --profile idb-dev-admin
    python scripts/admin/enable_gpt_astra.py --profile idb-dev-admin --apply --invoke

Defaults to AWS_PROFILE and us-east-1. No Workbench imports or WORKBENCH_CONFIG
required. Dry run exits 0 when the profile and privacy checks pass, 1 otherwise.
Use --account-id to guard against selecting the wrong account.

--apply enables account-wide OpenAI ZDR and sets Runtime retention to none in
the source and US profile destination regions. This affects other workloads,
including blocking models that require retention. No IAM or CDK changes.
--invoke also sends a billable synthetic prompt. First use can accept the model
EULA and initiate an AWS Marketplace subscription. Only use if authorized.
After deploying Workbench Core, run bedrock_verify openai.gpt-6.3-astra as
the normal Workbench user to verify the assumed role separately.
"""

import argparse
import json
import os
import subprocess
import sys
import time

PROFILE = "us.openai.gpt-6.3-astra"
PROGRAM = ("--program-identifier", "openai-zdr")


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default=os.getenv("AWS_PROFILE"), help="AWS administrator profile")
    parser.add_argument("--region", default="us-east-1", help="US source region (default: us-east-1)")
    parser.add_argument("--account-id", help="Abort if STS returns a different account ID")
    parser.add_argument("--apply", action="store_true", help="Enable ZDR and enforce account retention settings")
    parser.add_argument("--invoke", action="store_true", help="With --apply, invoke Astra (billable, may accept EULA)")
    args = parser.parse_args(argv)
    if not args.profile:
        parser.error("Specify --profile or set AWS_PROFILE")
    if args.invoke and not args.apply:
        parser.error("--invoke requires --apply")

    def call(*command, region=args.region):
        return aws(args.profile, region, *command)

    def enrollment():
        return call("bedrock", "get-trusted-access-program", *PROGRAM)["status"]

    def retention(region):
        return call("bedrock", "get-account-data-retention", region=region)["mode"]

    account = call("sts", "get-caller-identity")["Account"]
    print(f"{'APPLY' if args.apply else 'DRY RUN'}  {args.profile}  {account}  {args.region}", flush=True)
    if args.account_id and account != args.account_id:
        raise RuntimeError("Account mismatch. Check the selected AWS profile.")

    profile = call("bedrock", "get-inference-profile", "--inference-profile-identifier", PROFILE)
    print(f"{PROFILE}: {profile['status']}")
    if profile["status"] != "ACTIVE" or not profile["models"]:
        raise RuntimeError("Astra US inference profile is unavailable in this region.")
    regions = {args.region}
    for model in profile["models"]:
        arn = model["modelArn"].split(":", 5)
        if len(arn) != 6 or not arn[3].startswith("us-") or arn[5] != "foundation-model/openai.gpt-6.3-astra":
            raise RuntimeError(f"Unexpected inference destination: {model['modelArn']}")
        regions.add(arn[3])

    status = enrollment()
    print(f"OpenAI ZDR: {status}")
    if status == "requestable":
        raise RuntimeError("Contact your AWS account team for OpenAI ZDR approval. Check the payer support plan.")
    if status not in ("eligible", "disabled", "enabled"):
        raise RuntimeError(f"Cannot enable OpenAI ZDR from status {status}.")

    # Read every region before making the first account change.
    modes = {region: retention(region) for region in sorted(regions)}
    for region, mode in modes.items():
        print(f"Runtime retention {region}: {mode}" + (" -> none" if mode != "none" else ""))
    if not args.apply and (status != "enabled" or any(mode != "none" for mode in modes.values())):
        print("Changes needed. Review the account and regions, then rerun with --apply.")
        return 1

    if args.apply:
        if status != "enabled":
            print("Enabling account OpenAI ZDR")
            call("bedrock", "put-trusted-access-program-account-enrollment", *PROGRAM, "--opt-in", "enabled")
            wait_for(enrollment, "enabled", "OpenAI ZDR")
        for region, mode in modes.items():
            if mode != "none":
                print(f"Setting account Runtime retention to none in {region}")
                call("bedrock", "put-account-data-retention", "--mode", "none", region=region)
                wait_for(lambda r=region: retention(r), "none", region)
        if enrollment() != "enabled" or any(retention(region) != "none" for region in modes):
            raise RuntimeError("Final privacy checks failed. No invocation attempted.")

    print("US profile active, OpenAI ZDR enabled and Runtime retention verified.")
    if not args.invoke:
        print("Inference not tested. Use --apply --invoke for a billable activation test.")
        return 0

    response = call(
        "bedrock-runtime",
        "converse",
        "--model-id",
        PROFILE,
        "--messages",
        json.dumps([{"role": "user", "content": [{"text": "Reply with READY only."}]}]),
        "--inference-config",
        "maxTokens=512",
    )
    content = response["output"]["message"]["content"]
    if response["stopReason"] != "end_turn" or not any(block.get("text", "").strip() for block in content):
        raise RuntimeError(f"Astra did not complete the test: {response['stopReason']}")
    print("Astra invocation succeeded. First-use Marketplace setup can take up to 15 minutes.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.TimeoutExpired, KeyError, ValueError) as exc:
        sys.exit(f"Setup stopped: {exc}")
