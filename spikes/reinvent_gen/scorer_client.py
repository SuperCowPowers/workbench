"""Zero-dependency REINVENT 4 ExternalProcess thin client for the Workbench scoring server.

Reads SMILES (one per line) from stdin, POSTs them to a warm `workbench_scorer.py --serve`
(or `run_spike.py --run-reinvent`) HTTP endpoint, and prints the REINVENT 4 JSON payload to
stdout. Because this script imports only the Python standard library, per-step process startup
is ~25ms instead of paying Workbench/AWS/RDKit import overhead on every RL step.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Thin ExternalProcess client for WorkbenchScorer HTTP server.")
    parser.add_argument("--url", required=True, help="Scoring server URL, e.g. http://127.0.0.1:8765/score")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    args = parser.parse_args()

    body = sys.stdin.read().encode("utf-8")
    req = urllib.request.Request(
        args.url,
        data=body,
        headers={"Content-Type": "text/plain; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        sys.stdout.write(resp.read().decode("utf-8"))


if __name__ == "__main__":
    main()
