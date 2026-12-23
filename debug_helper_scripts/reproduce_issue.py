"""Run the reproduction agent on an issue and show what it did (slice 8).

    uv run python debug_helper_scripts/reproduce_issue.py samples/issues/bug.json
    uv run python debug_helper_scripts/reproduce_issue.py --title "..." --body-file body.md

Real model (Groq) + real sandbox (Docker, image from sandbox/Dockerfile).
Prints each run (exit code, last line of stderr), then the verdict.
"""

import argparse
import json
import sys
from pathlib import Path

from githubtriage.logging_setup import configure_logging
from githubtriage.repro_agent import reproduce
from githubtriage.repro_evidence import check_verdict


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("issue_file", nargs="?", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--body-file", type=Path)
    args = parser.parse_args()
    if args.issue_file:
        issue = json.loads(args.issue_file.read_text(encoding="utf-8"))["issue"]
        title, body = issue["title"], issue["body"]
    else:
        title, body = args.title, args.body_file.read_text(encoding="utf-8")

    configure_logging(level="WARNING")
    attempt = reproduce(title, body)
    for i, run in enumerate(attempt.runs, 1):
        last = (run.stderr.strip().splitlines() or [""])[-1][:120]
        print(f"run {i} [{run.run_id[:8]}] exit {run.exit_code}  {last}")
    print(
        f"stopped: {attempt.stop_reason} after {attempt.turns} turns, {attempt.tokens} tokens"
    )
    if attempt.verdict:
        v = attempt.verdict
        cited = v.evidence_run_id[:8] if v.evidence_run_id else "-"
        print(f"agent claims: {v.status} (evidence {cited})")
        print(f"explanation: {v.explanation}")
    # What the maintainer would see: the claim after the evidence check.
    checked = check_verdict(attempt, body)
    print(f"after the check: {checked.status} — {checked.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
