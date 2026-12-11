"""Decide the "Tests (macOS, Python 3.12)" gate from the macOS core shards.

The gate is a required check.  It used to fail whenever the macOS core matrix
did not succeed outright.  When GitHub has no macOS runner to give a shard, it
cancels the job ("The job was not acquired by Runner of type hosted even after
multiple attempts") without running a test, and the failed gate then drops the
PR from the merge queue: #1243 was dropped three times that way on 2026-12-10
and 11, with every Linux check green.

This passes the gate when every macOS core shard either succeeded or was
cancelled before any runner took it.  Anything else fails it: a failure, a
timeout, a skip, a cancel after a runner took the job, or a runnerless cancel
without GitHub's no-runner annotation (a superseded run, a manual cancel).
When a shard is skipped this way it warns, so the PR shows that it merged
with less macOS coverage.  The daily scheduled run and pushes to main still
run the macOS shards and the macOS full-test buckets.

Usage: macos_gate.py <repo> <run_id> <run_attempt> --expect <n_shards>
Reads the jobs with ``gh api`` (GH_TOKEN needs actions:read and checks:read).
Exits 0 to pass, 1 to fail; any API error fails closed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

NO_RUNNER = "was not acquired by Runner"


def _gh_json(path: str):
    out = subprocess.run(
        ["gh", "api", path], check=True, capture_output=True, text=True
    ).stdout
    return json.loads(out)


def select_shards(jobs: list[dict]) -> list[dict]:
    """The macOS core-shard jobs, e.g. ``Core shard 1 (macOS, Python 3.12)``."""
    return [
        j
        for j in jobs
        if j.get("name", "").startswith("Core shard ") and "(macOS," in j["name"]
    ]


def _never_ran(job: dict) -> bool:
    return not job.get("runner_id") and not job.get("runner_name") and not job.get(
        "steps"
    )


def _no_runner_cancel(job: dict, annotations: list[dict]) -> bool:
    return (
        job.get("conclusion") == "cancelled"
        and _never_ran(job)
        and any(
            a.get("annotation_level") == "failure" and NO_RUNNER in a.get("message", "")
            for a in annotations
        )
    )


def verdict(shards: list[tuple[dict, list[dict]]], *, expect: int):
    """``(ok, lines)`` for ``(job, annotations)`` pairs; lines go to the log."""
    if len(shards) != expect:
        return False, [
            f"::error::found {len(shards)} macOS core shard jobs, expected {expect}."
        ]
    lines, skipped, ok = [], [], True
    for job, annotations in shards:
        name, conclusion = job["name"], job.get("conclusion")
        if conclusion == "success":
            lines.append(f"{name}: success")
        elif _no_runner_cancel(job, annotations):
            skipped.append(name)
            lines.append(
                f"::warning::{name.replace('Core shard', 'shard')} got no runner "
                "(cancelled before any test ran); not counted against the gate."
            )
        else:
            ok = False
            lines.append(f"::error::{name}: {conclusion}")
    if ok and len(skipped) == expect:
        lines.append(
            "::warning::no macOS core shard ran: this gate passes with no macOS "
            "coverage.  The daily run and pushes to main still run macOS."
        )
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("run_id")
    p.add_argument("run_attempt")
    p.add_argument("--expect", type=int, required=True)
    args = p.parse_args(argv)
    try:
        jobs = _gh_json(
            f"repos/{args.repo}/actions/runs/{args.run_id}"
            f"/attempts/{args.run_attempt}/jobs?per_page=100"
        )["jobs"]
        shards = []
        for job in select_shards(jobs):
            # Only a runnerless cancel can pass on its annotations.
            ann = (
                _gh_json(f"repos/{args.repo}/check-runs/{job['id']}/annotations")
                if job.get("conclusion") == "cancelled" and _never_ran(job)
                else []
            )
            shards.append((job, ann))
    except Exception as exc:  # fail closed: no verdict without the data
        print(f"::error::could not read the macOS shard jobs: {exc}")
        return 1
    ok, lines = verdict(shards, expect=args.expect)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
