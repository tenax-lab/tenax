"""The "Tests (macOS, Python 3.12)" gate skips no-runner cancels.

``.github/scripts/macos_gate.py`` decides the gate when the macOS core matrix
did not succeed outright.  The job and annotation shapes below are copied from
a real no-runner cancel (job 149194498167, merge-group run 48558602193).
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

_PATH = pathlib.Path(__file__).parents[1] / ".github" / "scripts" / "macos_gate.py"
_spec = importlib.util.spec_from_file_location("macos_gate", _PATH)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

NO_RUNNER_MSG = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)


def _job(shard, conclusion, *, ran=True, os_tag="macOS, "):
    return {
        "id": 100 + shard,
        "name": f"Core shard {shard} ({os_tag}Python 3.12)",
        "status": "completed",
        "conclusion": conclusion,
        "runner_id": 1000043742 if ran else 0,
        "runner_name": "GitHub Actions 1000043742" if ran else "",
        "steps": [{"name": "Run tests"}] if ran else [],
    }


def _no_runner(shard):
    return _job(shard, "cancelled", ran=False), [
        {"annotation_level": "failure", "message": NO_RUNNER_MSG},
        {"annotation_level": "notice", "message": "Due to capacity constraints"},
    ]


def _ok(shard):
    return _job(shard, "success"), []


def test_all_shards_passed():
    ok, lines = gate.verdict([_ok(1), _ok(2)], expect=2)
    assert ok
    assert not any(line.startswith("::warning::") for line in lines)


def test_one_no_runner_cancel_passes_with_a_warning():
    ok, lines = gate.verdict([_ok(1), _no_runner(2)], expect=2)
    assert ok
    assert any(line.startswith("::warning::") and "shard 2" in line for line in lines)


def test_all_no_runner_cancels_pass_with_no_coverage_warning():
    ok, lines = gate.verdict([_no_runner(1), _no_runner(2)], expect=2)
    assert ok
    assert any("no macOS core shard ran" in line for line in lines)


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "skipped", None])
def test_a_shard_that_did_not_pass_fails(conclusion):
    ok, lines = gate.verdict([_ok(1), (_job(2, conclusion), [])], expect=2)
    assert not ok
    assert any(line.startswith("::error::") for line in lines)


def test_a_cancel_after_a_runner_took_the_job_fails():
    # A timeout or a manual cancel mid-run: tests may have failed unseen.
    ok, _ = gate.verdict([_ok(1), (_job(2, "cancelled"), [])], expect=2)
    assert not ok


@pytest.mark.parametrize(
    "ran",
    [
        {"runner_id": 1000043742},
        {"runner_name": "GitHub Actions 1000043742"},
        {"steps": [{"name": "Run tests"}]},
    ],
)
def test_the_annotation_does_not_excuse_a_job_that_ran(ran):
    # Any sign that a runner took the job means tests may have run.
    job, ann = _no_runner(2)
    ok, _ = gate.verdict([_ok(1), ({**job, **ran}, ann)], expect=2)
    assert not ok


def test_a_runnerless_cancel_without_the_annotation_fails():
    # A queued job cancelled for another reason (a superseded run, a user).
    ok, _ = gate.verdict([_ok(1), (_job(2, "cancelled", ran=False), [])], expect=2)
    assert not ok


def test_the_message_at_notice_level_is_not_enough():
    job, _ = _no_runner(2)
    ann = [{"annotation_level": "notice", "message": NO_RUNNER_MSG}]
    ok, _ = gate.verdict([_ok(1), (job, ann)], expect=2)
    assert not ok


@pytest.mark.parametrize("n", [0, 1, 3])
def test_the_wrong_number_of_shards_fails(n):
    shards = [_ok(k) for k in range(1, n + 1)]
    ok, lines = gate.verdict(shards, expect=2)
    assert not ok
    assert any("expected 2" in line for line in lines)


def test_only_macos_core_shards_are_selected():
    jobs = [
        _job(1, "failure", os_tag=""),  # an ubuntu core shard
        {**_job(9, "failure"), "name": "Full tests (macos-26, Python 3.12, slow)"},
        _job(1, "success"),
        _job(2, "success"),
    ]
    assert [j["name"] for j in gate.select_shards(jobs)] == [
        "Core shard 1 (macOS, Python 3.12)",
        "Core shard 2 (macOS, Python 3.12)",
    ]


def test_main_fails_closed_on_an_api_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("gh: HTTP 502")

    monkeypatch.setattr(gate, "_gh_json", boom)
    assert gate.main(["tenax-lab/tenax", "1", "1", "--expect", "2"]) == 1


def test_main_reads_annotations_only_for_runnerless_cancels(monkeypatch):
    jobs = [_job(1, "success"), _job(2, "cancelled", ran=False)]
    calls = []

    def fake(path):
        calls.append(path)
        if "/jobs" in path:
            return {"jobs": jobs}
        return [{"annotation_level": "failure", "message": NO_RUNNER_MSG}]

    monkeypatch.setattr(gate, "_gh_json", fake)
    assert gate.main(["tenax-lab/tenax", "7", "2", "--expect", "2"]) == 0
    assert calls == [
        "repos/tenax-lab/tenax/actions/runs/7/attempts/2/jobs?per_page=100",
        "repos/tenax-lab/tenax/check-runs/102/annotations",
    ]
