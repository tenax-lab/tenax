"""#1238: a stored payload from an older init must not be reused.

The D=3 payload of #1238 was written by an older simple update.  Its first
CTM reaches no fixed point, while today's init converges.  The builder kept
any file that existed, so the stale start was reused without a warning.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import benchmarks.varipeps_compare.compare as cmp
from benchmarks.varipeps_compare.payload import load_payload, save_payload

POINT = {"path": "bipartite_2site", "D": 2, "chi": 4}


def _init(value):
    return np.full((2, 2, 2, 2, 2, 2), value, dtype=np.complex128)


@pytest.fixture
def today(monkeypatch):
    """Today's init: a constant array, set per test."""
    state = {"init": _init(1.0)}
    monkeypatch.setattr(cmp, "make_init", lambda **_kw: state["init"])
    return state


def _stored(tmp_path):
    return (
        tmp_path
        / f"{cmp.grid_key(POINT['path'], POINT['D'], POINT['chi'])}_payload.npz"
    )


def test_a_missing_payload_is_written(tmp_path, today):
    path, rebuilt = cmp._build_payload(POINT, tmp_path)
    assert rebuilt
    np.testing.assert_array_equal(load_payload(path)[0], today["init"])


def test_a_current_payload_is_kept(tmp_path, today):
    cmp._build_payload(POINT, tmp_path)
    before = _stored(tmp_path).read_bytes()
    today["init"] = _init(1.0 + 1e-12)  # round-off, not a new init
    _path, rebuilt = cmp._build_payload(POINT, tmp_path)
    assert not rebuilt
    assert _stored(tmp_path).read_bytes() == before


def test_a_stale_payload_is_replaced(tmp_path, today):
    gate = cmp.build_heisenberg_gate()
    save_payload(_stored(tmp_path), init=_init(0.5), gate=gate, meta=POINT)
    path, rebuilt = cmp._build_payload(POINT, tmp_path)
    assert rebuilt
    np.testing.assert_array_equal(load_payload(path)[0], today["init"])


def test_a_payload_with_another_gate_is_replaced(tmp_path, today):
    save_payload(
        _stored(tmp_path),
        init=today["init"],
        gate=cmp.build_sublattice_rotated_gate(),
        meta=POINT,
    )
    _path, rebuilt = cmp._build_payload(POINT, tmp_path)
    assert rebuilt


def test_a_payload_with_another_shape_is_replaced(tmp_path, today):
    gate = cmp.build_heisenberg_gate()
    save_payload(_stored(tmp_path), init=_init(1.0)[0], gate=gate, meta=POINT)
    _path, rebuilt = cmp._build_payload(POINT, tmp_path)
    assert rebuilt


@pytest.mark.parametrize("stale", [False, True])
def test_a_replaced_payload_reruns_both_libraries(tmp_path, today, monkeypatch, stale):
    """Cached results from another init are not a comparison of this one."""
    cmp._build_payload(POINT, tmp_path)
    key = cmp.grid_key(POINT["path"], POINT["D"], POINT["chi"])
    for lib in ("tenax", "varipeps"):
        (tmp_path / f"{key}_{lib}.json").write_text(json.dumps({"status": "cached"}))
    if stale:
        today["init"] = _init(2.0)
    ran = []

    def fake_run(cmd, _log, _timeout):
        ran.append(cmd[2])
        out = cmd[cmd.index("--out") + 1]
        with open(out, "w") as f:
            json.dump({"status": "rerun"}, f)
        return True, ""

    monkeypatch.setattr(cmp, "_run_subprocess", fake_run)
    res = cmp._run_one_point(POINT, tmp_path, force=False)
    if stale:
        assert sorted(ran) == [
            "benchmarks.varipeps_compare.run_tenax",
            "benchmarks.varipeps_compare.run_varipeps",
        ]
        assert res.tenax["status"] == res.varipeps["status"] == "rerun"
    else:
        assert ran == []
        assert res.tenax["status"] == res.varipeps["status"] == "cached"


def test_an_interrupted_rerun_still_reruns_the_other_library(
    tmp_path, today, monkeypatch
):
    """Codex P2 on #1276: the invalidation must outlive the process."""
    cmp._build_payload(POINT, tmp_path)
    key = cmp.grid_key(POINT["path"], POINT["D"], POINT["chi"])
    for lib in ("tenax", "varipeps"):
        (tmp_path / f"{key}_{lib}.json").write_text(json.dumps({"status": "old"}))
    today["init"] = _init(2.0)
    ran = []

    def fake_run(cmd, _log, _timeout):
        if cmd[2].endswith("run_varipeps") and not ran.count("restarted"):
            raise KeyboardInterrupt  # the run stops after tenax finished
        ran.append(cmd[2])
        with open(cmd[cmd.index("--out") + 1], "w") as f:
            json.dump({"status": "new"}, f)
        return True, ""

    monkeypatch.setattr(cmp, "_run_subprocess", fake_run)
    with pytest.raises(KeyboardInterrupt):
        cmp._run_one_point(POINT, tmp_path, force=False)
    ran.append("restarted")
    res = cmp._run_one_point(POINT, tmp_path, force=False)
    assert ran == [
        "benchmarks.varipeps_compare.run_tenax",
        "restarted",
        "benchmarks.varipeps_compare.run_varipeps",
    ]
    assert res.tenax["status"] == res.varipeps["status"] == "new"
