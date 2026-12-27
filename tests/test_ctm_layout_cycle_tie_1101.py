"""#1101: the eager layout phase detects a cycle of any period, and warns
when an eager chi cut splits tied values across charge sectors.

Mechanism tests: the eager sweep and the layout reader are replaced by stubs,
so each test drives the phase through a chosen sequence of layouts.
Measured on the real state (U(1) XXZ D=3, #1101): a re-entered phase cycled
with period 3 and ran to the cap; at a symmetric layout the +q/-q spectra
agree to 3e-15 of s_max, and a split layout then breaks the symmetry.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tenax.algorithms._ctm_python_loop as cpl
from tenax.algorithms import _ctm_utils
from tenax.algorithms._ctm_utils import _select_chi_slots


def _drive(monkeypatch, outputs, ties_at=()):
    """Run the phase on stub envs: each eager sweep returns the next layout
    name; sweep numbers in ``ties_at`` record one tie split."""
    it = iter(outputs)
    calls = []

    def _sweep(site, start, **kw):
        calls.append(start)
        n = len(calls)
        if n in ties_at and _ctm_utils._TIE_SPLITS is not None:
            _ctm_utils._TIE_SPLITS.append(
                {"kept_charge": -6, "dropped_charge": 6, "value": 0.0097}
            )
        return next(it), None, None

    monkeypatch.setattr(cpl, "_eager_ctm_sweep", _sweep)
    monkeypatch.setattr(cpl, "_charge_sorted_envs", lambda e: e)
    monkeypatch.setattr(cpl, "_chi_layout", lambda e: e)
    return calls


def _phase(start, max_sweeps=20, compare_input=False, avoid_layout=None):
    return cpl._adapt_symmetric_layout(
        None,
        start,
        max_sweeps=max_sweeps,
        gauge_pair=None,
        compare_input=compare_input,
        avoid_layout=avoid_layout,
    )


def test_a_period_three_cycle_stops_the_phase(monkeypatch):
    # Cold: o1 echoes the tiling T and does not count; A, B, C, A is a cycle.
    calls = _drive(monkeypatch, ["T", "A", "B", "C", "A"] + ["X"] * 30)
    envs, n, outcome = _phase("T")
    assert (envs, n, outcome) == ("A", 5, "cycle")
    assert len(calls) == 5


def test_a_warm_period_three_cycle_counts_the_input(monkeypatch):
    _drive(monkeypatch, ["B", "C", "A"] + ["X"] * 30)
    assert _phase("A", compare_input=True) == ("A", 3, "cycle")


def test_the_two_cycle_rule_is_unchanged(monkeypatch):
    _drive(monkeypatch, ["X", "T", "X", "T"] + ["Y"] * 30)
    assert _phase("T", avoid_layout="T") == ("X", 4, "cycle")


def test_the_cold_first_output_is_not_a_cycle_partner(monkeypatch):
    # T, X, T, T: o3 == o1 is not a cycle (o1 may echo the tiling); o4 == o3
    # is stable.  This is the chi=9 case the old rule got wrong (~6e-4).
    _drive(monkeypatch, ["T", "X", "T", "T"])
    assert _phase("T") == ("T", 4, "stable")


def test_a_stable_phase_with_no_tie_does_not_warn(monkeypatch):
    _drive(monkeypatch, ["T", "A", "A"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _phase("T") == ("A", 3, "stable")
    assert _ctm_utils._TIE_SPLITS is None  # restored


def test_a_tie_split_warns_once(monkeypatch):
    _drive(monkeypatch, ["T", "A", "A"], ties_at=(1, 2))
    with pytest.warns(UserWarning, match=r"#1101") as rec:
        _phase("T")
    msgs = [str(r.message) for r in rec if "#1101" in str(r.message)]
    assert len(msgs) == 1 and "2 cut(s)" in msgs[0], msgs
    assert _ctm_utils._TIE_SPLITS is None


def _cut(values, charges, chi, base=None):
    rec = []
    saved = _ctm_utils._TIE_SPLITS
    _ctm_utils._TIE_SPLITS = rec
    try:
        keep = _select_chi_slots(
            np.asarray(values), np.asarray(charges), base_charges=base, chi=chi
        )
    finally:
        _ctm_utils._TIE_SPLITS = saved
    return keep, rec


def test_the_cut_records_a_tie_across_sectors():
    keep, rec = _cut([1.0, 0.5, 0.5 * (1 + 1e-13)], [0, 1, -1], chi=2)
    assert len(keep) == 2 and len(rec) == 1
    assert {rec[0]["kept_charge"], rec[0]["dropped_charge"]} == {1, -1}


@pytest.mark.parametrize(
    "values, charges",
    [
        ([1.0, 0.5, 0.4], [0, 1, -1]),  # a clean gap
        ([1.0, 0.5, 0.5], [0, 1, 1]),  # a tie inside one sector
        ([1.0, 0.5, 0.5 * (1 + 1e-6)], [0, 1, -1]),  # above the tolerance
        ([1.0, 0.5, 0.0, 0.0], [0, 1, 2, -2]),  # a tie of zeros (rank deficient)
    ],
)
def test_the_cut_records_no_tie_otherwise(values, charges):
    _, rec = _cut(values, charges, chi=len(values) - 1)
    assert rec == []


def test_the_cut_records_nothing_by_default():
    assert _ctm_utils._TIE_SPLITS is None
    keep = _select_chi_slots(
        np.array([1.0, 0.5, 0.5]), np.array([0, 1, -1]), base_charges=None, chi=2
    )
    assert len(keep) == 2


def test_a_same_charge_pair_at_the_boundary_does_not_hide_the_split():
    # Codex on #1293: the floor keeps one slot per base charge, the free cut
    # keeps a -1 slot at 0.5, and two slots at 0.5 are dropped (-1 and +1).
    # The boundary pair (-1 kept, -1 dropped) shares a charge; the dropped
    # +1 slot is still a tie split across sectors.
    values = [1.0, 0.9, 0.8, 0.5, 0.5, 0.5]
    charges = [0, -1, 1, -1, -1, 1]
    keep, rec = _cut(values, charges, chi=4, base=np.array([-1, 0, 1]))
    assert len(keep) == 4 and 5 not in list(keep)  # the regime: +1 at 0.5 dropped
    assert len(rec) == 1
    assert {rec[0]["kept_charge"], rec[0]["dropped_charge"]} == {-1, 1}
