"""``optimize_pess_ad`` warns on the Convention-C loss (#1002).

The default ``loss_builder="convc"`` stays, so that callers with
Convention-C gates keep working, but every call with it must say that the
energy it optimizes is not the kagome energy.  ``loss_builder="exact"``
must not warn.

The loss builders are stubbed to stop the run right after the entry checks:
this tests the warning, not the optimizer.
"""

from __future__ import annotations

import warnings

import jax
import pytest

from tenax.algorithms import pess_optimize
from tenax.algorithms.ipeps_config import CTMConfig
from tenax.algorithms.pess import (
    IPESSState,
    kagome_xxz_pess_cg_gates,
    kagome_xxz_pess_cg_gates_exact,
)


class _Stop(Exception):
    pass


def _stop(*_a, **_k):
    raise _Stop


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(pess_optimize, "build_pess_loss", _stop)
    monkeypatch.setattr(pess_optimize, "build_pess_loss_exact", _stop)
    return IPESSState.random(D=2, d=2, key=jax.random.PRNGKey(0)), CTMConfig(chi=4)


def _run(state, gates, config, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(_Stop):
            pess_optimize.optimize_pess_ad(state, gates, config, max_iter=1, **kw)
    return [w for w in rec if "#1002" in str(w.message)]


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_the_convc_loss_warns_at_the_caller(stubbed, explicit):
    state, config = stubbed
    kw = {"loss_builder": "convc"} if explicit else {}
    hits = _run(state, kagome_xxz_pess_cg_gates(delta=1.0, d=2), config, **kw)

    assert len(hits) == 1, [str(w.message) for w in hits]
    (w,) = hits
    assert w.category is UserWarning
    assert "loss_builder='exact'" in str(w.message)
    assert "kagome_xxz_pess_cg_gates_exact" in str(w.message)
    # stacklevel names the caller's line, not the decorator's wrapper.
    assert w.filename == __file__, w.filename


def test_the_exact_loss_does_not_warn(stubbed):
    state, config = stubbed
    gates = kagome_xxz_pess_cg_gates_exact(delta=1.0, d=2)
    assert _run(state, gates, config, loss_builder="exact") == []
