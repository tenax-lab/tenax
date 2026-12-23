"""The spin-1 kagome anisotropy sweep pairs its gates with its loss (#1002).

``examples/kagome_spin1_xxz_anisotropy_sweep.py`` asks ``optimize_pess_ad``
for ``loss_builder="exact"``.  Until this fix it built its gates with
``kagome_xxz_pess_cg_gates`` (Convention C), which the exact loss rejects,
so every anisotropy raised ``ValueError`` before the optimizer started.

The simple update and the optimizer are stubbed: the test checks the pairing
that the script passes in, with the real gate validator, not convergence.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

from tenax.algorithms import pess_optimize

_SCRIPT = (
    pathlib.Path(__file__).resolve().parent.parent
    / "examples"
    / "kagome_spin1_xxz_anisotropy_sweep.py"
)


def _load_sweep():
    spec = importlib.util.spec_from_file_location("kagome_spin1_sweep", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("delta", [0.0, 1.0])
def test_the_sweep_passes_exact_gates_to_the_exact_loss(monkeypatch, delta):
    sweep = _load_sweep()
    calls = []

    def spy(state, cg_gates, config, *, loss_builder="convc", **kw):
        # The same check optimize_pess_ad runs before it starts (raises on
        # Convention-C gates).
        if loss_builder == "exact":
            pess_optimize._validate_exact_cg_gates(cg_gates)
        else:
            pess_optimize._validate_convc_cg_gates(cg_gates)
        calls.append(loss_builder)
        return state, -1.0

    monkeypatch.setattr(sweep, "pess_simple_update", lambda state, *a, **k: state)
    monkeypatch.setattr(sweep, "optimize_pess_ad", spy)
    monkeypatch.setattr(sweep, "_ipess_per_site_sz", lambda state: 0.0)

    results = sweep.run_anisotropy_sweep([delta], D=2, max_iter=1, verbose=False)

    assert calls == ["exact"], calls
    assert [r["delta"] for r in results] == [delta]
