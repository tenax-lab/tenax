"""``target_charge`` is checked on the JIT executors too (#1297).

``dmrg()`` validated the initial MPS sector only after the accelerator
dispatch, and the JIT executors return early, so on the default GPU path and
on ``accelerator="jit"`` a wrong-sector MPS ran unchecked: a sector-2 start
with ``target_charge=0`` returned E=-2.0020 in sector 2 (the sector-0 ground
state is -2.4936) and no error.  The Python loop also checks the sector after
every sweep; the symmetric JIT executor now checks its returned state once.
"""

from __future__ import annotations

import jax
import pytest

from tenax.algorithms.auto_mpo import build_auto_mpo
from tenax.algorithms.dmrg import DMRGConfig, compute_mps_sector, dmrg
from tenax.core.mps import FiniteMPS
from tenax.core.symmetry import U1Symmetry

L = 6


def _mpo():
    terms = []
    for i in range(L - 1):
        terms += [
            (1.0, "Sz", i, "Sz", i + 1),
            (0.5, "Sp", i, "Sm", i + 1),
            (0.5, "Sm", i, "Sp", i + 1),
        ]
    return build_auto_mpo(terms, L, symmetric=True)


def _mps(charge):
    return FiniteMPS.random(
        L,
        d=2,
        chi=4,
        key=jax.random.PRNGKey(0),
        symmetric=True,
        symmetry=U1Symmetry(),
        target_charge=charge,
    )


def _sector(mps):
    return compute_mps_sector([mps.get_tensor(i) for i in range(L)])


@pytest.mark.parametrize("accelerator", ["jit", "off"])
def test_a_wrong_sector_start_is_refused_on_every_path(accelerator):
    with pytest.raises(ValueError, match="does not match target_charge=0"):
        dmrg(
            _mpo(),
            _mps(2),
            DMRGConfig(
                max_bond_dim=8, num_sweeps=2, target_charge=0, accelerator=accelerator
            ),
        )


def test_a_right_sector_start_runs_on_the_jit_path():
    r = dmrg(
        _mpo(),
        _mps(0),
        DMRGConfig(max_bond_dim=8, num_sweeps=4, target_charge=0, accelerator="jit"),
    )
    assert _sector(r.mps) == 0
    assert r.energy == pytest.approx(-2.4935771339, abs=1e-6)


def test_the_jit_executor_checks_the_sector_it_returns(monkeypatch):
    """Mock the jitted sweep to hand back a sector-2 state for a sector-0 run."""
    import tenax.algorithms._jit_sweep as js

    wrong = [_mps(2).get_tensor(i) for i in range(L)]
    monkeypatch.setattr(
        js, "jit_dmrg_sweep_symmetric", lambda *a, **k: ([-1.0, -1.0], wrong)
    )
    with pytest.raises(RuntimeError, match="Sector drift detected after the JIT"):
        dmrg(
            _mpo(),
            _mps(0),
            DMRGConfig(
                max_bond_dim=8, num_sweeps=2, target_charge=0, accelerator="jit"
            ),
        )
