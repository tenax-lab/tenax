"""The symmetric root polish pins a cycling charge layout (#909).

On the #909 state (D=2 Z2, chi=4, sublattice-rotated Heisenberg, Adam step 6
from ``RandomState(2)``) the retained charge layout of the four cuts repeats
with period 2: cut 2 and cut 3 take turns at a 3+1 split.  The bonds then
always carry the previous sweep's layout, ``_env_matches_layouts`` is False
on every polish sweep, and ``root_parametrize_sym`` raised.  Now the loop
detects the cycle, pins the layout with the largest retained weight, warns,
and polishes under it for another ``polish_steps`` sweeps.

The core tests drive the loop with a mocked layout sequence; the slow test
runs the issue's reproducer through step 7.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._ctm_root_implicit_symmetric as R
from tenax.algorithms._ctm_root_implicit_sym_sectors import BondLayout

L22 = BondLayout.from_dims({0: 2, 1: 2})
L31 = BondLayout.from_dims({0: 3, 1: 1})
#: The two layouts of the measured cycle: the 3+1 split on cut 2, then cut 3.
SIG_A = (L22, L22, L31, L22)
SIG_B = (L22, L22, L22, L31)


@pytest.mark.parametrize(
    ("history", "period"),
    [
        ([SIG_A, SIG_B, SIG_A, SIG_B], 2),
        ([SIG_B, SIG_A, SIG_B, SIG_A, SIG_B], 2),
        ([SIG_A, SIG_B, SIG_A], None),  # one period and a half is not a cycle
        ([SIG_A, SIG_A], None),  # period 1 is not detected
        ([SIG_A, SIG_B, (L31,) * 4, SIG_A, SIG_B, (L31,) * 4], 3),
        ([SIG_A, SIG_B, SIG_B, SIG_A], None),
    ],
)
def test_the_period_needs_two_equal_halves(history, period):
    assert R._layout_period(history) == period


class _Leaf:
    """Stands in for an environment tensor: the loop only rescales it."""

    _data = jnp.ones(1)

    def __mul__(self, _other):
        return self


class _Projs:
    def __init__(self, layout):
        self.layout = layout


def _drive(monkeypatch, sequence, weights, polish_steps):
    """Run the polish loop on a mocked layout sequence that never matches."""
    calls = iter(sequence * 50)
    overrides = []

    def fake_all_projectors(env, a, chi, prev, *, layout_override=None):
        sig = layout_override if layout_override is not None else next(calls)
        return [_Projs(layout) for layout in sig]

    def fake_sweep(env, a, chi, projs, *, layout_override=None):
        overrides.append(layout_override)
        return env, projs

    monkeypatch.setattr(R, "all_projectors_sym", fake_all_projectors)
    monkeypatch.setattr(R, "sweep_sym", fake_sweep)
    monkeypatch.setattr(R, "_env_matches_layouts", lambda env, projs: False)
    if callable(weights):
        weight_of = weights
    else:

        def weight_of(projs):
            return weights[tuple(p.layout for p in projs)]

    monkeypatch.setattr(R, "_retained_weight", weight_of)
    env = R.SymEnv(*[_Leaf() for _ in range(8)])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as err:
            R.root_parametrize_sym(env, None, 4, polish_steps=polish_steps)
    return overrides, [w for w in rec if "#909" in str(w.message)], str(err.value)


@pytest.mark.parametrize(("heavier", "lighter"), [(SIG_A, SIG_B), (SIG_B, SIG_A)])
def test_a_period_two_cycle_pins_the_heavier_layout(monkeypatch, heavier, lighter):
    weights = {heavier: 3.9, lighter: 3.8}
    overrides, hits, message = _drive(monkeypatch, [SIG_A, SIG_B], weights, 10)

    assert len(hits) == 1, [str(w.message) for w in hits]
    assert "period 2" in str(hits[0].message)
    # Four mismatched sweeps find the cycle; then the pin holds for another
    # polish_steps = 10 sweeps.
    assert overrides == [None] * 3 + [heavier] * 11, overrides
    assert "pinned" in message and "polish_steps=10" in message


def test_the_pin_uses_the_weights_of_the_latest_cycle(monkeypatch):
    """A layout's weight drifts between occurrences (Codex P2 on #1282).

    A, B, A, B with weights 3.99, 3.8, 3.7, 3.9: A was heavier the first
    time, B is heavier in the cycle that is detected, so B is pinned.
    """
    drift = iter([3.99, 3.8, 3.7, 3.9])
    overrides, hits, _ = _drive(
        monkeypatch, [SIG_A, SIG_B], lambda projs: next(drift), 10
    )
    assert len(hits) == 1
    assert overrides == [None] * 3 + [SIG_B] * 11, overrides


def test_no_cycle_no_pin(monkeypatch):
    seq = [SIG_A, SIG_B, (L31,) * 4, (L22,) * 4, (L31, L22, L22, L22)]
    weights = {s: 1.0 for s in seq}
    overrides, hits, message = _drive(monkeypatch, seq[:5], weights, 4)
    assert hits == []
    assert overrides == [None] * 4
    assert "pinned" not in message and "polish_steps=4" in message


def test_a_caller_override_is_never_replaced(monkeypatch):
    """The trap test's override must reach every sweep unchanged."""
    calls = []

    def fake_sweep(env, a, chi, projs, *, layout_override=None):
        calls.append(layout_override)
        return env, projs

    monkeypatch.setattr(
        R,
        "all_projectors_sym",
        lambda env, a, chi, prev, *, layout_override=None: [
            _Projs(x) for x in layout_override
        ],
    )
    monkeypatch.setattr(R, "sweep_sym", fake_sweep)
    monkeypatch.setattr(R, "_env_matches_layouts", lambda env, projs: False)
    env = R.SymEnv(*[_Leaf() for _ in range(8)])
    with pytest.raises(ValueError):
        R.root_parametrize_sym(env, None, 4, polish_steps=6, layout_override=SIG_A)
    assert calls == [SIG_A] * 6


@pytest.mark.slow
def test_the_909_reproducer_gets_past_step_six():
    """The issue's script: steps 0-5 unchanged, steps 6 and 7 pin and finish.

    Measured (2026-12-24, CPU): steps 0-5 give the issue's energies to all
    digits (main raised at step 6); step 6 pins and gives E = -0.242959036,
    step 7 pins and gives -0.277255880.  The other layout of the step-6 cycle
    gives -0.242806824.
    """
    import optax

    import tenax
    from tenax.core.index import FlowDirection, TensorIndex
    from tenax.core.symmetry import ZnSymmetry
    from tenax.core.tensor import SymmetricTensor

    jax.config.update("jax_enable_x64", True)
    sym = ZnSymmetry(2)

    def leg(flow, label):
        return TensorIndex(
            symmetry=sym,
            sectors=np.array([0, 1]),
            multiplicities=np.array([1, 1]),
            flow=flow,
            label=label,
        )

    A = SymmetricTensor.random_normal_np(
        (
            leg(FlowDirection.IN, "u"),
            leg(FlowDirection.OUT, "d"),
            leg(FlowDirection.IN, "l"),
            leg(FlowDirection.OUT, "r"),
            leg(FlowDirection.OUT, "phys"),
        ),
        np.random.RandomState(2),
    )
    A = A * (1.0 / (A.norm() + 1e-12))
    gate = tenax.sublattice_rotate_gate(tenax.heisenberg_gate()).todense()
    gate = gate.reshape(2, 2, 2, 2)
    opt = optax.adam(1e-2)
    state = opt.init(A)
    energies, pinned = [], []
    for _step in range(8):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            E, g, _ = R.sym_root_implicit_energy_and_grad(A, gate, chi=4, max_iter=200)
        energies.append(float(E))
        pinned.append(any("#909" in str(w.message) for w in rec))
        upd, state = opt.update(g, state, A)
        A = optax.apply_updates(A, upd)
        A = A * (1.0 / (A.norm() + 1e-12))

    assert energies[5] == pytest.approx(-0.2077580901, abs=1e-9)
    assert pinned[:6] == [False] * 6
    assert pinned[6], "step 6 is the cycling state; it must pin"
    assert energies[6] == pytest.approx(-0.242959036, abs=1e-6)
    assert all(b < a for a, b in zip(energies, energies[1:], strict=False))
