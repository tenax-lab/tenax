"""``ctm_ad_mode="root_implicit"`` with ``gs_c4v=True`` runs the C4v engine.

The paper's §III engine (``c4v_root_implicit_energy_and_grad``) was not
selectable: the root-implicit optimizer refused ``gs_c4v``.  On a 1x1 cell it
now optimises the coefficients in the orthonormal C4v basis, as the default
``gs_c4v`` path does, and takes the coefficient gradient as the projection of
the engine's ``dE/dA`` on that basis.

These tests check the wiring: which engine runs, that every state it sees is
C4v-symmetric, and that the gradient the optimizer receives is the derivative
of the energy in the coefficients.  How well the optimization converges is a
benchmark question (``benchmarks/bench_c4v_root_implicit.py``).
"""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

jax.config.update("jax_enable_x64", True)

from tenax.algorithms.ipeps import (  # noqa: E402
    build_c4v_basis,
    c4v_coeffs_from_tensor,
    c4v_tensor_from_coeffs,
    heisenberg_gate,
    sublattice_rotate_gate,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig  # noqa: E402
from tenax.algorithms.ipeps_optimize_root_implicit import (  # noqa: E402
    optimize_gs_ad_root_implicit,
)

SHAPE = (2, 2, 2, 2, 2)


def _basis():
    return jnp.array(build_c4v_basis(2, 2))


def _project(data):
    basis = _basis()
    return c4v_tensor_from_coeffs(c4v_coeffs_from_tensor(data, basis), basis, SHAPE)


def _start(seed: int = 3):
    """A random dense start; deliberately NOT C4v-symmetric."""
    return jnp.asarray(np.random.default_rng(seed).standard_normal(SHAPE))


def _cfg(*, steps=3, chi=4, **kw):
    base = dict(
        max_bond_dim=2,
        unit_cell="1x1",
        gs_c4v=True,
        su_init=False,
        gs_num_steps=steps,
        gs_optimizer="adam",
        gs_learning_rate=5e-2,
        gs_line_search=False,
        gs_metric_precond=False,
        ctm=CTMConfig(
            chi=chi,
            max_iter=200,
            conv_tol=1e-10,
            ctm_ad_mode="root_implicit",
            on_unconverged="warn",
        ),
    )
    base.update(kw)
    return iPEPSConfig(**base)


class _Spy:
    """Stub engine: records each tensor, returns a fixed non-C4v gradient."""

    def __init__(self):
        self.seen = []
        self.grad = jnp.asarray(np.random.default_rng(9).standard_normal(SHAPE))

    def __call__(self, A, gate, **kw):
        self.seen.append(np.asarray(A.todense()))
        return jnp.asarray(-0.4), self.grad


def _stub_engines(monkeypatch):
    c4v = _Spy()
    asym = _Spy()
    monkeypatch.setattr(
        importlib.import_module("tenax.algorithms._ctm_c4v_root_implicit"),
        "c4v_root_implicit_energy_and_grad",
        c4v,
    )
    monkeypatch.setattr(
        importlib.import_module("tenax.algorithms._ctm_root_implicit_asym"),
        "asym_root_implicit_energy_and_grad",
        asym,
    )
    return c4v, asym


def test_gs_c4v_runs_the_c4v_engine_not_the_asymmetric_one(monkeypatch):
    c4v, asym = _stub_engines(monkeypatch)
    optimize_gs_ad_root_implicit(
        sublattice_rotate_gate(heisenberg_gate()), _start(), _cfg()
    )
    assert len(c4v.seen) == 3
    assert asym.seen == []


def test_every_state_the_engine_sees_is_c4v_symmetric(monkeypatch):
    """The start is projected, and no update leaves the C4v subspace, even
    though the stub's gradient has a large non-C4v part."""
    c4v, _asym = _stub_engines(monkeypatch)
    g = np.asarray(c4v.grad)
    g_c4v = np.asarray(_project(c4v.grad))
    assert np.linalg.norm(g - g_c4v) > 0.5 * np.linalg.norm(g)  # regime

    _A, _env, _E = optimize_gs_ad_root_implicit(
        sublattice_rotate_gate(heisenberg_gate()), _start(), _cfg()
    )
    for A in c4v.seen:
        assert np.linalg.norm(A - np.asarray(_project(jnp.asarray(A)))) < 1e-12
        assert abs(np.linalg.norm(A) - 1.0) < 1e-9
    # Non-vacuous: the optimizer did move the state.
    assert np.linalg.norm(c4v.seen[-1] - c4v.seen[0]) > 1e-3
    # And the returned tensor is in the subspace too.
    a = np.asarray(_A.todense())
    assert np.linalg.norm(a - np.asarray(_project(jnp.asarray(a)))) < 1e-12


def test_the_optimizer_gets_the_energy_gradient_in_the_coefficients(monkeypatch):
    """With the real engine, the gradient handed to the optimizer is dE/dc.

    The optimizer is replaced by one that records its gradient and does not
    move; the check is a central difference of the C4v engine's own energy
    along a random coefficient direction.
    """
    import tenax.algorithms._ipeps_optimize_shared as shared
    from tenax.algorithms._ctm_c4v_root_implicit import c4v_root_implicit_energy
    from tenax.core.tensor import DenseTensor

    seen = []

    def _recording_optimizer(_config):
        def init(params):
            return optax.EmptyState()

        def update(grads, state, params=None, **kw):
            seen.append(np.asarray(grads))
            return jax.tree.map(jnp.zeros_like, grads), state

        return optax.GradientTransformation(init, update)

    monkeypatch.setattr(shared, "_build_optimizer", _recording_optimizer)

    gate = sublattice_rotate_gate(heisenberg_gate())
    cfg = _cfg(steps=1, chi=8)
    A_opt, _env, _E = optimize_gs_ad_root_implicit(gate, _start(), cfg)
    assert len(seen) == 1
    g_c = seen[0]

    basis = _basis()
    c0 = np.asarray(c4v_coeffs_from_tensor(A_opt.todense(), basis))
    v = np.random.default_rng(5).standard_normal(c0.shape)
    v -= (v @ c0) / (c0 @ c0) * c0  # tangent to the normalisation sphere
    v /= np.linalg.norm(v)

    def energy(c):
        data = c4v_tensor_from_coeffs(jnp.asarray(c), basis, SHAPE)
        A = DenseTensor(data, A_opt.indices)
        return float(np.real(c4v_root_implicit_energy(A, gate, chi=8, conv_tol=1e-10)))

    h = 1e-4
    fd = (energy(c0 + h * v) - energy(c0 - h * v)) / (2 * h)
    gv = float(np.real(g_c @ v))
    assert abs(fd) > 1e-3  # not a near-null direction
    assert abs(gv - fd) / abs(fd) < 1e-5, (gv, fd)


def test_a_symmetric_tensor_start_is_refused():
    from tenax.core.index import FlowDirection, TensorIndex
    from tenax.core.symmetry import ZnSymmetry
    from tenax.core.tensor import SymmetricTensor

    sym = ZnSymmetry(2)

    def leg(flow, lbl):
        return TensorIndex(
            symmetry=sym,
            sectors=np.array([0, 1]),
            multiplicities=np.array([1, 1]),
            flow=flow,
            label=lbl,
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
    with pytest.raises(TypeError, match="dense-only"):
        optimize_gs_ad_root_implicit(
            sublattice_rotate_gate(heisenberg_gate()), A, _cfg(steps=1)
        )
