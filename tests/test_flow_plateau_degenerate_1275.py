"""#1275 end to end: the #1136 degenerate D=3 state at chi=8.

Before #1275 the flowing residual stopped at ~1.2e-8, above
``gmres_tol=1e-10``, and the backward discarded that gradient for the frozen
one, 3.7% off finite differences along this direction (measured 2026-12-24,
CPU: AD -4.1394553e-2, FD -4.1394553e-2 at h=3e-4, frozen -4.2925619e-2).
With the aligned sweep differentiated (D1-D3), the flowing adjoint now
reaches ``gmres_tol``: 6.4e-11 in 53 iterations (2026-12-27).  The plateau
rule itself is tested on a cheap forward in ``test_flow_plateau_1275.py``.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import tenax.algorithms._ctm_energy_ad as ead  # noqa: E402
from tenax import CTMConfig, ipeps, iPEPSConfig  # noqa: E402
from tenax.algorithms._ctm_tensor_convergence import (  # noqa: E402
    CHECKERBOARD_NEIGHBORS as NB,
)
from tenax.algorithms.ipeps import heisenberg_gate  # noqa: E402
from tenax.core.tensor import DenseTensor  # noqa: E402

CHI = 8
COORDS = ((0, 0), (1, 0))


@pytest.fixture(scope="module")
def state():
    # The legacy engine (deprecated, #869): the #1136 degenerate state is its
    # state.  On the rewrite's state the flowing gradient misses FD by 6e-3
    # (-1.1323e-2 vs -1.1390e-2, #1314 CI), so the regime is not the one the
    # docstring measured; same pin as test_ctm_aligned_sweep_jacobian_1275.py.
    su = iPEPSConfig(
        max_bond_dim=3,
        num_imaginary_steps=100,
        dt=0.05,
        ctm=CTMConfig(chi=CHI),
        su_engine="legacy",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(heisenberg_gate(), None, su, compute_energy=False)
    return (A * (1.0 / A.norm()), B * (1.0 / B.norm()))


def _loss(p, pb="flow"):
    return ead.ctm_energy_implicit(
        dict(zip(COORDS, p)),
        NB,
        heisenberg_gate(),
        chi=CHI,
        max_iter=300,
        conv_tol=1e-10,
        conv_method="elementwise",
        forward_gauge="bond_phase",
        gmres_tol=1e-10,
        projector_backward=pb,
    )


def test_the_degenerate_state_keeps_the_flow_gradient(state):
    rng = np.random.RandomState(0)
    v = [rng.standard_normal(t.todense().shape) for t in state]
    nv = np.sqrt(sum((x**2).sum() for x in v))
    v = [x / nv for x in v]

    ead.reset_forward_diagnostics()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = jax.grad(_loss)(state)
    d = dict(ead.get_last_implicit_ad_diagnostics())
    assert d["projector_backward_used"] == "flow", d
    # Regime: the flowing adjoint is solved, not kept at a plateau (#1275).
    assert d["adjoint_residual"] <= 1e-10, d
    assert "flow_plateau_residual" not in d, d
    gv = sum(float(np.sum(np.asarray(gi.todense()) * vi)) for gi, vi in zip(g, v))

    def energy(s):
        moved = tuple(
            DenseTensor(t.todense() + s * jnp.asarray(vi), t.indices)
            for t, vi in zip(state, v)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(_loss(moved))

    h = 3e-4
    fd = (energy(h) - energy(-h)) / (2 * h)
    assert abs(gv - fd) <= 1e-6 * abs(fd), (gv, fd)
    # The frozen gradient is the old answer: far off along this direction.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_frozen = jax.grad(lambda p: _loss(p, pb="frozen"))(state)
    gv_frozen = sum(
        float(np.sum(np.asarray(gi.todense()) * vi)) for gi, vi in zip(g_frozen, v)
    )
    assert abs(gv_frozen - fd) > 1e-2 * abs(fd), (gv_frozen, fd)
