"""#1275: the implicit alignment ``V`` has no generators on one-state sectors.

When every charge sector of every family that a final tensor sees has
dimension one (``chi = 1``, or a symmetric env with one state per sector),
``V`` is one sign per sector.  There is no skew generator, ``J_theta`` is
0 x 0, and the backward must hold ``V`` constant (as main does), not reduce
an empty spectrum (Codex on #1308: ``zero-size array to reduction operation
max``).
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

import tenax.algorithms._ctm_energy_ad as ead
from tenax import CTMConfig, ipeps, iPEPSConfig
from tenax.algorithms._ctm_projector_align import _implicit_aligned_Vs
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS as NB
from tenax.algorithms.ipeps import heisenberg_gate

jax.config.update("jax_enable_x64", True)


def test_one_state_sectors_give_a_constant_V():
    def solve(xs, rs):
        return [jnp.sign(xs[0] * rs[0]) * jnp.eye(1)]

    def overlaps(Vs, xs, rs):
        return [Vs[0] * xs[0] * rs[0]]

    def f(x):
        Vs = _implicit_aligned_Vs(solve, overlaps, [[[0]]], [0], [x], [jnp.ones(())])
        return jnp.sum(Vs[0] * x)

    g = jax.grad(f)(jnp.asarray(0.7))
    # V = +1 is held constant, so d(V x)/dx = V.
    np.testing.assert_allclose(g, 1.0)


def test_chi1_bond_phase_gradient_is_finite():
    su = iPEPSConfig(
        max_bond_dim=2, num_imaginary_steps=20, dt=0.05, ctm=CTMConfig(chi=2)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, (A, B), _ = ipeps(heisenberg_gate(), None, su, compute_energy=False)

    def E(s):
        return ead.ctm_energy_implicit(
            {(0, 0): A * s, (1, 0): B},
            NB,
            heisenberg_gate(),
            chi=1,
            max_iter=100,
            conv_tol=1e-8,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            projector_backward="flow",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = jax.grad(E)(1.0)
    assert np.isfinite(float(g))
