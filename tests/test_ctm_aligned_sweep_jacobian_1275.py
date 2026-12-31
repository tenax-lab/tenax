"""#1275: the flowing backward of one aligned 2x2 sweep is its Jacobian.

The fixture is a D=3, chi=8 Heisenberg state from simple update.  At its CTM
fixed point every kept singular value of the projector SVDs comes in a pair
split by 1e-11 to 1e-9, and the first move's alignment leaves one joint
rotation of its families free (``J_theta`` singular).  The shipped backward
was 1e8 off there.  This test holds the four pieces of the fix together:

* D1, the covariant M' backward (``_covariant_dense_svd``);
* D2, the implicit alignment ``V`` (``_implicit_aligned_Vs``);
* the adjoint solved on the range of ``J_theta``, which is singular in the
  first move;
* D3, the quarter roots for the halves (``_quarter_roots``).

Measured: u^T J v from the VJP matches the central difference of the sweep
to 8e-9.  A plain solve on ``J_theta`` fails it (error 10, measured before D3),
and so does the fix without D1 or without D3 (about 3e-2 without D3).
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._ctm_energy_ad as ead
import tenax.algorithms._ctm_tensor_convergence as ctc
from tenax import CTMConfig, ipeps, iPEPSConfig
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS as NB
from tenax.algorithms.ad_utils import _bond_gauge_families, _bond_phase_fix_envs
from tenax.algorithms.ipeps import heisenberg_gate

jax.config.update("jax_enable_x64", True)

CHI = 8
COORDS = ((0, 0), (1, 0))


@pytest.fixture(scope="module")
def fixed_point():
    mp = pytest.MonkeyPatch()
    # The aligned branch only: the forward gate is not what this tests.
    mp.setattr(ctc, "has_exact_pair", lambda envs, gap=None: jnp.asarray(True))
    # The jitted CTM step is memoised: a trace from an earlier test would keep
    # the real gate.  Trace afresh, and leave no patched trace behind.
    ead._VJP_CACHE.clear()
    jax.clear_caches()
    cap = {}
    orig = ead._make_jit_ctm_step

    def wrap(*a, **k):
        f = orig(*a, **k)

        def g(sites, envs, **kw):
            if not isinstance(jax.tree.leaves(envs)[0], jax.core.Tracer):
                cap.update(sites=sites, envs=envs, kw=kw, f=f)
            return f(sites, envs, **kw)

        return g

    mp.setattr(ead, "_make_jit_ctm_step", wrap)
    # The legacy engine (deprecated, #869): the regime above was measured on
    # its state.  On the rewrite's near-symmetric state, perturbed or not, the
    # pairs are not split the same way and the backward is 3e-4 to 1.5e-2 off
    # the FD (#1314); the fix has to be certified on the state it was built on.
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
        A = A * (1.0 / A.norm())
        B = B * (1.0 / B.norm())
        ead.ctm_energy_implicit(
            dict(zip(COORDS, (A, B))),
            NB,
            heisenberg_gate(),
            chi=CHI,
            max_iter=300,
            conv_tol=1e-10,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            projector_backward="flow",
        )
    residual = ead.get_last_implicit_ad_diagnostics().get(
        "forward_stationarity_residual"
    )
    yield cap, residual
    mp.undo()
    ead._VJP_CACHE.clear()
    jax.clear_caches()


def test_the_backward_is_the_jacobian_of_the_aligned_sweep(fixed_point):
    cap, residual = fixed_point
    # The regime: a converged fixed point, and the backward it differentiates
    # is the flowing one on the aligned branch.
    assert residual is not None and residual < 1e-9
    assert cap["kw"]["projector_backward"] == "flow"
    assert cap["kw"]["align_projectors"] is True

    step, sites, kw = cap["f"], cap["sites"], cap["kw"]
    leaves0, treedef = jax.tree.flatten(cap["envs"])
    fams = _bond_gauge_families(COORDS, NB)

    def F(ls, live_ref):
        e = jax.tree.unflatten(treedef, list(ls))
        ref = e if live_ref else jax.tree.map(jax.lax.stop_gradient, e)
        out = step(sites, e, **kw)[0]
        return jnp.concatenate(
            [x.ravel() for x in jax.tree.leaves(_bond_phase_fix_envs(out, ref, fams))]
        )

    rng = np.random.RandomState(7)
    y0 = F(leaves0, True)
    u = jnp.asarray(rng.standard_normal(y0.shape))
    v = [jnp.asarray(rng.standard_normal(x.shape)) for x in leaves0]
    _, vjp = jax.vjp(lambda *ls: F(ls, False), *leaves0)
    ad = sum(float(jnp.sum(g * d)) for g, d in zip(vjp(u), v))
    fds = []
    for h in (1e-5, 1e-6):
        plus = F([x + h * d for x, d in zip(leaves0, v)], True)
        minus = F([x - h * d for x, d in zip(leaves0, v)], True)
        fds.append(float(jnp.sum(u * (plus - minus))) / (2 * h))
    # The forward is smooth on this branch: the FD does not move with h.
    assert abs(fds[0] - fds[1]) < 1e-6 * abs(fds[1])
    assert abs(ad - fds[1]) < 1e-6 * abs(fds[1])
