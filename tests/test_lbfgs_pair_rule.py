"""The L-BFGS loops keep a curvature pair by one relative rule.

A pair (s, y) enters the L-BFGS history when s.y > 1e-8 |s| |y|
(``_metric_precond.keep_lbfgs_pair``): the angle of s and y decides, not
their size.  The charged C4v loop has used this rule since #1212.  The dense
1x1, 2-site and multisite loops used an absolute floor, s.y > 1e-10, before.

Measured on 2026-11-27 (D=2 Heisenberg, chi=16, gs_grad_norm_tol=1e-7), the
absolute floor dropped every pair below |g| ~ 8e-6, all with s.y > 0 and
cos(s, y) = 0.26-0.99.  With the relative rule the smallest |g| fell 1.4x
(1x1 with C4v) and 5.7x (2-site with C4v), at the same energy (6e-12).  At
the default gs_grad_norm_tol=1e-5 the two rules took the same decision at
every pair.

Mechanism tests: the loop tests stub the rule and spy on the two-loop
recursion.  They do not test convergence.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tenax.algorithms._metric_precond as _mp
from tenax import (
    CTMConfig,
    heisenberg_gate,
    iPEPSConfig,
    optimize_gs_ad,
    sublattice_rotate_gate,
)
from tenax.core.lattice import checkerboard

NUM_STEPS = 3
# The dense metric L-BFGS loops: _optimize_gs_ad_tensor (1x1, with the metric
# H0 and, under gs_c4v, the identity H0), _optimize_gs_ad_tensor_2site and
# _optimize_gs_ad_multisite.
LOOPS = ("1x1", "1x1_c4v", "2site", "multisite")


def _pair(s_norm, y_norm, cos):
    """Vectors s, y with these norms and this cosine."""
    s = jnp.array([s_norm, 0.0])
    y = y_norm * jnp.array([cos, np.sqrt(1.0 - cos**2)])
    return s, y


def test_the_pair_rule_is_relative():
    """The angle of s and y decides, not their size.

    The kept pair is one that the absolute floor dropped (2-site, D=2,
    chi=16, gs_grad_norm_tol=1e-7, step 26): |s| = 3.4e-6, |y| = 1.0e-5,
    cos(s, y) = 0.97, so s.y = 3.3e-11.
    """
    s, y = _pair(3.4e-6, 1.0e-5, 0.97)
    assert float(jnp.vdot(s, y)) < 1e-10, "vacuous: the old floor keeps the pair"
    assert _mp.keep_lbfgs_pair(s, y)
    for scale in (1e-6, 1e6):
        assert _mp.keep_lbfgs_pair(scale * s, scale * y), scale
    for cos in (-0.5, 0.0, 1e-9):
        assert not _mp.keep_lbfgs_pair(*_pair(3.4e-6, 1.0e-5, cos)), cos
    # Nearly orthogonal at unit size: the old floor kept it (s.y = 1e-9).
    assert not _mp.keep_lbfgs_pair(*_pair(1.0, 1.0, 1e-9))
    assert not _mp.keep_lbfgs_pair(jnp.zeros(2), jnp.zeros(2))


def test_the_pair_rule_reads_the_real_part_for_complex_parameters():
    """For complex parameters s.y is Re(s^H y), as in the dense loops' rho.

    Re(s^H y) is the inner product of the real and imaginary parts.  The
    first pair has s^H y = 2j: |s^H y| = |s| |y|, but the real vectors are
    orthogonal, so the pair is dropped.
    """
    s = jnp.array([1.0 + 1.0j, 0.0])
    assert not _mp.keep_lbfgs_pair(s, jnp.array([-1.0 + 1.0j, 0.0]))
    assert _mp.keep_lbfgs_pair(s, jnp.array([1.0 + 0.5j, 0.0]))
    assert not _mp.keep_lbfgs_pair(s, jnp.array([-1.0 - 0.5j, 0.0]))


def test_the_charged_c4v_loop_uses_the_same_rule():
    """One implementation: the charged loop's ``_keep_lbfgs_pair`` is this rule."""
    import tenax.algorithms.ipeps_optimize_c4v_charged as charged

    assert charged._keep_lbfgs_pair is _mp.keep_lbfgs_pair


def _rand(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((2, 2, 2, 2, 2)) + 1j * rng.standard_normal((2, 2, 2, 2, 2))
    return jnp.asarray(a / np.linalg.norm(a))


def _run(loop):
    """Run NUM_STEPS steps of one dense metric L-BFGS loop, D=2, chi=4."""
    gate, A0, extra = heisenberg_gate(), None, {}
    if loop == "1x1":
        A0 = _rand()  # complex data: the loop's s.y is Re(s^H y)
    elif loop == "1x1_c4v":
        gate, extra = sublattice_rotate_gate(gate), {"gs_c4v": True}
    elif loop == "2site":
        extra = {"unit_cell": "2site"}
    else:
        extra = {"unit_cell": checkerboard()}
    cfg = iPEPSConfig(
        max_bond_dim=2,
        # chi=4 does not always reach conv_tol, and then the adjoint solve can
        # fail too: residual 2.1e-1 at step 2 of the 1x1 run (2026-12-04).
        # The #1004 ceiling would refuse that gradient and skip a step; the
        # spies, not the gradient, are tested here, so the ceiling is off.
        ctm=CTMConfig(
            chi=4,
            max_iter=300,
            min_iter=1,
            conv_tol=1e-8,
            on_unconverged="warn",
            adjoint_residual_ceiling=None,
        ),
        gs_num_steps=NUM_STEPS,
        gs_optimizer="lbfgs",
        gs_metric_precond=True,
        gs_line_search_method="hager_zhang",
        su_init=False,
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-12,  # run every step
        **extra,
    )
    optimize_gs_ad(gate, A0, cfg)


# chi=4 does not always reach conv_tol; the spies, not convergence, are tested.
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("loop", LOOPS)
def test_the_loop_stores_the_pairs_that_the_rule_keeps(monkeypatch, loop):
    """The loop drops the pair that the rule drops and stores the one it keeps.

    The rule is scripted: it drops the first pair and keeps the second.  A
    spy on the two-loop recursion reads the history at each step.  The first
    pairs have s.y = 1e-2 to 0.5, far above the old floor s.y > 1e-10, so a
    loop that applied the floor would store the first pair.
    """
    asked, seen = [], []
    real_two_loop = _mp.lbfgs_two_loop

    def rule(s, y):
        asked.append((s, y))
        return len(asked) == 2

    def two_loop(g, history, h0):
        seen.append(list(history))
        return real_two_loop(g, history, h0)

    monkeypatch.setattr(_mp, "keep_lbfgs_pair", rule)
    monkeypatch.setattr(_mp, "lbfgs_two_loop", two_loop)
    _run(loop)
    # The regime: every step went through the two-loop, and each later step
    # formed a pair and asked the rule.
    assert len(seen) == NUM_STEPS, len(seen)
    assert len(asked) == NUM_STEPS - 1, f"the loop asked the rule {len(asked)} times"
    assert seen[0] == [] and seen[1] == [], "the dropped pair entered the history"
    assert len(seen[2]) == 1, len(seen[2])
    s, y, rho = seen[2][0]
    np.testing.assert_array_equal(s, asked[1][0])
    np.testing.assert_array_equal(y, asked[1][1])
    assert rho == pytest.approx(1.0 / float(jnp.real(jnp.vdot(s, y))))
