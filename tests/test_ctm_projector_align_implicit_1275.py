# ruff: noqa: F811  (the shared fixture is imported and requested by name)
"""The #1136 alignment ``V`` carries its implicit derivative (#1275).

``align_direction`` rotates each bond family a direction creates by the
orthogonal ``V`` that fits the new tensors onto the sweep input.  ``V``
depends on both, so the aligned output is a function of the new tensors *and*
of the reference.  Before #1275 the backward held ``V`` constant; these tests
check the implicit derivative against central differences of the full
alignment (``V`` recomputed at each point), and that holding ``V`` constant
fails the same check.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from test_ctm_projector_align_1136 import (  # noqa: E402
    NB,
    _gauged,
    dense_2site,  # noqa: F401  (fixture)
)

import tenax.algorithms._ctm_projector_align as pa  # noqa: E402
from tenax.algorithms._ctm_projector_align import (  # noqa: E402
    _DIRECTION_LABELS,
    SWEEP_ORDER,
    align_direction,
)
from tenax.algorithms.ad_utils import (  # noqa: E402
    _BOND_CHI_LEGS,
    _BOND_LABEL_FIELD,
    _bond_blocks,
    _bond_rebuild,
)

FIELDS = tuple(_BOND_CHI_LEGS)
H = 1e-5


def _keys(envs, direction):
    """The (coord, field) of every tensor ``direction``'s moves touch."""
    fields = {_BOND_LABEL_FIELD[lab] for lab in _DIRECTION_LABELS[direction]}
    return [(c, f) for c in sorted(envs) for f in FIELDS if f in fields]


def _with(envs, keys, arrays):
    out = dict(envs)
    for (c, f), a in zip(keys, arrays):
        t = getattr(out[c], f)
        out[c] = out[c]._replace(**{f: _bond_rebuild(t, [a])})
    return out


def _dense(envs, keys):
    return [_bond_blocks(getattr(envs[c], f))[0][1] for c, f in keys]


def _setup(dense_2site, direction):
    """A non-gauge input: a known family gauge of the reference, plus noise."""
    _sites, ref = dense_2site
    rng = np.random.default_rng(1275 + SWEEP_ORDER.index(direction))
    new = _gauged(ref, direction, rng)
    keys = _keys(ref, direction)
    xn = [a + 3e-2 * jnp.asarray(rng.normal(size=a.shape)) for a in _dense(new, keys)]
    xo = _dense(ref, keys)
    return ref, new, keys, xn, xo, rng


def _aligned(ref, new, keys, direction):
    def f(xn, xo):
        out = align_direction(_with(new, keys, xn), _with(ref, keys, xo), NB, direction)
        return jnp.concatenate([a.ravel() for a in _dense(out, keys)])

    return f


def _tangent(u, y, keys, xn):
    """``u`` with each output tensor's own direction removed.

    The move's phase rule divides by a ``stop_gradient`` norm (#362), so the
    backward drops the radial part of each tensor's derivative by design; a
    cotangent orthogonal to every output tensor sees only the part the
    backward keeps.
    """
    out, k = [], 0
    for a in xn:
        n = a.size
        yt, ut = y[k : k + n], u[k : k + n]
        out.append(ut - yt * jnp.sum(yt * ut) / jnp.sum(yt * yt))
        k += n
    return jnp.concatenate(out)


def _check(dense_2site, direction):
    """``u . J v`` from ``vjp`` against FD, for a step in the new tensors and
    one in the reference.  Returns (max relative error, FD scale)."""
    ref, new, keys, xn, xo, rng = _setup(dense_2site, direction)
    f = _aligned(ref, new, keys, direction)
    y, vjp = jax.vjp(f, xn, xo)
    u = _tangent(jnp.asarray(rng.normal(size=y.shape)), y, keys, xn)
    gn, go = vjp(u)
    errs, scale = [], 0.0
    for which in ("new", "ref"):
        dv = [jnp.asarray(rng.normal(size=a.shape)) for a in xn]
        if which == "new":
            yp = f([a + H * b for a, b in zip(xn, dv)], xo)
            ym = f([a - H * b for a, b in zip(xn, dv)], xo)
            ad = sum(jnp.sum(g * b) for g, b in zip(gn, dv))
        else:
            yp = f(xn, [a + H * b for a, b in zip(xo, dv)])
            ym = f(xn, [a - H * b for a, b in zip(xo, dv)])
            ad = sum(jnp.sum(g * b) for g, b in zip(go, dv))
        fd = jnp.sum(u * (yp - ym)) / (2 * H)
        scale = max(scale, float(abs(fd)))
        errs.append(float(abs(ad - fd)) / max(float(abs(fd)), 1e-30))
    return max(errs), scale


@pytest.mark.parametrize("direction", SWEEP_ORDER)
def test_the_aligned_output_differentiates_v(direction, dense_2site):
    """vjp of the alignment equals FD of the alignment, ``V`` recomputed."""
    err, scale = _check(dense_2site, direction)
    assert scale > 1e-3  # the check is not vacuous
    assert err < 1e-6, err


@pytest.mark.parametrize("direction", SWEEP_ORDER)
def test_a_constant_v_fails_the_same_check(direction, dense_2site, monkeypatch):
    """The pre-#1275 backward (``V`` as a constant) is not the derivative."""

    def frozen(solve, _overlaps, _sectors, _seen, xs, rs, stage1=None):
        Vs = solve(jax.lax.stop_gradient(xs), jax.lax.stop_gradient(rs))
        return [jax.lax.stop_gradient(V) for V in Vs]

    monkeypatch.setattr(pa, "_implicit_aligned_Vs", frozen)
    err, _scale = _check(dense_2site, direction)
    assert err > 1e-2, err


def test_a_non_stationary_v_is_differentiated_as_a_constant(dense_2site, monkeypatch):
    """With the refinement cut off, ``V`` is the Stage 1 start, which does
    not solve the stationarity condition: the guard drops the implicit term
    and the backward equals the constant-``V`` one."""
    monkeypatch.setattr(pa, "_REFINE_MAX_ROUNDS", 0)
    # "left" has no final corner: Stage 1 starts from intermediate corners.
    ref, new, keys, xn, xo, rng = _setup(dense_2site, "left")
    f = _aligned(ref, new, keys, "left")
    y, vjp = jax.vjp(f, xn, xo)
    u = jnp.asarray(rng.normal(size=y.shape))
    g_guard = vjp(u)

    def frozen(solve, _overlaps, _sectors, _seen, xs, rs, stage1=None):
        Vs = solve(jax.lax.stop_gradient(xs), jax.lax.stop_gradient(rs))
        return [jax.lax.stop_gradient(V) for V in Vs]

    monkeypatch.setattr(pa, "_implicit_aligned_Vs", frozen)
    _y, vjp_c = jax.vjp(f, xn, xo)
    g_const = vjp_c(u)
    for a, b in zip(jax.tree.leaves(g_guard), jax.tree.leaves(g_const)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-12)


def test_the_backward_traces_under_jit(dense_2site):
    """The sweep runs the alignment inside ``jit`` and ``lax.cond``: the
    backward must not branch on a traced value."""
    ref, new, keys, xn, xo, rng = _setup(dense_2site, "top")
    f = _aligned(ref, new, keys, "top")
    y, vjp = jax.vjp(f, xn, xo)
    u = _tangent(jnp.asarray(rng.normal(size=y.shape)), y, keys, xn)
    eager = vjp(u)
    jitted = jax.jit(lambda c: vjp(c))(u)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-12)
