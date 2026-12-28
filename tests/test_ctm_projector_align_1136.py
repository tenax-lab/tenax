"""Projector alignment of the 2x2 CTM sweep (#1136): the mechanism.

The sweep's alignment (``_ctm_projector_align.align_direction``) rotates the
bonds each direction created back onto the sweep's input, so that a state
with exactly degenerate corner values has an element-wise fixed point.
These tests feed it a known gauge and check what it must and must not use;
the degenerate end-to-end case is in
``test_ctm_projector_align_degenerate_1136.py``.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import tenax.algorithms._ctm_projector_align as pa  # noqa: E402
from tenax.algorithms._ctm_projector_align import (  # noqa: E402
    _DIRECTION_LABELS,
    _FINAL_FIELDS,
    SWEEP_ORDER,
    align_direction,
    aligns,
    has_exact_pair,
)
from tenax.algorithms._ctm_python_loop import _make_jit_ctm_step  # noqa: E402
from tenax.algorithms._ctm_tensor_convergence import (  # noqa: E402
    CHECKERBOARD_NEIGHBORS,
)
from tenax.algorithms._ctm_tensor_energy import (  # noqa: E402
    _rdm1x2_tensor_2site,
    _rdm2x1_tensor_2site,
)
from tenax.algorithms._ctm_tensor_init import initialize_ctm_tensor_env  # noqa: E402
from tenax.algorithms._ctm_tensor_moves import (  # noqa: E402
    _phase_fix_normalize_tensor,
)
from tenax.algorithms.ad_utils import (  # noqa: E402
    _BOND_CHI_LEGS,
    _BOND_LABEL_FIELD,
    _BOND_OUT_LABELS,
    _bond_blocks,
    _bond_gauge_families,
    _bond_rebuild,
    _bond_ref_blocks,
    _index_by_label,
)
from tenax.algorithms.fermionic_ipeps import (  # noqa: E402
    FPEPSConfig,
    _initialize_fpeps,
)
from tenax.algorithms.ipeps_optimize import _wrap_as_dense_tensor  # noqa: E402

CHI = 6
NB = CHECKERBOARD_NEIGHBORS


def _sweep(sites, envs, n, align=False):
    step = _make_jit_ctm_step(NB, "2x2")
    for _ in range(n):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            envs, _e, _s = step(
                sites,
                envs,
                chi=CHI,
                projector_method="svd",
                renormalize=False,
                projector_backward="lorentzian",
                align_projectors=align,
            )
    return envs


def _anchored(envs):
    """Every tensor under the move's own phase rule (as a step returns it)."""
    return {
        c: e._replace(
            **{f: _phase_fix_normalize_tensor(getattr(e, f)) for f in _BOND_CHI_LEGS}
        )
        for c, e in envs.items()
    }


@pytest.fixture(scope="module")
def dense_2site():
    keys = jax.random.split(jax.random.PRNGKey(1136), 2)
    sites = {}
    for c, k in zip(((0, 0), (1, 0)), keys):
        A = jax.random.normal(k, (2, 2, 2, 2, 2))
        sites[c] = _wrap_as_dense_tensor(A / jnp.linalg.norm(A))
    envs = {c: initialize_ctm_tensor_env(A, CHI) for c, A in sites.items()}
    return sites, _anchored(_sweep(sites, envs, 12))


@pytest.fixture(scope="module")
def ferm_2site():
    cfg = FPEPSConfig(D=2, t=1.0, V=1.0, dt=0.05)
    sites = {
        (0, 0): _initialize_fpeps(cfg, jax.random.PRNGKey(3)),
        (1, 0): _initialize_fpeps(cfg, jax.random.PRNGKey(4)),
    }
    envs = {c: initialize_ctm_tensor_env(A, CHI) for c, A in sites.items()}
    return sites, _anchored(_sweep(sites, envs, 12))


def _sector_unitary(t, label, rng, complex_=False):
    """A random unitary on ``label``'s chi leg, block-diagonal by charge."""
    idx = _index_by_label(t, label)
    q = getattr(idx, "charges", None)
    q = np.zeros(idx.dim, np.int64) if q is None else np.asarray(q)
    V = np.zeros((idx.dim, idx.dim), dtype=complex if complex_ else float)
    for qv in np.unique(q):
        sel = np.where(q == qv)[0]
        n = len(sel)
        X = rng.normal(size=(n, n))
        if complex_:
            X = X + 1j * rng.normal(size=(n, n))
        V[np.ix_(sel, sel)] = np.linalg.qr(X)[0]
    return V


def _gauged(envs, direction, rng, fields=None, signs=True, complex_=False):
    """``envs`` with a random family gauge on ``direction``'s bonds.

    Out-legs get ``V``, in-legs ``conj(V)`` (an exact gauge), then each
    touched tensor gets a random sign and the move's phase rule, as the step
    output does.  ``fields`` limits which tensors are touched.
    """
    families = [
        fam
        for fam in _bond_gauge_families(tuple(envs), NB)
        if all(lab in _DIRECTION_LABELS[direction] for _c, lab in fam)
    ]
    leg_V = {}
    for fam in families:
        c0, lab0 = fam[0]
        V = _sector_unitary(
            getattr(envs[c0], _BOND_LABEL_FIELD[lab0]), lab0, rng, complex_
        )
        for c, lab in fam:
            leg_V[(c, lab)] = V if lab in _BOND_OUT_LABELS else V.conj()
    out = {}
    for c, e in envs.items():
        upd = {}
        for f, legs in _BOND_CHI_LEGS.items():
            if not any((c, lab) in leg_V for lab in legs):
                continue
            if fields is not None and f not in fields:
                continue
            t = getattr(e, f)
            labs = tuple(i.label for i in t.indices)
            if not signs:
                sign = 1.0
            elif complex_:
                sign = np.exp(2j * np.pi * rng.uniform())
            else:
                sign = rng.choice([-1.0, 1.0])
            new = []
            for _bk, blk, pos in _bond_blocks(t):
                g = blk
                for lab in legs:
                    if (c, lab) in leg_V:
                        ax = labs.index(lab)
                        M = jnp.asarray(leg_V[(c, lab)][np.ix_(pos[ax], pos[ax])])
                        g = jnp.moveaxis(jnp.tensordot(g, M, axes=([ax], [0])), -1, ax)
                new.append(g * sign)
            upd[f] = _phase_fix_normalize_tensor(_bond_rebuild(t, new))
        out[c] = e._replace(**upd)
    return out


def _diff(x, r, fields):
    """Max element difference over ``fields``, block by block."""
    out = 0.0
    for c in x:
        for f in fields:
            t = getattr(x[c], f)
            refs = _bond_ref_blocks(t, getattr(r[c], f))
            for bk, blk, _pos in _bond_blocks(t):
                out = max(out, float(jnp.max(jnp.abs(blk - refs[bk]))))
    return out


def test_aligns_only_the_bond_phase_2x2_loop():
    assert aligns("bond_phase", "2x2")
    for gauge, recipe in (("phase", "2x2"), (None, "2x2"), ("bond_phase", "1x1")):
        assert not aligns(gauge, recipe)


def test_final_fields_follow_the_sweep_order():
    """A corner is final after its second move; edges after their only one."""
    seen = {}
    for direction in SWEEP_ORDER:
        for lab in _DIRECTION_LABELS[direction]:
            seen.setdefault(_BOND_LABEL_FIELD[lab], []).append(direction)
    for direction in SWEEP_ORDER:
        expected = {f for f, ds in seen.items() if ds[-1] == direction}
        assert _FINAL_FIELDS[direction] == expected


@pytest.mark.parametrize("direction", SWEEP_ORDER)
@pytest.mark.parametrize("which", ["dense", "fermionic"])
def test_a_family_gauge_with_tensor_signs_is_undone(
    direction, which, dense_2site, ferm_2site
):
    """A known family gauge plus one sign per tensor (what the step returns
    on degenerate corners) is recovered element by element."""
    _sites, ref = dense_2site if which == "dense" else ferm_2site
    rng = np.random.default_rng(SWEEP_ORDER.index(direction))
    new = _gauged(ref, direction, rng)
    fields = {_BOND_LABEL_FIELD[lab] for lab in _DIRECTION_LABELS[direction]}
    assert _diff(new, ref, fields) > 1e-2  # the gauge is not trivial
    assert _diff(align_direction(new, ref, NB, direction), ref, fields) < 1e-12


@pytest.mark.parametrize("direction", SWEEP_ORDER)
def test_a_complex_gauge_with_tensor_phases_is_undone(direction, dense_2site):
    """Complex ``V`` (``V`` on out-legs, ``conj(V)`` on in-legs) and one unit
    phase per tensor: the in-leg conjugation must match."""
    _sites, ref = dense_2site
    rng = np.random.default_rng(100 + SWEEP_ORDER.index(direction))
    new = _gauged(ref, direction, rng, complex_=True)
    fields = {_BOND_LABEL_FIELD[lab] for lab in _DIRECTION_LABELS[direction]}
    assert _diff(new, ref, fields) > 1e-2
    assert _diff(align_direction(new, ref, NB, direction), ref, fields) < 1e-12


@pytest.mark.parametrize("direction", ["top", "right", "bottom"])
def test_a_family_is_pinned_by_its_final_corner_alone(direction, dense_2site):
    """A corner the sweep moves again later is an intermediate: it differs
    from the input by more than a gauge.  Corrupting those corners must not
    move the final tensors' alignment."""
    _sites, ref = dense_2site
    rng = np.random.default_rng(7)
    new = _gauged(ref, direction, rng)
    touched = {_BOND_LABEL_FIELD[lab] for lab in _DIRECTION_LABELS[direction]}
    for f in sorted(touched - _FINAL_FIELDS[direction]):
        assert f.startswith("C")
        new = {
            c: e._replace(**{f: _noisy(getattr(e, f), rng, 0.3)})
            for c, e in new.items()
        }
    out = align_direction(new, ref, NB, direction)
    assert _diff(out, ref, _FINAL_FIELDS[direction]) < 1e-12


@pytest.mark.parametrize("seed", [7, 8])
@pytest.mark.parametrize("direction", ["top", "right", "bottom"])
def test_the_start_alone_aligns_the_final_corners(
    direction, seed, dense_2site, monkeypatch
):
    """With no refinement rounds, the start must already be exact on the
    final corners: it takes their overlaps only (not the corrupted
    intermediates) and turns each corner to a common phase before the sum
    (one sign per tensor would otherwise cancel corners of one family)."""
    monkeypatch.setattr(pa, "_REFINE_MAX_ROUNDS", 0)
    _sites, ref = dense_2site
    rng = np.random.default_rng(seed)
    new = _gauged(ref, direction, rng)
    touched = {_BOND_LABEL_FIELD[lab] for lab in _DIRECTION_LABELS[direction]}
    for f in sorted(touched - _FINAL_FIELDS[direction]):
        new = {
            c: e._replace(**{f: _noisy(getattr(e, f), rng, 0.3)})
            for c, e in new.items()
        }
    corners = {f for f in _FINAL_FIELDS[direction] if f.startswith("C")}
    assert corners
    jax.clear_caches()
    out = align_direction(new, ref, NB, direction)
    assert _diff(out, ref, corners) < 1e-12


def _noisy(t, rng, scale):
    blocks = [
        blk + scale * jnp.asarray(rng.normal(size=blk.shape))
        for _bk, blk, _pos in _bond_blocks(t)
    ]
    return _bond_rebuild(t, blocks)


def test_the_first_direction_is_refined_on_its_edges(dense_2site):
    """ "left" has no final corner: its start comes from the intermediate
    corners, so corrupting them must be repaired by the refinement on T4."""
    _sites, ref = dense_2site
    rng = np.random.default_rng(11)
    new = _gauged(ref, "left", rng)
    new = {
        c: e._replace(C1=_noisy(e.C1, rng, 1e-2), C4=_noisy(e.C4, rng, 1e-2))
        for c, e in new.items()
    }
    out = align_direction(new, ref, NB, "left")
    assert _diff(out, ref, {"T4"}) < 1e-12


def test_a_chi_change_returns_the_input_unchanged(dense_2site):
    sites, ref = dense_2site
    other = {c: initialize_ctm_tensor_env(A, CHI - 2) for c, A in sites.items()}
    new = _gauged(ref, "top", np.random.default_rng(0))
    assert align_direction(new, other, NB, "top") is new


def test_the_aligned_sweep_is_a_gauge_of_the_plain_one(dense_2site):
    """Same energy content: every 2-site RDM of one aligned sweep equals the
    plain sweep's from the same input."""
    sites, ref = dense_2site
    plain = _sweep(sites, ref, 1)
    aligned = _sweep(sites, ref, 1, align=True)
    for fn in (_rdm2x1_tensor_2site, _rdm1x2_tensor_2site):
        for x, y in (((0, 0), (1, 0)), ((1, 0), (0, 0))):
            rp = np.asarray(fn(sites[x], sites[y], plain[x], plain[y]))
            ra = np.asarray(fn(sites[x], sites[y], aligned[x], aligned[y]))
            assert (
                np.max(
                    np.abs(
                        ra / np.trace(ra.reshape(4, 4))
                        - rp / np.trace(rp.reshape(4, 4))
                    )
                )
                < 1e-12
            )


def _max_abs_diff(x, r):
    return max(
        float(jnp.max(jnp.abs(getattr(x[c], f).todense() - getattr(r[c], f).todense())))
        for c in x
        for f in _BOND_CHI_LEGS
    )


@pytest.mark.parametrize("fixture", ["dense_2site", "ferm_2site"])
def test_a_sweep_without_pairs_is_the_plain_one(fixture, request):
    """No exact corner pair (dense) or a symmetric env: the flag must not
    move one element.  On a fermionic SU state the aligned sweep did not
    converge (0.24 element-wise, plain 1.5e-13)."""
    sites, ref = request.getfixturevalue(fixture)
    if fixture == "dense_2site":
        assert not bool(has_exact_pair(ref))  # regime: no pair
    plain = _sweep(sites, ref, 2)
    aligned = _sweep(sites, ref, 2, align=True)
    assert _max_abs_diff(aligned, plain) == 0.0


def test_a_pair_in_the_rank_deficient_tail_is_not_a_pair(dense_2site):
    """Corner values of 1e-16 are round-off: equal ones there are no
    degenerate block, and must not switch the alignment on."""
    _sites, ref = dense_2site
    chi = ref[(0, 0)].C1.indices[0].dim

    def corner(svals):
        s = np.zeros(chi)
        s[: len(svals)] = svals
        q = np.linalg.qr(np.random.default_rng(0).normal(size=(chi, chi)))[0]
        return (q * s) @ q.T

    def env_with(m):
        e = ref[(0, 0)]
        return {(0, 0): e._replace(C1=e.C1.__class__(jnp.asarray(m), e.C1.indices))}

    tail = [1.0, 0.5, 0.25] + [1e-16] * (chi - 3)
    assert not bool(has_exact_pair(env_with(corner(tail))))
    pair = [1.0, 0.5, 0.5] + [0.0] * (chi - 3)
    assert bool(has_exact_pair(env_with(corner(pair))))


def test_a_symmetric_env_is_never_aligned(ferm_2site, monkeypatch):
    """Even with a pair, a ``SymmetricTensor`` env runs the plain sweep: the
    first direction's start fails there (see ``_PAIR_GAP``)."""
    import tenax.algorithms._ctm_tensor_convergence as cv

    monkeypatch.setattr(cv, "has_exact_pair", lambda envs, gap=None: jnp.asarray(True))
    jax.clear_caches()
    sites, ref = ferm_2site
    step = _make_jit_ctm_step(NB, "2x2")
    kw = dict(
        chi=CHI,
        projector_method="svd",
        renormalize=False,
        projector_backward="lorentzian",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain, _e, _s = step(sites, ref, align_projectors=False, **kw)
        aligned, _e, _s = step(sites, ref, align_projectors=True, **kw)
    assert _max_abs_diff(aligned, plain) == 0.0
