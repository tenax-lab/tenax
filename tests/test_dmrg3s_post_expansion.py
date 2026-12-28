"""DMRG3S: McCulloch post-expansion and the block-sparse symmetric path (#1297).

``hybrid_mixing=True`` (the default) scaled the expansion by the truncation
error of an SVD of the site alone, which has only ``chi_r`` columns and so
never truncates: the scale was always 0 and the bond never grew.  It is now
McCulloch post-expansion on both paths.  The symmetric path also ignored
``hybrid_mixing``, ``expansion_num_extra`` and ``svd_trunc_err``, kept zero
singular values (a first bond of 12 at d=2) and made the site, the expansion
tensor and the neighbor dense.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tenax.algorithms import dmrg3s
from tenax.algorithms.auto_mpo import build_auto_mpo
from tenax.algorithms.dmrg import (
    DMRGConfig,
    _build_left_environments_list,
    _build_right_environments_list,
    _dense_ops,
    _symmetric_ops,
    dmrg,
)
from tenax.core.mps import FiniteMPS
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import SymmetricTensor

L = 8
CHI = 16  # holds the L=8 chain exactly


def _heisenberg_terms(n):
    terms = []
    for i in range(n - 1):
        terms.append((1.0, "Sz", i, "Sz", i + 1))
        terms.append((0.5, "Sp", i, "Sm", i + 1))
        terms.append((0.5, "Sm", i, "Sp", i + 1))
    return terms


def _exact(mpo, n):
    W = [np.asarray(mpo.get_tensor(i).todense()) for i in range(n)]
    H = W[0]
    for w in W[1:]:
        b, P, X, _ = H.shape
        H = np.einsum("bPXe,epxf->bPpXxf", H, w).reshape(
            b, P * w.shape[1], X * w.shape[2], w.shape[3]
        )
    return float(np.linalg.eigvalsh(H[0, :, :, 0])[0])


def _start(symmetric, chi0=2, seed=1):
    kw = (
        dict(symmetric=True, symmetry=U1Symmetry(), target_charge=0)
        if symmetric
        else {}
    )
    return FiniteMPS.random(L, d=2, chi=chi0, key=jax.random.PRNGKey(seed), **kw)


def _bonds(mps):
    return [mps.get_tensor(i).todense().shape[-1] for i in range(L - 1)]


def _physical_caps():
    return [min(2 ** (i + 1), 2 ** (L - i - 1), CHI) for i in range(L - 1)]


def _run(symmetric, hybrid, sweeps=8, **extra):
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    cfg = DMRGConfig(
        max_bond_dim=CHI,
        num_sweeps=sweeps,
        two_site=False,
        subspace_expansion=True,
        hybrid_mixing=hybrid,
        convergence_tol=0.0,
        accelerator="off",
        **extra,
    )
    return mpo, dmrg(mpo, _start(symmetric), cfg)


# ----------------------------------------------------------------------- #
# End to end: from a chi=2 start the expansion must grow the bonds and    #
# reach the ground state, with every bond inside its physical limit.      #
# ----------------------------------------------------------------------- #


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
@pytest.mark.parametrize("hybrid", [True, False], ids=["post", "alpha"])
def test_expansion_grows_the_bond_and_reaches_the_ground_state(symmetric, hybrid):
    mpo, r = _run(symmetric, hybrid)
    assert r.energy == pytest.approx(_exact(mpo, L), abs=5e-6)
    bonds = _bonds(r.mps)
    assert max(bonds) > 2  # it grew from chi=2
    assert all(b <= c for b, c in zip(bonds, _physical_caps())), bonds


def test_symmetric_post_expansion_on_the_jax_path():
    mpo, r = _run(True, True, numpy_blockwise=False)
    assert r.energy == pytest.approx(_exact(mpo, L), abs=5e-6)


@pytest.mark.parametrize("hybrid", [True, False], ids=["post", "alpha"])
def test_symmetric_path_honours_svd_trunc_err(hybrid):
    _, tight = _run(True, hybrid)
    _, loose = _run(True, hybrid, svd_trunc_err=1e-2)
    assert sum(_bonds(loose.mps)) < sum(_bonds(tight.mps))


# ----------------------------------------------------------------------- #
# One step: the expansion keeps the two-site state and stays block-sparse #
# ----------------------------------------------------------------------- #


def _step_inputs(direction, symmetric=True, chi0=4):
    """An unconverged mid-chain site with its env, MPO and neighbor."""
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    mps = _start(symmetric, chi0=chi0, seed=7).right_canonicalize()
    ts = [mps.get_tensor(i) for i in range(L)]
    ws = [mpo.get_tensor(i) for i in range(L)]
    ops = (
        _symmetric_ops(DMRGConfig(numpy_blockwise=False)) if symmetric else _dense_ops()
    )
    i = 3
    if direction == "left_to_right":
        env = _build_left_environments_list(ts, ws, L, ops)[i]
        return ts[i], ts[i + 1], env, ws[i]
    env = _build_right_environments_list(ts, ws, L, ops)[i + 1]
    return ts[i], ts[i - 1], env, ws[i]


def _two_site(a, b, direction):
    a, b = np.asarray(a.todense()), np.asarray(b.todense())
    if direction == "left_to_right":
        return np.tensordot(a, b, axes=([2], [0]))
    return np.tensordot(b, a, axes=([2], [0]))


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
@pytest.mark.parametrize(
    "fn", ["post", "alpha"], ids=["post_expand_symmetric", "expand_and_truncate"]
)
def test_symmetric_step_keeps_the_state(direction, fn):
    """Without truncation the expansion is a change of basis on the bond."""
    site, neigh, env, mpo = _step_inputs(direction)
    if fn == "post":
        new_site, new_neigh = dmrg3s.post_expand_symmetric(
            site, neigh, env, mpo, max_bond_dim=64, direction=direction, num_extra=3
        )
    else:
        new_site, new_neigh = dmrg3s.expand_and_truncate_symmetric(
            site, neigh, env, mpo, alpha=1e-2, max_bond_dim=64, direction=direction
        )
    assert isinstance(new_site, SymmetricTensor)
    np.testing.assert_allclose(
        _two_site(new_site, new_neigh, direction),
        _two_site(site, neigh, direction),
        atol=1e-12,
    )
    # The new site is an isometry on the expanded bond.
    A = np.asarray(new_site.todense())
    if direction == "left_to_right":
        G = np.einsum("lpb,lpc->bc", A.conj(), A)
    else:
        G = np.einsum("bpr,cpr->bc", A.conj(), A)
    np.testing.assert_allclose(G, np.eye(G.shape[0]), atol=1e-12)
    # The expansion added states, so the step did something.
    if fn == "post":
        bond = 2 if direction == "left_to_right" else 0
        assert new_site.indices[bond].dim > site.indices[bond].dim


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
def test_dense_post_expansion_keeps_the_state(direction):
    site, neigh, env, mpo = _step_inputs(direction, symmetric=False)
    s, n = np.asarray(site.todense()), np.asarray(neigh.todense())
    new_s, new_n = dmrg3s.post_expand_dense(
        s, n, env, mpo, max_bond_dim=64, direction=direction, num_extra=3
    )
    if direction == "left_to_right":
        before = np.tensordot(s, n, axes=([2], [0]))
        after = np.tensordot(np.asarray(new_s), np.asarray(new_n), axes=([2], [0]))
        assert new_s.shape[2] > s.shape[2]
    else:
        before = np.tensordot(n, s, axes=([2], [0]))
        after = np.tensordot(np.asarray(new_n), np.asarray(new_s), axes=([2], [0]))
        assert new_s.shape[0] > s.shape[0]
    np.testing.assert_allclose(after, before, atol=1e-12)


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
@pytest.mark.parametrize("fn", ["post", "alpha"])
def test_symmetric_step_never_makes_a_tensor_dense(direction, fn, monkeypatch):
    site, neigh, env, mpo = _step_inputs(direction)

    def _refuse(self):
        raise AssertionError("todense() on the symmetric DMRG3S path")

    monkeypatch.setattr(SymmetricTensor, "todense", _refuse)
    if fn == "post":
        dmrg3s.post_expand_symmetric(
            site, neigh, env, mpo, max_bond_dim=64, direction=direction
        )
    else:
        dmrg3s.expand_and_truncate_symmetric(
            site, neigh, env, mpo, alpha=1e-2, max_bond_dim=64, direction=direction
        )


def test_post_expansion_adds_new_states_when_it_cuts_the_bond():
    """A bond cut back below the site's rank still gets new directions.

    A bond holds chi + Delta after an expansion, and the next SVD across it
    cuts it to chi.  The Delta new states must come from outside the site's
    whole range: projecting the expansion off only the kept states would pick
    the site's own dropped states, and nothing new would be added.
    """
    site, neigh, env, mpo = _step_inputs("left_to_right", chi0=8)
    chi = site.indices[2].dim
    M = np.asarray(site.todense()).reshape(-1, chi)
    # Regime: the bond is full, and its space has room beyond it.
    assert chi >= 4 and np.linalg.matrix_rank(M) == chi < M.shape[0]
    new_site, _ = dmrg3s.post_expand_symmetric(
        site,
        neigh,
        env,
        mpo,
        max_bond_dim=chi - 2,
        direction="left_to_right",
        num_extra=2,
    )
    assert new_site.indices[2].dim == chi  # chi - 2 kept, 2 new
    A = np.asarray(new_site.todense()).reshape(M.shape[0], -1)
    Q, _ = np.linalg.qr(M)
    outside = A - Q @ (Q.conj().T @ A)  # part of the new bond outside range(M)
    np.testing.assert_allclose(np.linalg.norm(outside), np.sqrt(2.0), atol=1e-10)


def test_dense_post_expansion_adds_new_states_when_it_cuts_the_bond():
    site, neigh, env, mpo = _step_inputs("left_to_right", symmetric=False, chi0=8)
    s, n = np.asarray(site.todense()), np.asarray(neigh.todense())
    chi = s.shape[2]
    M = s.reshape(-1, chi)
    assert chi >= 4 and np.linalg.matrix_rank(M) == chi < M.shape[0]
    new_s, _ = dmrg3s.post_expand_dense(
        s, n, env, mpo, max_bond_dim=chi - 2, direction="left_to_right", num_extra=2
    )
    assert new_s.shape[2] == chi  # chi - 2 kept, 2 new
    A = np.asarray(new_s).reshape(M.shape[0], -1)
    Q, _ = np.linalg.qr(M)
    # A = [U_k | new]: the two added columns lie wholly outside range(M).
    added = A[:, chi - 2 :]
    np.testing.assert_allclose(Q.conj().T @ added, 0.0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(added, axis=0), 1.0, atol=1e-10)


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_num_extra_sets_the_states_added_per_step(symmetric, direction):
    site, neigh, env, mpo = _step_inputs(direction, symmetric=symmetric, chi0=8)
    bond = 2 if direction == "left_to_right" else 0

    def added(n):
        if symmetric:
            new, _ = dmrg3s.post_expand_symmetric(
                site, neigh, env, mpo, max_bond_dim=64, direction=direction, num_extra=n
            )
            return new.indices[bond].dim - site.indices[bond].dim
        new, _ = dmrg3s.post_expand_dense(
            np.asarray(site.todense()),
            np.asarray(neigh.todense()),
            env,
            mpo,
            max_bond_dim=64,
            direction=direction,
            num_extra=n,
        )
        return new.shape[bond] - site.indices[bond].dim

    assert (added(1), added(4)) == (1, 4)


def test_default_num_extra():
    assert dmrg3s.default_num_extra(16, 0) == 1
    assert dmrg3s.default_num_extra(64, 0) == 6
    assert dmrg3s.default_num_extra(8, 5) == 5


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_post_expansion_adds_no_state_the_neighbor_cannot_carry(symmetric):
    """At site 1 (R->L) the neighbor is site 0, whose far side is d = 2."""
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    mps = _start(symmetric, chi0=8, seed=7).right_canonicalize()
    ts = [mps.get_tensor(i) for i in range(L)]
    ws = [mpo.get_tensor(i) for i in range(L)]
    ops = (
        _symmetric_ops(DMRGConfig(numpy_blockwise=False)) if symmetric else _dense_ops()
    )
    env = _build_right_environments_list(ts, ws, L, ops)[2]
    far = ts[0].indices[0].dim * ts[0].indices[1].dim
    assert far == 2
    if symmetric:
        new, _ = dmrg3s.post_expand_symmetric(
            ts[1],
            ts[0],
            env,
            ws[1],
            max_bond_dim=64,
            direction="right_to_left",
            num_extra=4,
        )
        got = new.indices[0].dim
    else:
        new, _ = dmrg3s.post_expand_dense(
            np.asarray(ts[1].todense()),
            np.asarray(ts[0].todense()),
            env,
            ws[1],
            max_bond_dim=64,
            direction="right_to_left",
            num_extra=4,
        )
        got = new.shape[0]
    assert got <= far


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_last_sweep_returns_bonds_within_max_bond_dim(symmetric):
    """No early stop: the last R->L pass adds no state."""
    chi = 6
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    r = dmrg(
        mpo,
        _start(symmetric),
        DMRGConfig(
            max_bond_dim=chi,
            num_sweeps=3,
            two_site=False,
            subspace_expansion=True,
            expansion_num_extra=3,
            convergence_tol=0.0,
            accelerator="off",
        ),
    )
    assert len(r.energies_per_sweep) == 3  # regime: no early stop
    assert max(_bonds(r.mps)) <= chi, _bonds(r.mps)


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_early_convergence_still_returns_bonds_within_max_bond_dim(symmetric):
    """A bond holds chi + Delta mid-sweep; a closing sweep cuts it back."""
    chi = 6
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    r = dmrg(
        mpo,
        _start(symmetric),
        DMRGConfig(
            max_bond_dim=chi,
            num_sweeps=30,
            two_site=False,
            subspace_expansion=True,
            expansion_num_extra=3,
            convergence_tol=1e-4,
            accelerator="off",
        ),
    )
    assert r.converged and len(r.energies_per_sweep) < 30  # regime: it stopped early
    assert max(_bonds(r.mps)) <= chi, _bonds(r.mps)


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_post_expansion_at_a_saturated_bond_is_no_worse_than_plain_one_site(
    symmetric,
):
    """chi=8 < 16 needed at L=8: every inner bond saturates.

    Holding max_bond_dim by dropping Delta optimized states for zero-weight
    ones ended 4.4e-4 above plain 1-site here; chi + Delta does not.
    """
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    start = _start(symmetric, chi0=8, seed=42)
    base = dict(max_bond_dim=8, num_sweeps=10, two_site=False, accelerator="off")
    plain = dmrg(mpo, start, DMRGConfig(**base))
    post = dmrg(mpo, start, DMRGConfig(**base, subspace_expansion=True))
    assert post.energy <= plain.energy + 1e-6


def test_null_tol_follows_the_dtype():
    # float64 keeps the 1e-12 cut; float32 rounding (~1e-7) must not pass it
    # (#1312 review).
    import jax.numpy as jnp

    assert dmrg3s._null_tol(1.0, jnp.float64) == 1e-12
    assert dmrg3s._null_tol(1.0, jnp.float32) > 1e-5


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
def test_float32_dense_post_expansion_adds_no_noise_direction(direction):
    """Codex on #1312: with identity env and MPO, ``P = M`` and there is nothing
    to add.  In float32 the projection's rounding (~1e-7) passed the fixed
    1e-12 cut: the bond grew, the site was no longer an isometry (error 1.4)
    and the two-site tensor changed by 91%."""
    import jax.numpy as jnp

    worst_iso = worst_change = 0.0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        site = jnp.asarray(rng.normal(size=(2, 2, 2)), jnp.float32)
        neigh = jnp.asarray(rng.normal(size=(2, 2, 2)), jnp.float32)
        if direction == "left_to_right":
            env = jnp.eye(2, dtype=jnp.float32)[:, None, :]  # L[a, b, c], w = 1
        else:
            env = jnp.eye(2, dtype=jnp.float32)[:, None, :]  # R[d, e, f], w = 1
        mpo = jnp.eye(2, dtype=jnp.float32)[None, :, :, None]  # W[b, p, x, e]
        new_s, new_n = dmrg3s.post_expand_dense(
            site, neigh, env, mpo, max_bond_dim=4, direction=direction, num_extra=1
        )
        bond = 2 if direction == "left_to_right" else 0
        assert new_s.shape[bond] == site.shape[bond], seed
        A = np.asarray(new_s, np.float64)
        if direction == "left_to_right":
            G = np.einsum("lpb,lpc->bc", A, A)
            before = np.tensordot(np.asarray(site), np.asarray(neigh), axes=([2], [0]))
            after = np.tensordot(A, np.asarray(new_n), axes=([2], [0]))
        else:
            G = np.einsum("bpr,cpr->bc", A, A)
            before = np.tensordot(np.asarray(neigh), np.asarray(site), axes=([2], [0]))
            after = np.tensordot(np.asarray(new_n), A, axes=([2], [0]))
        worst_iso = max(worst_iso, np.abs(G - np.eye(len(G))).max())
        worst_change = max(
            worst_change, np.linalg.norm(after - before) / np.linalg.norm(before)
        )
    assert worst_iso < 1e-5, worst_iso
    assert worst_change < 1e-5, worst_change


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_float32_post_expansion_keeps_the_state_and_the_isometry(symmetric, direction):
    """A real expansion step in float32 keeps the state and the isometry to
    float32 roundoff, on both paths: the dtype-aware cut does not drop the
    real new directions."""
    import jax.numpy as jnp

    def f32(t):
        return jax.tree.map(
            lambda x: (
                x.astype(jnp.float32)
                if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
                else x
            ),
            t,
        )

    site, neigh, env, mpo = map(f32, _step_inputs(direction, symmetric=symmetric))
    if symmetric:
        new_s, new_n = dmrg3s.post_expand_symmetric(
            site, neigh, env, mpo, max_bond_dim=64, direction=direction, num_extra=3
        )
        A = np.asarray(new_s.todense(), np.float64)
        after = _two_site(new_s, new_n, direction)
        before = _two_site(site, neigh, direction)
    else:
        s, n = site.todense(), neigh.todense()
        new_s, new_n = dmrg3s.post_expand_dense(
            s, n, env, mpo, max_bond_dim=64, direction=direction, num_extra=3
        )
        A = np.asarray(new_s, np.float64)
        pair = (
            (np.asarray(s), np.asarray(n))
            if direction == "left_to_right"
            else (np.asarray(n), np.asarray(s))
        )
        before = np.tensordot(*pair, axes=([2], [0]))
        new_pair = (
            (A, np.asarray(new_n))
            if direction == "left_to_right"
            else (np.asarray(new_n), A)
        )
        after = np.tensordot(*new_pair, axes=([2], [0]))
    bond = 2 if direction == "left_to_right" else 0
    assert A.shape[bond] > (
        site.indices[bond].dim if symmetric else site.todense().shape[bond]
    )
    G = (
        np.einsum("lpb,lpc->bc", A, A)
        if direction == "left_to_right"
        else np.einsum("bpr,cpr->bc", A, A)
    )
    assert np.abs(G - np.eye(len(G))).max() < 1e-5
    assert np.linalg.norm(after - before) / np.linalg.norm(before) < 1e-5


@pytest.mark.parametrize("symmetric", [False, True], ids=["dense", "symmetric"])
def test_converged_is_checked_again_after_the_closing_sweep(symmetric):
    """Codex on #1312: the closing sweep cuts the bonds from
    ``max_bond_dim + Delta`` back to ``max_bond_dim``, which changes the
    energy (L=8, chi=2, Delta=3: by 0.05 dense, 0.17 symmetric), but
    ``converged`` stayed True, and one more plain sweep lowered the energy
    again.  After the closing sweep the run must sweep on, adding no states,
    until the tolerance holds."""
    tol = 1e-5
    mpo = build_auto_mpo(_heisenberg_terms(L), L, symmetric=symmetric)
    res = dmrg(
        mpo,
        _start(symmetric),
        DMRGConfig(
            max_bond_dim=2,
            num_sweeps=40,
            two_site=False,
            subspace_expansion=True,
            expansion_num_extra=3,
            convergence_tol=tol,
            accelerator="off",
        ),
    )
    assert res.converged
    e = [float(x) for x in res.energies_per_sweep]
    assert abs(e[-1] - e[-2]) < tol
    assert max(_bonds(res.mps)) <= 2
    # The returned state is converged: one more plain 1-site sweep keeps it.
    again = dmrg(
        mpo,
        res.mps,
        DMRGConfig(
            max_bond_dim=2,
            num_sweeps=1,
            two_site=False,
            convergence_tol=0.0,
            accelerator="off",
        ),
    )
    assert abs(float(again.energies_per_sweep[-1]) - e[-1]) < 10 * tol
