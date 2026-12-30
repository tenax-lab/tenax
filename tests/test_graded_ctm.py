"""The graded Tensor CTM against an exact finite patch (#1035, design §5 step 4).

An untruncated CTM from the vacuum boundary is an exact contraction of a
finite open patch (``tests/_graded_ctm.py``), so its RDMs must equal Phase 2's
``double_layer_value`` on that patch element by element.  The Fock oracle
itself cannot be used here: it stores ``2**(sites + 2*bonds)`` amplitudes,
``2**33`` already for 3x3.
"""

from __future__ import annotations

import itertools
import warnings

import jax
import numpy as np
import pytest
from _graded_cluster import double_layer_value, production_site
from _graded_ctm import centre_bond, patch, untruncated_env, vacuum_boundary_env

from tenax.algorithms._ctm_tensor_convergence import (
    CHECKERBOARD_NEIGHBORS,
    _ctm_tensor_sweep_multisite,
)
from tenax.algorithms._ctm_tensor_energy import (
    _rdm1x2_tensor,
    _rdm1x2_tensor_2site,
    _rdm2x1_tensor,
    _rdm2x1_tensor_2site,
    _rdm_1site_tensor,
)
from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor


def _random_even_site(seed: int) -> np.ndarray:
    A = np.random.default_rng(seed).standard_normal((2, 2, 2, 2, 2))
    for k in itertools.product(*[range(n) for n in A.shape]):
        if sum(k) % 2:
            A[k] = 0.0
    return A


@pytest.fixture(scope="module")
def site_and_env():
    A_np = _random_even_site(11)
    A = production_site(A_np)
    env, _chi = untruncated_env(A, 1)
    return A_np, A, env


def _reference_rdm2(R, C, A_np, s, t, As=None) -> np.ndarray:
    """``ref[p_s, p_t, P_s, P_t] = <|P_s P_t><p_s p_t|>`` on the patch --
    the CTM RDM's ``(phys, phys_2, phys_bra, phys_bra_2)`` order.  ``As``
    overrides the uniform patch (e.g. a checkerboard)."""
    As = patch(R, C, A_np) if As is None else As
    norm = double_layer_value(R, C, As)
    ref = np.zeros((2, 2, 2, 2), dtype=complex)
    for k in itertools.product((0, 1), repeat=4):
        if sum(k) % 2:
            continue
        h2 = np.zeros((2, 2, 2, 2))
        h2[k[2], k[3], k[0], k[1]] = 1.0  # h2[P_s, P_t, p_s, p_t]
        ref[k] = double_layer_value(R, C, As, op=((s, t), h2)) / norm
    return ref


def _ctm_rdm(fn, A, env) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # the non-PSD warning
        return np.asarray(fn(A, env))


@pytest.mark.parametrize(
    "fn,R,C,horizontal",
    [(_rdm2x1_tensor, 3, 4, True), (_rdm1x2_tensor, 4, 3, False)],
    ids=["2x1", "1x2"],
)
def test_two_site_rdm_equals_the_exact_patch(site_and_env, fn, R, C, horizontal):
    A_np, A, env = site_and_env
    s, t = centre_bond(R, C, horizontal)
    ref = _reference_rdm2(R, C, A_np, s, t)
    # Regime: the elements a wrong sign would corrupt are not trivially zero --
    # both occupied (P_s P_t term of the sign), hopping, and pairing (which
    # symmetrisation cancels when the sign is wrong).
    for k in [(1, 1, 1, 1), (0, 1, 1, 0), (0, 0, 1, 1)]:
        assert abs(ref[k]) > 5e-3, k
    got = _ctm_rdm(fn, A, env)
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_one_site_rdm_equals_the_exact_patch(site_and_env):
    A_np, A, env = site_and_env
    R, C = 3, 3  # one sweep around a 1x1 centre
    rho2 = _reference_rdm2(R, C, A_np, (1, 1), (1, 2))
    ref = np.einsum("abcb->ac", rho2)  # trace out (1, 2): [p, P]
    assert ref[1, 1].real > 5e-3  # regime: the odd sector is populated
    got = _ctm_rdm(_rdm_1site_tensor, A, env)
    np.testing.assert_allclose(got, ref, atol=1e-12)
    assert np.linalg.eigvalsh(got).min() > -1e-12


@pytest.mark.parametrize("sweep", ["single", "paired", "multisite"])
def test_the_sign_free_1x1_recipe_refuses_fermions(site_and_env, sweep):
    """The 1x1 recipe and the paired moves fuse chi and D² legs sign-free;
    fermionic input must not reach them silently."""
    from tenax.algorithms._ctm_tensor_convergence import (
        SINGLE_SITE_NEIGHBORS,
        _ctm_tensor_sweep,
        _ctm_tensor_sweep_multisite,
        _ctm_tensor_sweep_paired,
    )
    from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

    _, A, env = site_and_env
    a = _build_double_layer_tensor(A)
    with pytest.raises(NotImplementedError, match="recipe='2x2'"):
        if sweep == "single":
            _ctm_tensor_sweep(env, a, 4, True)
        elif sweep == "paired":
            _ctm_tensor_sweep_paired(env, a, 4, True)
        else:
            _ctm_tensor_sweep_multisite(
                {(0, 0): env},
                {(0, 0): a},
                SINGLE_SITE_NEIGHBORS,
                4,
                True,
                "svd",
                recipe="1x1",
            )


@pytest.fixture(scope="module")
def checkerboard_and_envs():
    """A 2-site A/B checkerboard (what ``fpeps()`` runs), one untruncated
    sweep from the vacuum boundary."""
    A_np, B_np = _random_even_site(11), _random_even_site(12)
    A, B = production_site(A_np), production_site(B_np)
    chi = 4
    envs = {(0, 0): vacuum_boundary_env(A, chi), (1, 0): vacuum_boundary_env(B, chi)}
    dls = {(0, 0): _build_double_layer_tensor(A), (1, 0): _build_double_layer_tensor(B)}
    envs, _, _ = _ctm_tensor_sweep_multisite(
        envs, dls, CHECKERBOARD_NEIGHBORS, chi, True
    )
    return A_np, B_np, A, B, envs


@pytest.mark.parametrize(
    "fn,R,C,horizontal",
    [(_rdm2x1_tensor_2site, 3, 4, True), (_rdm1x2_tensor_2site, 4, 3, False)],
    ids=["2x1", "1x2"],
)
def test_checkerboard_rdm_equals_the_exact_patch(
    checkerboard_and_envs, fn, R, C, horizontal
):
    A_np, B_np, A, B, envs = checkerboard_and_envs
    s, t = centre_bond(R, C, horizontal)
    pa, pb = patch(R, C, A_np), patch(R, C, B_np)
    As = {c: pa[c] if (c[0] - s[0] + c[1] - s[1]) % 2 == 0 else pb[c] for c in pa}
    ref = _reference_rdm2(R, C, None, s, t, As=As)
    assert abs(ref[0, 0, 1, 1]) > 5e-3  # regime: pairing is populated
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = np.asarray(fn(A, B, envs[(0, 0)], envs[(1, 0)]))
    np.testing.assert_allclose(got, ref, atol=1e-12)


def test_the_fermionic_simple_update_keeps_the_site_flow_convention():
    """The graded bond update (#1035 §5 step 6) returns every leg in the flow
    it was given: the site convention the graded CTM is certified on.  The
    sign-free update it replaced reversed every leg (the gate's output legs
    OUT, the SVD's new bond OUT on ``U``), which crashed the graded CTM."""
    import jax

    from tenax.algorithms.fermionic_ipeps import (
        FPEPSConfig,
        _fpeps_simple_update,
        _initialize_fpeps,
        spinless_fermion_gate,
    )

    cfg = FPEPSConfig(D=2, t=1.0, V=1.0)
    A = _initialize_fpeps(cfg, jax.random.PRNGKey(3))
    H = spinless_fermion_gate(cfg)
    flows = lambda t: [(i.label, i.flow) for i in t.indices]  # noqa: E731

    A_new, B_new, _ = _fpeps_simple_update(A, H, max_D=2, dt=0.05, steps=2)
    assert flows(A_new) == flows(A) and flows(B_new) == flows(A)


def _asymmetric_fermionic_site(seed: int):
    """u/d split (2,1), l/r split (1,2): the layout an unpinned simple update
    leaves behind, and the one ``ctm_tensor`` used to densify."""
    from tenax.core.index import FlowDirection, TensorIndex
    from tenax.core.symmetry import FermionParity
    from tenax.core.tensor import SymmetricTensor

    sym = FermionParity()

    def idx(charges, flow, label):
        return TensorIndex.from_charges(
            sym, np.array(charges, dtype=np.int32), flow, label=label
        )

    return SymmetricTensor.random_normal(
        (
            idx([0, 0, 1], FlowDirection.OUT, "u"),
            idx([0, 0, 1], FlowDirection.IN, "d"),
            idx([0, 1, 1], FlowDirection.OUT, "l"),
            idx([0, 1, 1], FlowDirection.IN, "r"),
            idx([0, 1], FlowDirection.IN, "phys"),
        ),
        jax.random.PRNGKey(seed),
    )


def test_ctm_tensor_keeps_an_asymmetric_fermionic_site_on_the_graded_path():
    """``ctm_tensor`` densified a symmetric site whose virtual legs carry
    different sector layouts, which on a fermionic site silently handed the
    CTM a sign-free (hard-core-boson) double layer (Codex P1 on #1044).  The
    2x2 recipe needs no uniform layout, so a fermionic site stays symmetric
    and graded.

    One sweep, no energy: the densification happens before the first sweep,
    so a one-sweep environment already shows it.  Measured (2026-10-26, cold
    cache): the sweep costs ~66 s and the 1-site fermionic energy ~150 s of
    compile, so the energy parity below is its own slow test."""
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor
    from tenax.core.tensor import SymmetricTensor

    A = _asymmetric_fermionic_site(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        env, _eps = ctm_tensor(A, 8, max_iter=1, conv_tol=1e-10)
    assert isinstance(env.C1, SymmetricTensor)
    assert env.C1.indices[0].symmetry.is_fermionic


@pytest.mark.slow
def test_the_asymmetric_fermionic_site_energy_matches_the_2site_path():
    """The 1-site energy of the site above must agree with the certified fused
    2-site path on the same state (``B = A``).  Split off the core test above
    in the 2026-10-26 test-trim pass (~275 s, mostly energy compile)."""
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor, ctm_tensor_2site
    from tenax.algorithms._ctm_tensor_energy import (
        compute_energy_ctm_tensor,
        compute_energy_ctm_tensor_2site,
    )
    from tenax.algorithms.fermionic_ipeps import FPEPSConfig, spinless_fermion_gate
    from tenax.core.tensor import SymmetricTensor

    A = _asymmetric_fermionic_site(3)
    H = spinless_fermion_gate(FPEPSConfig(D=3, t=1.0, V=1.0))
    chi = 8
    # A same-budget parity, not a convergence claim.  Measured (2026-10-20):
    # E1 == E2 exactly at max_iter 4, 6, 10 and 20 (E = 0.638, 0.792, 0.796,
    # 0.796), and the wall is ~200 s at each: the block-sparse compile, not the
    # sweeps.  6 sweeps keeps E far from the 1e-3 regime floor.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        env, _eps = ctm_tensor(A, chi, max_iter=6, conv_tol=1e-10)
        eA, eB = ctm_tensor_2site(A, A, chi, max_iter=6, conv_tol=1e-10)
    assert isinstance(env.C1, SymmetricTensor)
    assert env.C1.indices[0].symmetry.is_fermionic
    E1 = float(compute_energy_ctm_tensor(A, env, H, 2))
    E2 = float(compute_energy_ctm_tensor_2site(A, A, eA, eB, H, 2))
    assert np.isfinite(E1) and abs(E1) > 1e-3  # regime: a real energy
    np.testing.assert_allclose(E1, E2, atol=1e-8)


def test_checkerboard_energy_equals_the_exact_patch(checkerboard_and_envs):
    """#879: the fermionic energy ``fpeps()`` returns, against the exact patch.

    The RDM test above certifies the ``_2site`` RDMs on the AB bonds.  This
    certifies the energy itself: ``compute_energy_ctm_tensor_2site`` with the
    t-V gate on all four bonds of the cell (the BA bonds put B at the left or
    top site), the gate's dense convention -- the oracle applies it as the
    bond operator ``h[P_s, P_t, p_s, p_t]``, the layout of the Fock oracle's
    ``_H2`` -- and the 0.5 per site.  Each bond's reference is
    ``<psi| h |psi> / <psi|psi>`` on the patch whose centre bond it is.
    """
    from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor_2site
    from tenax.algorithms.fermionic_ipeps import FPEPSConfig, spinless_fermion_gate

    A_np, B_np, A, B, envs = checkerboard_and_envs
    gate = spinless_fermion_gate(FPEPSConfig(D=2, t=1.0, V=0.7, mu=0.4))
    h2 = np.asarray(gate.todense())
    # The gate in the oracle's layout: -t on <10|H|01>, as the Fock oracle's
    # hopping operator ``_H2`` (#1037).
    assert h2[1, 0, 0, 1] == pytest.approx(-1.0) and h2[0, 1, 1, 0] == pytest.approx(
        -1.0
    )

    ref = 0.0
    for horizontal, (R, C) in ((True, (3, 4)), (False, (4, 3))):
        s, t = centre_bond(R, C, horizontal)
        for left, right in ((A_np, B_np), (B_np, A_np)):  # the AB and BA bond
            pl, pr = patch(R, C, left), patch(R, C, right)
            As = {
                c: pl[c] if (c[0] - s[0] + c[1] - s[1]) % 2 == 0 else pr[c] for c in pl
            }
            norm = double_layer_value(R, C, As)
            e = double_layer_value(R, C, As, op=((s, t), h2)) / norm
            assert abs(e.imag) < 1e-12
            ref += 0.5 * e.real
    assert abs(ref) > 1e-2  # regime: a real energy, not the "~0" of #879

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # the non-PSD warning
        got = float(
            compute_energy_ctm_tensor_2site(A, B, envs[(0, 0)], envs[(1, 0)], gate, 2)
        )
    assert got == pytest.approx(ref, abs=1e-12)
