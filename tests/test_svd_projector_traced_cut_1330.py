"""The svd projector truncates the same way eagerly and under a trace (#1330).

The implicit-AD paths converge the CTM forward eagerly and differentiate a
traced sweep.  The traced sweep must be the function the forward converged,
so the dense ``"svd"`` branch of ``_compute_projector_tensor`` must give the
same projector with and without tracers.

Before #1330 the traced branch (``truncated_svd_ad``) zeroed every kept
singular value within ``1e-6 * s_max`` of the cut when the gap at the cut
was below ``1e-6 * s_max``, and the eager branch did not.  For a C4v sweep
``M = Qf^H Qf`` holds the corner spectrum squared, so that rule fired on
modes that are well separated: at D=2, chi=16 it zeroed 6 of 16 kept modes,
and the reference adjoint returned NaN.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ad_primitives import truncated_svd_ad
from tenax.algorithms._ctm_projector import _compute_projector_tensor
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor

N, CHI = 64, 16


def _symmetric(lam: np.ndarray, seed: int = 0) -> np.ndarray:
    o, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((N, N)))
    return (o * lam) @ o.T


def _small_tail_spectrum() -> np.ndarray:
    """``|lam|`` from 1 to 1e-6, all distinct; a 9% gap at the cut.

    Signs alternate, as a C4v corner's do.  ``M = Qf^H Qf`` then has
    ``s_16 = 2.1e-9`` and ``s_17 = 1.8e-9``: a gap of 3.5e-10, below
    ``1e-6 * s_max`` but 17% of the value at the cut.
    """
    lam = np.empty(N)
    lam[: CHI - 1] = np.geomspace(1.0, 6e-5, CHI - 1)
    lam[CHI - 1], lam[CHI] = 4.6e-5, 4.2e-5
    lam[CHI + 1 :] = np.geomspace(3e-5, 1e-6, N - CHI - 1)
    return lam * np.where(np.arange(N) % 2, -1.0, 1.0)


def _index_pair():
    sym = U1Symmetry()
    sec, mult = np.array([0], dtype=np.int32), np.array([N])
    return (
        TensorIndex(sym, sec, mult, FlowDirection.IN, label="fused"),
        TensorIndex(sym, sec, mult, FlowDirection.OUT, label="col"),
    )


def _projector(data):
    t = DenseTensor(data, _index_pair())
    p, _, _ = _compute_projector_tensor(t, t, CHI, "svd")
    return p.todense()


def _gauge_free(p: np.ndarray) -> np.ndarray:
    # Column signs are fixed by _fix_svd_signs on both paths; compare P P^T
    # anyway so a sign convention change cannot hide or fake a difference.
    return p @ p.T


@pytest.fixture(scope="module")
def small_tail():
    qf = _symmetric(_small_tail_spectrum())
    s = np.linalg.svd(qf.T @ qf, compute_uv=False)
    # Regime: the old absolute rule fires here, a relative one does not.
    gap = s[CHI - 1] - s[CHI]
    assert gap < 1e-6 * s[0], (gap, s[0])
    assert gap > 0.1 * s[CHI - 1], (gap, s[CHI - 1])
    return qf


def test_traced_svd_keeps_well_separated_small_modes(small_tail):
    m = jnp.asarray(small_tail.T @ small_tail)
    s_exact = np.linalg.svd(np.asarray(m), compute_uv=False)[:CHI]
    s_traced = np.asarray(jax.jit(lambda x: truncated_svd_ad(x, CHI)[1])(m))
    np.testing.assert_allclose(s_traced, s_exact, rtol=1e-6)


def test_eager_and_traced_projectors_agree(small_tail):
    qf = jnp.asarray(small_tail)
    p_eager = np.asarray(_projector(qf))
    p_jit = np.asarray(jax.jit(_projector)(qf))
    # Measured 3.75e-01 before #1330 (max |P| = 4.2e-01).
    diff = np.abs(_gauge_free(p_eager) - _gauge_free(p_jit)).max()
    assert diff < 1e-8, diff


def test_an_exact_split_multiplet_is_zeroed_on_both_paths():
    """The rule's real target, a cut inside a degenerate pair, still fires.

    It now fires eagerly too, so forward and traced sweeps keep the same
    modes.  ``|lam_16| = |lam_17|`` exactly: the kept member is zeroed.
    """
    lam = np.abs(_small_tail_spectrum())
    lam[CHI - 1] = lam[CHI] = 4.4e-5
    lam *= np.where(np.arange(N) % 2, -1.0, 1.0)
    qf = jnp.asarray(_symmetric(lam))
    p_eager = np.asarray(_projector(qf))
    p_jit = np.asarray(jax.jit(_projector)(qf))
    zero_cols = lambda p: int(np.sum(np.abs(p).max(axis=0) < 1e-12))  # noqa: E731
    assert zero_cols(p_eager) == zero_cols(p_jit) == 1
    assert np.abs(_gauge_free(p_eager) - _gauge_free(p_jit)).max() < 1e-8


def test_a_roundoff_split_pair_of_tiny_modes_is_still_detected():
    """The ``rel_tol * s_max`` floor of the multiplet tolerance.

    An exact pair at the cut with ``s = lam^2 = 1e-11``: the SVD splits it
    by roundoff, about ``1e-16 * s_max``, which is above ``1e-6 * s[k-1]``.
    Only the floor detects it.
    """
    lam = np.empty(N)
    lam[: CHI - 1] = np.geomspace(1.0, 1e-5, CHI - 1)
    lam[CHI - 1] = lam[CHI] = np.sqrt(1e-11)
    lam[CHI + 1 :] = np.geomspace(1e-6, 1e-8, N - CHI - 1)
    lam *= np.where(np.arange(N) % 2, -1.0, 1.0)
    qf = _symmetric(lam)
    s = np.linalg.svd(qf.T @ qf, compute_uv=False)
    # Regime: the computed split is roundoff, above the relative tolerance.
    assert 1e-6 * s[CHI - 1] < s[CHI - 1] - s[CHI] < 1e-12 * s[0], s[CHI - 2 : CHI + 1]
    m = jnp.asarray(qf.T @ qf)
    s_traced = np.asarray(jax.jit(lambda x: truncated_svd_ad(x, CHI)[1])(m))
    assert s_traced[CHI - 1] == 0.0 and np.all(s_traced[: CHI - 1] > 0), s_traced
