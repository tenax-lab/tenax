"""#889: the Trotter gate's input legs must be dual to the site's ``phys`` leg.

``_make_trotter_gate_tensor`` built ``si``/``sj`` ``IN`` -- the same flow as a
ket's ``phys`` leg.  Block-sparse ``contract`` pairs legs by charge **value**,
so two same-flow legs put each product block on the key
``Q_theta - 2 (q_si + q_sj)``, and every sector with ``q_si + q_sj != 0`` was
dropped without a warning.  Dense pairs by position and did not see it.  The
gate's ``si_out``/``sj_out`` were ``OUT`` and became the new ``phys`` legs,
so the first phase also inverted both sites' ``phys`` flow.  After that, the
old gate happened to pair correctly, which is why only phase 0 of a run was
wrong.

The reference here is the same state densified: every dense leg carries the
same charge array in the same order, so positional pairing *is* the intended
pairing.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms.ipeps import (
    _wrap_as_dense_tensor,
    heisenberg_gate,
    heisenberg_u1sz_init_pair,
)
from tenax.algorithms.ipeps_simple_update import (
    BondWeights,
    _make_trotter_gate_tensor,
    _simple_update_checkerboard_sweep,
)
from tenax.core.index import FlowDirection
from tenax.core.tensor import SymmetricTensor

_D = 3
_DT = 0.05
_PHASE_BONDS = ("h_AB", "v_AB", "h_BA", "v_BA")


def _flow(t, label):
    return t.indices[t.labels().index(label)].flow


def _densified(t):
    return _wrap_as_dense_tensor(t.todense())


@pytest.fixture(scope="module")
def pair():
    A, B = heisenberg_u1sz_init_pair(D=_D, key=jax.random.PRNGKey(0))
    assert isinstance(A, SymmetricTensor)
    # The regime the defect needs: a ket phys leg IN, with charged sectors
    # (q_si + q_sj != 0) for the old pairing to drop.
    assert _flow(A, "phys") == FlowDirection.IN
    assert len(set(np.asarray(A.indices[-1].charges).tolist())) > 1
    return A, B


@pytest.fixture(scope="module")
def H():
    return jnp.asarray(heisenberg_gate().todense())


@pytest.mark.parametrize("kind", ["symmetric", "dense"])
def test_gate_inputs_are_dual_to_the_site_phys_leg(pair, H, kind):
    A = pair[0] if kind == "symmetric" else _densified(pair[0])
    phys = _flow(A, "phys")
    gate = _make_trotter_gate_tensor(H, _DT, site_tensor=A)
    dual = FlowDirection(-int(phys))
    assert _flow(gate, "si") == dual
    assert _flow(gate, "sj") == dual
    assert _flow(gate, "si_out") == phys
    assert _flow(gate, "sj_out") == phys


def test_gate_follows_a_site_whose_phys_leg_is_out(pair, H):
    """The builder reads the flow off the site; it does not assume ``IN``."""
    bra = pair[0].bar()  # every flow flipped, charges kept
    assert _flow(bra, "phys") == FlowDirection.OUT
    gate = _make_trotter_gate_tensor(H, _DT, site_tensor=bra)
    assert _flow(gate, "si") == FlowDirection.IN
    assert _flow(gate, "sj") == FlowDirection.IN
    assert _flow(gate, "si_out") == FlowDirection.OUT
    assert _flow(gate, "sj_out") == FlowDirection.OUT


def test_every_phase_matches_a_dense_copy_of_the_same_state(pair, H):
    """All four bonds, two cycles: each phase against its own dense copy."""
    A, B = pair
    g_sym = _make_trotter_gate_tensor(H, _DT, site_tensor=A)
    lam = BondWeights.ones(_D, _D)
    diffs = {}
    for phase in range(8):
        A1, B1, lam1 = _simple_update_checkerboard_sweep(
            A, B, g_sym, _D, 1, lambdas=lam, phase0=phase
        )
        Ad, Bd = _densified(A), _densified(B)
        g_den = _make_trotter_gate_tensor(H, _DT, site_tensor=Ad)
        _, _, lam1d = _simple_update_checkerboard_sweep(
            Ad, Bd, g_den, _D, 1, lambdas=lam, phase0=phase
        )
        bond = _PHASE_BONDS[phase % 4]
        ls = np.asarray(getattr(lam1, bond))
        ld = np.asarray(getattr(lam1d, bond))
        assert ls.shape == ld.shape, (phase, bond, ls, ld)
        diffs[(phase, bond)] = float(np.max(np.abs(ls - ld)))
        A, B, lam = A1, B1, lam1
    bad = {k: v for k, v in diffs.items() if v > 1e-10}
    assert not bad, f"symmetric vs dense spectrum differs: {bad}"


def test_no_phase_inverts_the_phys_flow(pair, H):
    A, B = pair
    gate = _make_trotter_gate_tensor(H, _DT, site_tensor=A)
    lam = BondWeights.ones(_D, _D)
    for phase in range(8):
        A, B, lam = _simple_update_checkerboard_sweep(
            A, B, gate, _D, 1, lambdas=lam, phase0=phase
        )
        assert _flow(A, "phys") == FlowDirection.IN, phase
        assert _flow(B, "phys") == FlowDirection.IN, phase
