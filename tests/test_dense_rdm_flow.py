"""``dense_rdm`` refuses a fermionic bra leg that flows IN (#1297).

``dense_rdm`` applies a fixed bra sign (rule 2's pair sign plus the
reverse-order Koszul sign).  That sign is certified against the finite-patch
reference in ``test_graded_ctm.py`` only for bra legs that flow OUT, which is
what every caller in ``_ctm_tensor_energy.py`` builds.  A bra leg that flows
IN pairs the other way under rule 2, so the function now raises instead of
reading the matrix with a sign that may be wrong.
"""

from __future__ import annotations

import re

import jax
import numpy as np
import pytest

from tenax.algorithms._ctm_graded import dense_rdm
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import FermionParity, U1Symmetry
from tenax.core.tensor import SymmetricTensor

IN, OUT = FlowDirection.IN, FlowDirection.OUT


def _rdm(sym, ket_flows, bra_flows):
    ch = np.array([0, 1], np.int32)
    legs = [
        TensorIndex.from_charges(sym, ch, f, label=f"k{n}")
        for n, f in enumerate(ket_flows)
    ] + [
        TensorIndex.from_charges(sym, ch, f, label=f"b{n}")
        for n, f in enumerate(bra_flows)
    ]
    return SymmetricTensor.random_normal(indices=tuple(legs), key=jax.random.PRNGKey(3))


def test_out_bra_legs_get_the_certified_sign():
    """1-site: the odd diagonal entry is negated (rule 2's pair sign)."""
    t = _rdm(FermionParity(), [IN], [OUT])
    raw = np.asarray(t.todense())
    got = np.asarray(dense_rdm(t, ["b0"]))
    np.testing.assert_allclose(got[0, 0], raw[0, 0])
    np.testing.assert_allclose(got[1, 1], -raw[1, 1])
    assert raw[1, 1] != 0


@pytest.mark.parametrize(
    "bra_flows, wrong",
    [([IN], "['b0']"), ([OUT, IN], "['b1']"), ([IN, IN], "['b0', 'b1']")],
)
def test_an_in_bra_leg_is_refused(bra_flows, wrong):
    t = _rdm(FermionParity(), [OUT] * len(bra_flows), bra_flows)
    labels = [f"b{n}" for n in range(len(bra_flows))]
    with pytest.raises(ValueError, match=re.escape(f"bra legs {wrong} flow IN")):
        dense_rdm(t, labels)


def test_a_bosonic_tensor_is_read_as_is_whatever_the_flow():
    t = _rdm(U1Symmetry(), [OUT], [IN])
    np.testing.assert_array_equal(
        np.asarray(dense_rdm(t, ["b0"])), np.asarray(t.todense())
    )
