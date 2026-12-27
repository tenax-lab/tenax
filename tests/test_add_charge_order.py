"""``+`` refuses two legs that order the same charges differently.

``_check_add_indices`` compared sectors and multiplicities only.  Two legs
with charges [0, 1, 0, 1] and [0, 0, 1, 1] have the same sectors, but the
j-th state of sector q is a different basis state on each; the block-wise
sum then added different states and ``todense()`` was off by O(1) with no
error.  Found by an independent review of main.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import SymmetricTensor

U1 = U1Symmetry()


def _tensor(charges, seed):
    c = np.asarray(charges, np.int32)
    i = TensorIndex.from_charges(U1, c, FlowDirection.IN, label="a")
    o = TensorIndex.from_charges(U1, c, FlowDirection.OUT, label="b")
    rng = np.random.default_rng(seed)
    d = np.where(c[:, None] == c[None, :], rng.normal(size=(len(c), len(c))), 0.0)
    return SymmetricTensor.from_dense(jnp.array(d), (i, o)), d


def test_a_different_charge_order_is_refused():
    a, _ = _tensor([0, 1, 0, 1], 0)
    b, _ = _tensor([0, 0, 1, 1], 1)
    with pytest.raises(ValueError, match="charge order mismatch"):
        a + b


def test_the_same_charge_order_adds_as_the_dense_sum():
    a, da = _tensor([0, 1, 0, 1], 0)
    b, db = _tensor([0, 1, 0, 1], 1)
    np.testing.assert_allclose(np.asarray((a + b).todense()), da + db, atol=1e-14)


def test_sorted_charges_match_a_leg_built_without_a_charge_cache():
    a, _ = _tensor([0, 0, 1, 1], 0)
    i = a.indices[0]
    bare = TensorIndex(U1, i.sectors, i.multiplicities, i.flow, label=i.label)
    assert np.array_equal(bare.charges, i.charges)
