"""inner() pairs legs by label and refuses tensors that do not match.

Before: ``inner`` multiplied the two data buffers position by position.  A
transposed copy of the same tensor gave a different number (dense (3, 3):
3.125 against <a|a> = 3.965), and (3, 3) against (3, 1) broadcast with no
error.  Found by an independent code review of main.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax import DenseTensor, SymmetricTensor, inner
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import FermionParity, U1Symmetry

jax.config.update("jax_enable_x64", True)


def _dense(shape, labels, seed):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    idx = tuple(
        TensorIndex.from_charges(
            U1Symmetry(), np.zeros(n, dtype=np.int32), FlowDirection.IN, label=lab
        )
        for n, lab in zip(shape, labels)
    )
    return DenseTensor(jnp.asarray(data), idx)


def test_a_transposed_copy_gives_the_same_inner_product():
    a = _dense((3, 4), ("x", "y"), 0)
    at = a.transpose((1, 0))
    assert at.labels() == ("y", "x")
    ref = complex(jnp.sum(jnp.conj(a.todense()) * a.todense()))
    assert complex(inner(a, at)) == pytest.approx(ref, rel=1e-14)
    assert complex(inner(at, a)) == pytest.approx(ref, rel=1e-14)


def test_a_conjugates_the_first_argument():
    a, b = _dense((3, 4), ("x", "y"), 1), _dense((3, 4), ("x", "y"), 2)
    want = complex(jnp.sum(jnp.conj(a.todense()) * b.todense()))
    assert complex(inner(a, b)) == pytest.approx(want, rel=1e-14)


@pytest.mark.parametrize(
    "shape_b, labels_b, match",
    [
        ((3, 1), ("x", "y"), "shape"),
        ((3, 4), ("x", "z"), "same labels"),
        ((3, 4, 1), ("x", "y", "z"), "same labels"),
    ],
)
def test_a_mismatch_raises(shape_b, labels_b, match):
    a = _dense((3, 4), ("x", "y"), 3)
    b = _dense(shape_b, labels_b, 4)
    with pytest.raises(ValueError, match=match):
        inner(a, b)


def _sym(sym, flows, charges, labels, seed):
    idx = tuple(
        TensorIndex.from_charges(sym, np.asarray(q, dtype=np.int32), f, label=lab)
        for q, f, lab in zip(charges, flows, labels)
    )
    return SymmetricTensor.random_normal(idx, jax.random.PRNGKey(seed))


@pytest.mark.parametrize("sym", [U1Symmetry(), FermionParity()], ids=["u1", "fparity"])
def test_a_symmetric_pair_is_paired_by_label_with_no_sign(sym):
    """The reorder is bookkeeping (permute_legs), not a fermion exchange, so
    a fermionic tensor and its label-reordered storage have <a|a>."""
    q = [0, 1, 1, 0] if sym.is_fermionic else [0, 1, -1, 0]
    a = _sym(
        sym,
        (FlowDirection.IN, FlowDirection.OUT, FlowDirection.IN),
        (q, q, q),
        ("x", "y", "z"),
        5,
    )
    b = a.permute_legs((2, 0, 1))
    assert b.labels() == ("z", "x", "y")
    ref = complex(inner(a, a))
    assert abs(ref) > 0  # the regime: a has blocks
    assert complex(inner(a, b)) == pytest.approx(ref, rel=1e-13)


def test_a_symmetric_flow_mismatch_raises():
    q = [0, 1, -1]
    a = _sym(U1Symmetry(), (FlowDirection.IN, FlowDirection.OUT), (q, q), ("x", "y"), 6)
    b = _sym(U1Symmetry(), (FlowDirection.OUT, FlowDirection.IN), (q, q), ("x", "y"), 7)
    with pytest.raises(ValueError, match="flow"):
        inner(a, b)
