"""Bond-gauge blocks of a CTM env: the leaf helpers of the bond_phase gauge.

The chi-leg labels, the bond families, and the block view of a Dense or
Symmetric env tensor.  ``ad_utils`` (the gauge itself) and
``_ctm_projector_align`` (the #1136 aligned sweep) both use them.  They live
here, apart from ``ad_utils``, so that ``_ctm_tensor_convergence`` can import
the aligned sweep without an import cycle.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np


def _index_by_label(tensor, label):
    """Return the TensorIndex of ``tensor`` carrying ``label``.

    #798: the sigma-gauge path used to identify corner legs positionally
    (``idx0, idx1 = corner.indices``), but the environment is a label-based
    structure whose axis order is recipe-dependent — the 2x2 sweep writes
    every corner axis-reversed relative to the canonical
    ``_ctm_tensor_init`` order, and C4's canonical storage order
    ``(c4_r, c4_u)`` is itself reversed relative to the ring order the
    sigma calls assumed.  Positional reads therefore applied bond gauges
    to the wrong legs on *both* layouts.  All sigma application is now
    label-based through this helper.
    """
    for idx in tensor.indices:
        if idx.label == label:
            return idx
    raise ValueError(
        f"sigma gauge: expected a leg labeled {label!r}, tensor has "
        f"{tuple(i.label for i in tensor.indices)}"
    )


# The two chi legs of every env tensor as ``(out_label, in_label)``.  Every
# chi contraction in the CTM energy and sweep pairs one out-leg with one
# in-leg (their flows are OUT / IN on the symmetric path), so "multiply the
# out-leg by w and the in-leg by conj(w)" is an exact gauge transform on
# each contracted pair: w_i * conj(w_i) = 1 for a unit-modulus w.
_BOND_CHI_LEGS: dict[str, tuple[str, str]] = {
    "C1": ("c1_r", "c1_d"),
    "C2": ("c2_d", "c2_l"),
    "C3": ("c3_l", "c3_u"),
    "C4": ("c4_r", "c4_u"),
    "T1": ("t1_r", "t1_l"),
    "T2": ("t2_d", "t2_u"),
    "T3": ("t3_r", "t3_l"),
    "T4": ("t4_d", "t4_u"),
}
_BOND_LABEL_FIELD = {lab: f for f, pair in _BOND_CHI_LEGS.items() for lab in pair}
_BOND_OUT_LABELS = frozenset(pair[0] for pair in _BOND_CHI_LEGS.values())

# Within one site's environment ring (the ``_rdm2x1_tensor`` connectivity,
# also the ``_sigma_gauge_fix_env`` bond map): (out_label, in_label).
_BOND_RING_PAIRS = (
    ("c1_r", "t1_l"),
    ("t1_r", "c2_l"),
    ("c2_d", "t2_u"),
    ("t2_d", "c3_u"),
    ("c3_l", "t3_l"),
    ("t3_r", "c4_u"),
    ("c4_r", "t4_u"),
    ("t4_d", "c1_d"),
)


def _bond_gauge_families(coords, neighbors) -> tuple:
    """Group every chi leg of a multisite env into bond families.

    A *family* is a set of ``(coord, label)`` legs that must carry the same
    per-index gauge for the transform to be exact: the union of every chi
    contraction the CTM energy performs.  Two kinds of pair:

    * within one site's ring (``_BOND_RING_PAIRS``: c1_r<->t1_l, ...), and
    * across sites, from the mixed 2-site RDMs
      (``_rdm2x1_tensor_2site`` / ``_rdm1x2_tensor_2site``):
      horizontal ``T1[x].t1_r <-> T1[right].t1_l`` and
      ``T3[x].t3_l <-> T3[right].t3_r``; vertical
      ``T4[x].t4_u <-> T4[bottom].t4_d`` and
      ``T2[x].t2_d <-> T2[bottom].t2_u``.

    On the 1-site cell the cross pairs join each edge's two legs, giving the
    four families of the sigma gauge (s1..s4).  On the 2-site checkerboard
    they join legs of *different* coords: 8 families of 4 legs, e.g.
    ``{C1[A].c1_r, T1[A].t1_l, T1[B].t1_r, C2[B].c2_l}``.  A gauge applied
    per coord only (16 families) is NOT exact for the mixed RDMs.

    Every pair joins one out-label and one in-label, which is what makes the
    out/in (w / conj(w)) assignment consistent on the whole family.

    Returns a tuple of families, each a sorted tuple of ``(coord, label)``.
    """
    coords = tuple(coords)
    parent: dict = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    pairs = []
    for x in coords:
        for out_l, in_l in _BOND_RING_PAIRS:
            pairs.append(((x, out_l), (x, in_l)))
        r = neighbors[x]["right"]
        b = neighbors[x]["bottom"]
        pairs += [
            ((x, "t1_r"), (r, "t1_l")),
            ((r, "t3_r"), (x, "t3_l")),
            ((b, "t4_d"), (x, "t4_u")),
            ((x, "t2_d"), (b, "t2_u")),
        ]
    for a, b in pairs:
        if (a[1] in _BOND_OUT_LABELS) == (b[1] in _BOND_OUT_LABELS):
            raise AssertionError(f"bond pair {a}<->{b} is not out<->in")
        union(a, b)
    for x in coords:
        for lab in _BOND_LABEL_FIELD:
            find((x, lab))
    groups: dict = {}
    for leg in parent:
        groups.setdefault(find(leg), []).append(leg)
    return tuple(
        sorted((tuple(sorted(g, key=repr)) for g in groups.values()), key=repr)
    )


def _bond_leg_signature(tensor, label):
    idx = _index_by_label(tensor, label)
    charges = getattr(idx, "charges", None)
    return (idx.dim, None if charges is None else tuple(int(q) for q in charges))


def _bond_blocks(tensor, data=None):
    """``[(key, block, per-leg index arrays)]`` for a Dense or Symmetric tensor.

    A ``DenseTensor`` is one block covering every index.  A
    ``SymmetricTensor`` yields its stored blocks with the chi positions of
    each block's charge on every leg (static numpy, from the charges), so the
    bond gauge never materialises the dense tensor (#841, Codex P1 on #1057).
    ``data`` optionally replaces the stored array (same layout).
    """
    from tenax.core.tensor import SymmetricTensor

    if isinstance(tensor, SymmetricTensor):
        flat = tensor._data if data is None else data
        out = []
        for i, key in enumerate(tensor._block_keys):
            shape = tensor._block_shapes[i]
            off = tensor._block_offsets[i]
            size = math.prod(shape)
            blk = flat[off : off + size].reshape(shape)
            pos = tuple(
                np.where(np.asarray(idx.charges) == q)[0]
                for idx, q in zip(tensor.indices, key)
            )
            out.append((key, blk, pos))
        return out
    arr = tensor.todense() if data is None else data
    return [(None, arr, tuple(np.arange(n) for n in arr.shape))]


def _bond_rebuild(tensor, blocks):
    """Inverse of :func:`_bond_blocks`: same indices, same block layout."""
    from tenax.core.tensor import SymmetricTensor

    if isinstance(tensor, SymmetricTensor):
        data = jnp.concatenate([b.ravel() for b in blocks]) if blocks else tensor._data
        return SymmetricTensor._raw(
            indices=tensor.indices,
            data=data,
            block_keys=tensor._block_keys,
            block_shapes=tensor._block_shapes,
            block_offsets=tensor._block_offsets,
        )
    return type(tensor)(blocks[0], tensor.indices)


def _bond_ref_blocks(t_new, t_ref, stop=True):
    """The reference's blocks in ``t_new``'s leg order, keyed like ``t_new``.

    ``stop=False`` keeps the reference differentiable (the #1136 alignment,
    whose ``V`` depends on it, #1275); every other caller stops it.
    """
    new_labels = tuple(i.label for i in t_new.indices)
    ref_labels = tuple(i.label for i in t_ref.indices)
    perm = tuple(ref_labels.index(lab) for lab in new_labels)
    out = {}
    for key, blk, _pos in _bond_blocks(t_ref):
        new_key = None if key is None else tuple(key[p] for p in perm)
        blk = jnp.transpose(blk, perm)
        out[new_key] = jax.lax.stop_gradient(blk) if stop else blk
    return out
