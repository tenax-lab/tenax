"""Simple update with no stored bond spectrum (#882 Phase 2).

The defect class this module replaces is one defect wearing four issue
numbers.  Simple update stores each bond's Schmidt spectrum straight from the
SVD that produced it; an imaginary-time gate is **non-unitary**, so a gate on
any *other* bond invalidates that spectrum, and every subsequent step then
divides out and re-absorbs a number that is no longer the state's.  #667 (the
bond carried ``lambda**1.5``), #851 (two stored spectra for four inequivalent
bonds, so ``steps % 4`` chose the answer), #865 (a pinned per-sector layout
made the SVD discard the *largest* singular value) and #869 (a non-monotonic
D=3 energy) are all instances of it.

The rewrite's premise is that the storage goes away rather than the bugs being
fixed one at a time: :class:`_SUState` holds two site tensors in **absorbed
form** and has nowhere to put a spectrum, and each step re-derives the gauge
from the tensors themselves with
:func:`~tenax.algorithms.ipeps_gauge.gauge_fix`.  Vidal form exists only
transiently, inside one step, between the SVD and the ``sqrt(sigma)`` split
that immediately consumes it.

**"Absorbed form everywhere" is a statement about what is stored, not about
what the SVD is taken of**, and conflating the two cost this module a review
cycle.  The truncating SVD has to see the *Vidal* two-site tensor or it is not
a Schmidt decomposition and the subspace it keeps is not the state's;
:func:`_su_step` therefore reconstructs that tensor inside the step -- one more
``sqrt(lambda)`` on the six legs outside the bond, divided straight back out --
and its stage-2 note is the authority on why this is not the ``lambda**1.5``
re-absorb of #667.  Without it :func:`_su_evolve` reached the Heisenberg energy
on **0 of 9** (seed, D) cells and sat on the product state; with it, 5 of the
same 9 (``task-12-report.md``, ``task-10-reopen-report.md``).

Everything here is underscore-private for v1.  Nothing is exported from
``tenax/__init__.py`` and nothing is documented in ``README.md``: the public
entry point arrives in #882's Phase 4, once ``ipeps()`` is wired to it.
"""

from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from tenax.algorithms._tensor_utils import absorb_sqrt_singular_values
from tenax.algorithms.ipeps_gauge import gauge_fix
from tenax.contraction.contractor import contract, truncated_svd
from tenax.core._tensor_utils import scale_bond_axis
from tenax.core.tensor import SymmetricTensor, Tensor

#: Canonical leg order of a checkerboard site tensor, shared with
#: ``ipeps._wrap_as_dense_tensor`` and ``ipeps.heisenberg_u1sz_init_pair``.
_SITE_LABELS: tuple[str, ...] = ("u", "d", "l", "r", "phys")

#: The four virtual legs, in the same order.
_VIRTUAL_LEGS: tuple[str, ...] = ("u", "d", "l", "r")

#: Each bond as ``(IN end, OUT end)``, where an end is ``(site, leg)``.
#:
#: The **order within each entry is load-bearing twice over**, so it is written
#: here once and read three times below rather than re-derived at each use.
#:
#: *Geometry.*  The IN end is always the left/upper site of the pair, matching
#: ``ipeps_bp_gauge._BONDS`` and ``ipeps_simple_update._to_physical_pair``.  So
#: the IN end takes the gate's ``si`` leg and the OUT end takes ``sj``, which is
#: the convention every existing gate builder in this tree assumes.
#:
#: *Flow.*  ``r`` and ``d`` are ``IN`` and ``l`` and ``u`` are ``OUT`` in the
#: shipped iPEPS convention (``ipeps._wrap_as_dense_tensor``), and
#: :func:`~tenax.linalg.svd` stamps ``OUT`` on ``U``'s new leg and ``IN`` on
#: ``Vh``'s -- always, on both the dense and the block-sparse path.  Putting the
#: OUT end on the ``U`` side therefore reproduces the caller's own flows with no
#: flip anywhere, which is what keeps a whole run to **one** treedef and hence
#: one compile of the traced gauge; see :func:`_su_step`'s *Performance* note.
_BOND_ENDS: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "h_AB": (("A", "r"), ("B", "l")),
    "h_BA": (("B", "r"), ("A", "l")),
    "v_AB": (("A", "d"), ("B", "u")),
    "v_BA": (("B", "d"), ("A", "u")),
}

#: The four bonds in the order one cycle visits them.
#:
#: Deliberately the phase order
#: ``ipeps_simple_update._simple_update_checkerboard_sweep`` already ships --
#: ``phase 0: h_AB, 1: v_AB, 2: h_BA, 3: v_BA`` -- so that Phase 4 can re-point
#: ``ipeps()`` at :func:`_su_evolve` without also re-timing the Trotter
#: ordering underneath it.  Any permutation covering all four is as valid a
#: second-order-free Trotter split, and the difference is small but real:
#: measured, ``(h_AB, h_BA, v_AB, v_BA)`` lands 4.93e-04 from this order after
#: four dense ``D=3`` steps at ``dt=0.05`` (with the asymmetric gate
#: ``tests/test_ipeps_su.py``'s ``_asymmetric_hamiltonian`` builds), against
#: 4.35e-02 to 6.44e-02 for evolving any *single* bond four times.  Both figures
#: were re-measured for #882's final review; the previous 4.4e-04 and
#: "4.5e-02 to 6.2e-02" were close but neither reproduced.  So the order is
#: worth pinning by assertion
#: (``test_su_evolve_visits_four_distinct_bonds_per_cycle`` writes it out
#: independently) and is not worth trying to detect from the state.
#:
#: Alternating the two orientations rather than doing both horizontals first is
#: not arbitrary either: it is what makes the *partial* cycles interesting.
#: ``steps=2`` under this order has evolved one horizontal and one vertical
#: bond, so the state is not dimerised along an axis the way ``h_AB, h_BA``
#: would leave it (#667's shape).
_SU_CYCLE: tuple[str, ...] = ("h_AB", "v_AB", "h_BA", "v_BA")

#: ``(site, leg) -> bond``, all eight virtual legs, **derived** from
#: :data:`_BOND_ENDS` rather than written out a second time.
#:
#: This is the same map ``ipeps_bp_gauge._BOND_OF`` carries, and that is the
#: point of deriving it: a hand-written copy would be a second table to keep in
#: step with the first, which is the duplication #882 Task 11 was corrected for.
#: :func:`_su_step` reads it to find which weight sits on each of the six
#: **outer** legs of a bond's two sites.
_BOND_OF_LEG: dict[tuple[str, str], str] = {
    (site, leg): bond for bond, ends in _BOND_ENDS.items() for site, leg in ends
}

#: Relative floor below which a bond weight is treated as an unused direction.
#: Matches ``_tensor_utils.safe_inv_lambda``'s default and
#: ``absorb_sqrt_singular_values``' own guard in spirit: an entry this far below
#: the leading weight carries no state, and inverting it would turn a zero into
#: an ``inf`` rather than projecting it out.
_WEIGHT_RTOL = 1e-12

#: Working labels, ``__``-prefixed so they cannot collide with a site leg
#: (``u``, ``d``, ``l``, ``r``, ``phys``) or a gate leg (``si``, ``sj``,
#: ``si_out``, ``sj_out``).
_SHARED = "__shared"
_NEW_BOND = "__bond_new"


def _sqrt_and_inv_sqrt(lam) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(sqrt(lam), 1/sqrt(lam))`` under one shared mask, backward-safe.

    :func:`_su_step` multiplies six outer legs by the first and divides the
    same six by the second, so the two have to agree about which entries are
    "there" -- one mask computed once, used twice, rather than two thresholds
    that could disagree by a rounding.

    **At ``lam == 0`` the pair is ``(0, 0)`` and the round trip is exact; below
    the relative floor it is lossy, by an amount bounded by ``lam`` itself.**
    The two halves of that sentence are different claims and an earlier version
    of this docstring made only the first, which is the stronger one:

    * *At exactly zero* the direction really is returned untouched.  The pair
      handed to :func:`_su_step` is in *absorbed* form, so it already carries
      ``sqrt(lam) == 0`` on that slice and the slice is identically zero before
      this function is reached; multiplying it by 0 and then by the
      pseudo-inverse 0 returns the same zero.
    * *Between zero and the floor* -- ``0 < lam <= _WEIGHT_RTOL * max(lam)`` --
      the slice is **not** zero (it carries ``sqrt(lam)``, around ``1e-6``
      relative at the threshold) and the mask deletes it.  That is a real loss,
      and it is bounded by the weight being dropped.  Measured on a pair whose
      third virtual direction is starved by a factor ``eps`` on all four legs
      of both sites, full-rank ``h_AB`` step against an independently gated
      torus::

          eps=1e-03  lam3/lam1=5.9e-07   step vs gated  9.774e-15
          eps=1e-05  lam3/lam1=5.9e-11   step vs gated  1.482e-14
          eps=1e-06  lam3/lam1=5.9e-13   step vs gated  1.426e-12  <- under the floor
          eps=1e-07  lam3/lam1=5.7e-15   step vs gated  2.142e-14
          eps=0      lam3/lam1=0         step vs gated  2.390e-15

      The peak sits right at the threshold and falls away again below it,
      because the direction being deleted is itself vanishing.  **Its margin
      against the ``1e-11`` gates in this module's tests is 7.0x -- 0.85 orders,
      not three**, which an earlier version of this sentence claimed.  That is
      thin enough to be worth knowing about the first time the cell goes flaky
      on another platform, and it is the narrowest headroom any assertion in
      this module runs on.
      ``test_su_step_survives_a_bond_direction_the_state_does_not_use``
      exercises the ``eps=1e-06`` row as well as the exact zero, so the lossy
      case is pinned rather than only described.

    The alternative -- a true ``1/sqrt(lam)`` -- turns the exact zero into
    ``0 * inf == nan``, which is the ``1/(lam + eps)`` amplification
    ``safe_inv_lambda`` exists to avoid.

    Backward-safe by the standard double-``where``: the inner ``where`` keeps
    the ``sqrt`` argument at 1.0 on masked entries so the adjoint
    ``0.5/sqrt(s)`` is finite there, and the outer ``where`` zeroes both the
    value and the cotangent.  A bare ``jnp.sqrt`` has an ``inf`` VJP at zero,
    which is #789's shape and the reason
    :func:`~tenax.algorithms._tensor_utils.absorb_sqrt_singular_values` exists.
    Nothing here is differentiated yet; the point is that it stays safe when
    something is.
    """
    lam = jnp.asarray(lam)
    keep = lam > _WEIGHT_RTOL * jnp.max(lam)
    safe = jnp.where(keep, lam, 1.0)
    root = jnp.sqrt(safe)
    return jnp.where(keep, root, 0.0), jnp.where(keep, 1.0 / root, 0.0)


@dataclass(frozen=True)
class _SUState:
    """An iPEPS checkerboard pair in absorbed form.

    Absorbed form means each bond's weight is already split ``sqrt(lambda)``
    into both of its ends, so ``A`` and ``B`` together **are** the
    wavefunction -- not one factor of it.  That is the same convention
    :func:`~tenax.algorithms.ipeps_gauge.gauge_fix` takes and returns, which is
    what lets a step hand its output straight to the next step's gauge.

    There is deliberately nowhere to store a bond spectrum.  An imaginary-time
    gate is non-unitary, so a spectrum cached on one bond is invalidated by a
    gate on any other, and every defect this module replaces was a defect in
    exactly that storage (#667, #851, #865, #869).  This is a *new* type rather
    than the existing iPEPS container with its lambda fields removed (#882
    §9.2): a type that used to have them invites them back the first time
    something wants to cache a spectrum, and the old container keeps its
    lambdas legitimately for the real-time path, where a unitary gate leaves
    the other bonds' spectra alone.

    ``test_su_state_has_no_lambda_fields`` is that premise as an executable
    assertion.  Do not add a field to satisfy a caller; re-derive the spectrum
    with ``gauge_fix``, which returns it as a diagnostic.
    """

    A: Tensor
    B: Tensor

    @classmethod
    def from_pair(cls, A: Tensor, B: Tensor) -> _SUState:
        """Build a state from an **absorbed-form** pair, checking its labels.

        The label check is the only validation available: absorbed form is a
        claim about how the bond weights are distributed between two tensors,
        and no property of the two tensors alone can distinguish it from Vidal
        form.  What this does catch is a pair with a leg named ``left`` or
        ``phys_B``, or a 4-leg tensor, i.e. the mistakes that would otherwise
        surface several frames deep inside a ``contract``.

        **The pair is canonicalised to** ``_SITE_LABELS`` **here**, so every
        state in this module carries one axis order and ``_su_step`` has one
        order to return.  Accepting any order and then silently returning a
        different one was the earlier behaviour, and it made ``_su_step``'s
        "same leg order" promise true only for callers who happened to pass the
        canonical order already -- measured, a pair handed in as
        ``('phys', 'r', 'u', 'l', 'd')`` came back ``('u', 'd', 'l', 'r',
        'phys')``.  Canonicalising at construction is the cheaper of the two
        repairs: axis order is part of a pytree's structure, so one order for
        every state is also what keeps the traced ``gauge_fix`` from
        recompiling (see :func:`_reorder`).

        Args:
            A, B: Absorbed-form site tensors, labels ``(u, d, l, r, phys)`` in
                  any order.  The order is not preserved: see above.

        Returns:
            The state, with both tensors in ``_SITE_LABELS`` order.

        Raises:
            ValueError: if either tensor's label set is not
                ``{u, d, l, r, phys}``.
        """
        for name, t in (("A", A), ("B", B)):
            labels = set(t.labels())
            if labels != set(_SITE_LABELS):
                raise ValueError(
                    f"{name} must be a checkerboard site tensor with labels "
                    f"{set(_SITE_LABELS)}; got {sorted(labels)}.  This type "
                    f"holds the pair in absorbed form -- the site tensors "
                    f"alone, with every bond weight already split into both "
                    f"of its ends."
                )
        return cls(A=_reorder(A, _SITE_LABELS), B=_reorder(B, _SITE_LABELS))

    @property
    def max_D(self) -> int:
        """The largest virtual bond dimension in the pair.

        Read off both tensors and all four virtual legs rather than off ``A.r``
        alone, because the four bonds are **not** constrained to share a
        dimension: a truncation to ``max_D`` on one bond leaves the other three
        as they were, and on the block-sparse path a bond's per-sector layout
        moves under truncation too.  ``phys`` is excluded -- it is not a bond.
        """
        return max(
            t.indices[t.labels().index(leg)].dim
            for t in (self.A, self.B)
            for leg in _VIRTUAL_LEGS
        )


def _reorder(t: Tensor, labels: tuple[str, ...]) -> Tensor:
    """Restore ``labels`` as the axis order.

    ``contract`` and :func:`~tenax.linalg.svd` both return legs in their own
    order.  Everything here is label-driven and does not care, but the axis
    order is part of a pytree's structure, so a step that returned a different
    one each time would recompile the traced gauge on every call.

    Via :meth:`~tenax.core.tensor.Tensor.permute_legs`, **not**
    ``transpose``: ``contract`` applies no Koszul signs (#555), so a signed
    undo of its internal ordering would stamp a block-dependent sign onto
    every fermionic tensor passing through -- see #994 and the twin
    ``_reorder`` in ``ipeps_bp_gauge.py``, where the resulting gauge error
    was measured at 116x the planar witness floor.
    """
    current = t.labels()
    if current == labels:
        return t
    return t.permute_legs(tuple(current.index(lab) for lab in labels))


def _unit_scale(t: Tensor) -> Tensor:
    """``t / max|t|``, or ``t`` itself when it is all zero (#964).

    Max-abs, not the Frobenius norm, for the reason ``ipeps_bp_gauge._rescale``
    gives: it is representable wherever ``t`` is.
    """
    m = t.max_abs()
    return t * (1.0 / jnp.where(m > 0, m, 1.0))


def _check_gate_matches_ket(gate: Tensor, site: Tensor) -> None:
    """Refuse a gate whose input legs would mis-pair with ``site``'s ``phys``.

    ``contract`` pairs block-sparse legs **by charge value** and dense legs by
    position, and the one convention on which the two provably coincide is
    *opposite flows with element-wise equal charges* -- what ``bar()`` and
    ``flip_flow()`` produce, and what ``contractor._leg_pairing_fault``
    documents as "the convention the block matching implements" (#834).  So the
    gate's ``si``/``sj`` must carry the opposite flow to ``phys`` and the same
    charge array.  ``_make_trotter_gate_tensor(..., site_tensor=A)`` builds
    exactly that.

    Every failure here is **silent** if it reaches ``contract``, which is why
    it is checked rather than trusted:

    * ``si``/``sj`` with the **same** flow as ``phys`` -- what the builder made
      before #889.  Each product block lands on ``Q_theta - 2 (q_si + q_sj)``,
      so every ``q_si + q_sj != 0`` sector is dropped: on
      ``heisenberg_u1sz_init_pair(D=3)`` at ``dt=0.05`` the step-0 singular
      values came out ``6.378, 4.611, 4.183`` against the dense
      ``10.832, 7.578, 4.546``.  ``_leg_pairing_fault`` does not flag it
      (same flows with equal charges is its early ``return None``).  This
      module used to flip such a gate (``_align_gate_to_ket``); with the
      builder fixed, a gate that still needs the flip was built by hand, and
      refusing it says where.
    * ``si`` and ``sj`` on different flows: no single flip aligns both.
    * ``si``/``sj`` charges a permutation of ``phys``'s: block matching goes
      by charge value, so the wrong physical basis states contract together
      and the result is a plausible number.

    Args:
        gate: Two-site gate, labels ``(si, sj, si_out, sj_out)``.
        site: A site tensor of the pair the gate will act on.

    Raises:
        ValueError: on any of the three mismatches above.

            ``site`` is one tensor and both gate legs are checked against
            *its* ``phys``.  :func:`_su_step` -- the only caller in ``src`` --
            passes ``pair[site_i]``, so the gate's ``sj``, which acts on
            ``site_j``, is never checked against ``site_j``'s own ``phys``
            charges.  Harmless for every pair this module is used with, since
            A and B share a physical index there; it is stated because the
            sentence above reads like a two-site validation and it is not.
    """
    phys = site.indices[site.labels().index("phys")]
    labels = gate.labels()
    si = gate.indices[labels.index("si")]
    sj = gate.indices[labels.index("sj")]
    if si.flow != sj.flow:
        raise ValueError(
            f"gate legs si ({si.flow.name}) and sj ({sj.flow.name}) must carry "
            f"the same flow; both contract against a site's phys leg, so no "
            f"single flip can align both."
        )
    if si.flow == phys.flow:
        raise ValueError(
            f"gate legs si/sj are {si.flow.name}, the same flow as the site's "
            f"phys leg; they must be dual to it, or block-sparse contraction "
            f"drops every charged sector without raising (#889).  Build the "
            f"gate with ``_make_trotter_gate_tensor(..., site_tensor=A)``."
        )
    for name, idx in (("si", si), ("sj", sj)):
        if not np.array_equal(np.asarray(idx.charges), np.asarray(phys.charges)):
            raise ValueError(
                f"gate leg {name} carries charges {list(np.asarray(idx.charges))} "
                f"but the site's phys leg carries "
                f"{list(np.asarray(phys.charges))}.  Block matching pairs by "
                f"charge value, so this would contract the wrong physical "
                f"basis states together without raising.  Build the gate with "
                f"``_make_trotter_gate_tensor(..., site_tensor=A)``."
            )


def _su_step(state: _SUState, gate: Tensor, max_D: int, bond: str) -> _SUState:
    """One simple-update step on one bond: gauge, gate, truncate.

    No lambda enters and none leaves.  The gauge is re-derived from the pair at
    the start of every step because the previous step's gate invalidated it --
    that is the cadence, and it is not a tunable (#882 §2).

    The five stages:

    1. :func:`~tenax.algorithms.ipeps_gauge.gauge_fix` on the pair.  It takes
       and returns **absorbed form**, and the ``BondWeights`` it also returns
       are the BP fixed-point spectrum *already absorbed into that pair*.  They
       are **not absorbed into it again**.  Doing that puts ``lambda**2`` on
       every bond -- ``absorb_weights`` splits ``sqrt(lambda)`` into each of a
       bond's two ends, so a second pass over a pair that already carries
       ``lambda`` doubles it -- and it has shipped on this very function once
       already.  (**Not** ``lambda**1.5``, which is the power #667 itself wore
       and is a different arithmetic: there ``Gamma`` kept a *single*
       ``sqrt(sigma)`` from its own SVD while the same ``sigma`` was stored as
       ``lambda`` and re-absorbed in full on the next sweep, so the bond carried
       ``sqrt(sigma) * sigma``.  The two are the same *class* of mistake --
       weighting a bond more than once -- at two different powers, and this
       module's docstrings kept them straight only after a review caught them
       being used interchangeably.)  Measured *here*,
       re-absorbing them inside this function moves the stepped state by
       2.7e-01 (dense ``h_AB`` and ``h_BA``) and 2.8e-01 (``v_AB``, ``v_BA``),
       independently reproduced at 2.663e-01.  (``gauge_fix``'s own docstring
       quotes 9.0e-02 to 8.4e-01 for the same mistake; that is Phase 1's
       measurement of re-absorbing at *its* boundary, on a range of pairs, and
       is not a number about this function.)
    2. Multiply each of the **six outer legs** by one more ``sqrt(lambda)``,
       from stage 1's weights.  Read the next block before changing this.
    3. Contract the two sites sharing ``bond`` across it, and apply ``gate`` to
       the two open physical legs (see :func:`_check_gate_matches_ket` for why
       the gate's flows are checked first).
    4. Truncated SVD of the result across the same bond, keeping at most
       ``max_D`` singular values, with ``base_charges=None``.
    5. Split ``sqrt(sigma)`` into **both** factors and divide stage 2's six
       weights straight back out, so the pair comes back in absorbed form and
       the next step's gauge is exact on it.

    **Stage 2 is not stage 1's mistake, and the next reader will want to
    "correct" it back, so here is the difference in full.**  What makes an SVD
    of the two-site tensor a *Schmidt* decomposition is the Vidal canonical
    condition, ``sum_{legs != k} Gamma (prod_{i != k} lambda_i**2) Gamma* =
    I_k`` -- with the **square** on the outer legs.  An absorbed pair supplies
    only ``lambda**1`` of that (``sqrt`` from the ket, ``sqrt`` from the bra),
    so the environment of the absorbed two-site tensor is *not* the identity,
    its singular vectors are *not* Schmidt vectors, and truncating it keeps the
    wrong subspace.  The truncation itself is executed perfectly; it is optimal
    for the wrong tensor.

    The two operations differ in *which legs* they touch and in *whether they
    are undone*:

    ===================  =========================  ======================
    ..                   re-absorbing stage 1's     stage 2
                         weights (#667's class)
    ===================  =========================  ======================
    legs touched         all eight, the bond        the six **outer** legs
                         being updated included     only
    net power on bond    ``lambda**2``              ``lambda**1``, i.e.
                                                    unchanged
    undone afterwards    no                         yes, exactly, stage 5
    effect on the state  2.7e-01                    1.3e-15 to 2.4e-15
    ===================  =========================  ======================

    (``lambda**2`` for *this* operation; #667 as shipped wore ``lambda**1.5``,
    for the reason stage 1 spells out.  Quoting either number for the other is
    the mistake this parenthesis exists to stop.)

    So this is a within-step change of basis, exactly reversed, and the last
    row is the check that says so: at full rank the SVD keeps everything, only
    the basis can differ, and the weighted and unweighted routes produce the
    same state to **1.3e-15 to 2.4e-15** on the four bonds (dense ``D=3``,
    ``dt=0.05``, torus reading).  Truncate the same two routes to ``D`` and they
    part company by 3.8e-03 to 5.2e-03 in one step -- the basis is all that
    changed, and the basis is what truncation is *for*.

    Measured, dense ``D=3``, ``dt=0.05``, four bonds x three seeds: the
    truncation error this step incurs against the best achievable for that bond
    goes from **1.0048-1.0234x** without stage 2 to **1.000000x on all twelve**
    with it.  1-2% a step compounds over 800 steps into the difference between
    -0.6589 and the product state, which is what
    ``task-12-report.md``'s 0-of-9 acceptance sweep was measuring.
    ``test_su_step_truncates_in_the_state_s_own_basis`` is that ratio as a
    guard.  Its reference is Eckart-Young rather than anything this function
    computes -- but it shares the *metric* with stage 2, since the test builds
    its ``theta`` by the same "one more ``sqrt(lambda)`` on the six outer legs"
    prescription, so a wrong prescription would read 1.000000 on both sides.
    What certifies the prescription itself is
    ``test_the_vidal_metric_matches_a_spectrum_derived_outside_tenax``, which
    checks it on a **chain**, where BP is exact, against transfer-matrix fixed
    points computed in Python ``decimal`` importing nothing from tenax: the
    prescription lands 2.1e-08 - 1.9e-07 from those numbers and the two
    neighbouring powers (``lambda**0``, ``lambda**2``) land 1.4e-02 - 2.2e-01
    away.

    Each of the six outer legs belongs to one of the *other three* bonds, so
    each of those three weights is used twice; :data:`_BOND_OF_LEG` derives the
    map from :data:`_BOND_ENDS` rather than restating it.

    ``base_charges=None`` is not an omission.  It is what
    ``ipeps_simple_update._truncation_base_charges`` already returns for dense
    and bosonic-symmetric legs, and imposing the pin is #865: pinned per-sector
    keep counts made the SVD keep ``[4.611, 1.428, 0.159]`` where the top three
    of that same ``theta`` were ``[6.378, 4.611, 4.183]`` -- discarding the
    **largest** singular value and retaining 25.6% of the weight against an
    optimal 87.0%, at step 0.  (Those six numbers were taken on the
    mis-wired gate of #889, now fixed.  On the aligned ``theta``,
    ``[10.832, 7.578, 4.546]``, the pin is inert at dt=0.05 and 0.5 and keeps
    0.568 of the weight against 0.645 at dt=2.0; see
    ``_truncation_base_charges``.  The conclusion is unaffected: the pin can
    only discard weight.)  Only the fermionic
    single-site path needs the pin, and this module is bosonic (#882 Phase 2).

    ``sqrt`` comes from
    :func:`~tenax.algorithms._tensor_utils.absorb_sqrt_singular_values`, which
    carries a backward-safe guard.  A bare ``jnp.sqrt`` -- what
    ``ipeps_simple_update._to_physical_tensor`` uses -- has adjoint
    ``0.5/sqrt(s)``, i.e. ``+inf`` at ``s == 0``, which is #789's NaN-VJP shape.
    Nothing here is differentiated yet; the point is that it stays safe when
    something is.

    Stages 2 and 5 use :func:`_sqrt_and_inv_sqrt` for the same reason, and the
    **division is the dangerous half**: ``1/sqrt(lambda)`` blows up on a small
    weight where ``sqrt(lambda)`` merely shrinks.  Both roots come out of one
    masked call, so multiply and divide agree about which entries exist, and at
    ``lambda -> 0`` both are 0 -- which round-trips a zero slice back to itself
    rather than to ``0 * inf == nan``.  See that function for why the slice is
    already zero when it gets there.

    The pair is rescaled to max-abs 1 right after ``gauge_fix`` (#964).  An
    overall scale is not observable, but it must not drift: ``gauge_fix``
    rescales only its *internal* Gamma (``ipeps_bp_gauge._prepare`` and every
    sweep), and the absorbed pair it returns has whatever scale the gauge
    left -- measured 0.25 -> 3.3e-13 and 4e-7 -> 1e-33 on the D=3 seed-2
    start.  Unrescaled, theta's singular values reached ~1e-67 by the third
    step, under :func:`absorb_sqrt_singular_values`'s absolute floor
    (``1e-14 * 1e-30``), and the pair became exactly zero.  The output itself
    is not renormalised; the next step's rescale absorbs its scale.

    Args:
        state: The pair, in absorbed form.
        gate:  Two-site gate, labels ``(si, sj, si_out, sj_out)``.  ``si`` acts
               on the bond's left/upper site and ``sj`` on its right/lower one.
        max_D: Cap on the updated bond's dimension after truncation.
        bond:  One of ``"h_AB"``, ``"h_BA"``, ``"v_AB"``, ``"v_BA"``.

    Returns:
        A new :class:`_SUState`, in absorbed form, with the same leg labels,
        flows and dimensions as the input, and its axis order -- which is
        ``_SITE_LABELS`` for both, because :meth:`_SUState.from_pair`
        canonicalises on construction and every state reaching here has been
        through it.  This used to be phrased as "the same leg order as the
        input", which was false for a caller who passed a permuted pair.

        **Not the same per-leg charge layout**, and the way it moves is the
        opposite of what one would guess.  The *updated* bond keeps its layout;
        every *untouched* virtual leg is permuted, by the internal
        ``gauge_fix``, which derives each leg afresh from its own
        ``eigh``/``svd``.  Measured, symmetric ``D=3``, one ``h_AB`` step::

            A.u  (0,1,-1) -> (-1,0,1)   changed    A.r  (0,1,-1) -> (0,1,-1)
            A.d  (0,1,-1) -> (-1,0,1)   changed    B.l  (0,1,-1) -> (0,1,-1)
            A.l  (0,1,-1) -> ( 1,-1,0)  changed    B.r  (0,1,-1) -> ( 1,-1,0)

        The *multiset* is preserved on every leg, so no sector is created or
        lost, ``phys`` is stable at ``(1,-1)`` so a gate built once from the
        initial pair stays valid, and the layout settles after the first call,
        so there is no churn.  What it does mean is that **a stepped tensor and
        a freshly built one must not be paired on a shared bond**:
        ``A_stepped.l = (1,-1,0)`` against ``B_fresh.r = (0,1,-1)`` is #834's
        silent mis-pairing, since block matching goes by charge value and dense
        contraction by position.  Evolve both sites of a pair together, which
        is what ``_su_step`` and the evolve loop above it do.

    Raises:
        ValueError: if ``bond`` is not one of the four, or if ``gate``'s input
            legs do not match the site's ``phys`` leg (see
            :func:`_check_gate_matches_ket`).

    Warns:
        RuntimeWarning: if the internal ``gauge_fix`` did not converge.  The
            gauge sets the basis the truncation is taken in, so a failed solve
            does not raise anything and does not corrupt the state -- it
            quietly costs truncation quality on *every* step of a run.

            **The current census is zero**, measured: one ``-m slow`` pass of
            this module's two test files emits none of these warnings
            (``-W always -rw``; pytest prints a warnings count in its summary
            line whenever there is one, and there is none).  *Historically* the
            same pass emitted **3339**, 41 of them from cells reporting green,
            and that was cited here as a live property -- it was an artefact of
            the acceptance runs starting from a maximally entangled pair, and
            it went to zero when they switched to a near-product start.  The
            hazard is still real and still unwatched: nothing counts these
            warnings, so if the census ever leaves zero no test will say so.
            (An earlier version of this
            note cited "with the gate's flows left unaligned, BP hit
            ``max_iter=100`` at residual 1.399e-01 on a symmetric ``v_BA``
            step".  #882's final review measured that mutation on all six cells
            of ``test_su_step_output_can_still_be_gauged`` and every one
            converges, so the citation is withdrawn: the internal ``gauge_fix``
            runs before the gate is used and no gate change can move it.)  #870
            is the standing reason to distrust a silent BP: there, a residual
            falling monotonically to 9.8e-12 certified a state that had already
            gone to zero.

    Note:
        ``max_D`` may differ from the pair's current bond dimension: this
        function then re-sizes only the bond it updates, and leaves a
        non-uniform pair.  :func:`_su_evolve` accepts that only over whole
        cycles, which re-size every bond and land on the same state as a fresh
        run at the new ``D`` (measured; see :func:`_require_uniform_bonds`,
        #897).  This works since #887, which made ``gauge_fix`` size each of
        the four bonds from its own leg; before it, the next step on a
        non-uniform pair raised inside ``absorb_weights``.

    Performance:
        ``gauge_fix`` is called at its **default** ``tol=1e-6``.  That buys
        about seven digits, not fifteen -- measured, the weights land ~2.2e-07
        from exact in 14 sweeps, against ~1.8e-15 in 33 sweeps at
        ``tol=1e-14``.  Since the weights are dropped here, the only thing the
        tolerance affects is how close the truncation *basis* is to the true BP
        fixed point, and #882 §2 chose 1e-6 on cost grounds: Phase 1's perf gate
        is calibrated to it and closes at 379-391 ms against a 450 ms budget,
        so a tighter tolerance has ~50 ms of margin to spend and no measurement
        yet saying it is worth spending.

        The returned pair uses the same flow convention as the input -- see
        :data:`_BOND_ENDS` for how, and note that this is what makes a run
        compile once.  A pair's flow convention is part of the traced gauge's
        cache key, so alternating two conventions inside one run costs a second
        ~285 ms compile, which is most of the budget.
    """
    if bond not in _BOND_ENDS:
        raise ValueError(
            f"bond must be one of {sorted(_BOND_ENDS)}; got {bond!r}.  A "
            f"checkerboard unit cell has four inequivalent nearest-neighbour "
            f"bonds, not two -- evolving a subset leaves the state dimerised "
            f"(#667)."
        )

    # Absorbed form in, absorbed form out.  ``weights`` is **not** re-absorbed
    # into the pair -- see stage 1 above for what that costs -- but it is not
    # dropped either: stage 2 borrows the *other three* bonds' entries onto the
    # six outer legs for the duration of the SVD.  ``info`` is not a report
    # either -- it is the only thing that can tell a caller the truncation
    # basis was derived from a solve that never converged, so it is checked
    # rather than dropped (see *Warns*).
    A, B, weights, info = gauge_fix(state.A, state.B)
    # Unit scale, here and not only inside the BP solve (#964).  ``gauge_fix``
    # rescales *its internal* Gamma by max-abs every sweep, but the absorbed
    # pair it returns has whatever scale the gauge left: measured 0.25 -> 3e-13
    # and 4e-7 -> 1e-33 on one D=3 start.  Nothing renormalised it, so the
    # scale random-walked until theta's singular values (~1e-67) fell under
    # ``absorb_sqrt_singular_values``'s absolute floor (1e-14 * 1e-30) and the
    # pair became exactly zero.  An overall scale is not observable, so this
    # changes no physics.
    A, B = _unit_scale(A), _unit_scale(B)
    if not info.converged:
        warnings.warn(
            f"gauge_fix did not converge before the {bond} update: "
            f"{info.iterations} sweeps, residual {info.residual:.3e}.  The "
            f"truncation below is taken in the basis that solve left behind, "
            f"so this step's kept singular values are not the state's -- "
            f"silently, and on every step if the cause persists.",
            RuntimeWarning,
            stacklevel=2,
        )
    pair = {"A": A, "B": B}
    (site_i, leg_i), (site_j, leg_j) = _BOND_ENDS[bond]

    # --- into the Vidal metric, on the SIX OUTER LEGS only -------------------
    #
    # The one insertion that makes the SVD below a Schmidt decomposition; see
    # stage 2 of the docstring for why, and for why this is not #667.  ``outer``
    # is built from ``_BOND_ENDS`` via :data:`_BOND_OF_LEG`, so the bond-to-leg
    # map exists once in this module and the six legs cannot drift from the
    # four bonds.  ``inv`` is kept rather than recomputed: the multiply and the
    # divide must share one mask (see :func:`_sqrt_and_inv_sqrt`).
    roots: dict[str, tuple[jnp.ndarray, jnp.ndarray]] = {}
    outer: list[tuple[str, str, jnp.ndarray]] = []
    for site, on_bond in ((site_i, leg_i), (site_j, leg_j)):
        for leg in _VIRTUAL_LEGS:
            if leg == on_bond:
                continue
            # Six legs, but only *three* distinct weights: each of the other
            # three bonds owns two of them (``A.u``/``B.d`` are both ``v_BA``,
            # and so on).  Keyed by bond so the pair of roots is computed once,
            # which is the same de-duplication ``_BOND_OF_LEG`` exists for --
            # and it guarantees the two ends of a neighbouring bond are
            # weighted by byte-identical vectors rather than by two vectors
            # that agree.
            other = _BOND_OF_LEG[site, leg]
            if other not in roots:
                roots[other] = _sqrt_and_inv_sqrt(getattr(weights, other))
            root, inv_root = roots[other]
            pair[site] = scale_bond_axis(pair[site], leg, root)
            outer.append((site, leg, inv_root))

    def _rename(leg_on_bond: str, prefix: str, phys_label: str) -> dict[str, str]:
        renames = {lg: prefix + lg for lg in _VIRTUAL_LEGS if lg != leg_on_bond}
        renames[leg_on_bond] = _SHARED
        renames["phys"] = phys_label
        return renames

    ren_i = _rename(leg_i, "__i", "si")
    ren_j = _rename(leg_j, "__j", "sj")

    theta = contract(pair[site_j].relabels(ren_j), pair[site_i].relabels(ren_i))
    _check_gate_matches_ket(gate, pair[site_i])
    theta = contract(theta, gate)

    # ``U`` carries the OUT end of the bond and ``Vh`` the IN end, which is the
    # only grouping that reproduces the caller's flows; see ``_BOND_ENDS``.
    U, sigma, Vh, _sigma_full = truncated_svd(
        theta,
        left_labels=[ren_j[lg] for lg in _VIRTUAL_LEGS if lg != leg_j] + ["sj_out"],
        right_labels=[ren_i[lg] for lg in _VIRTUAL_LEGS if lg != leg_i] + ["si_out"],
        new_bond_label=_NEW_BOND,
        max_singular_values=max_D,
        base_charges=None,
    )
    F_j, F_i = absorb_sqrt_singular_values(U, sigma, Vh, _NEW_BOND)

    def _rebuild(F: Tensor, renames: dict[str, str], leg: str, phys: str) -> Tensor:
        # ``leg`` and ``"phys"`` are both excluded from the inverse map: the
        # SVD replaced the first with ``_NEW_BOND`` and the gate replaced the
        # second with ``si_out``/``sj_out``, so neither of their forward names
        # survives on ``F``.  Leaving them in worked -- ``relabels`` ignores a
        # key it does not find -- but it put two entries on ``"phys"`` and read
        # as though the gate's input leg were still there.
        back = {
            new: old for old, new in renames.items() if old != leg and old != "phys"
        }
        back[_NEW_BOND] = leg
        back[phys] = "phys"
        return _reorder(F.relabels(back), _SITE_LABELS)

    out = {
        site_j: _rebuild(F_j, ren_j, leg_j, "sj_out"),
        site_i: _rebuild(F_i, ren_i, leg_i, "si_out"),
    }

    # --- and straight back out again ----------------------------------------
    #
    # Exactly the six legs weighted above, by the inverse of exactly the vectors
    # used there.  What survives the round trip is the *basis* the SVD chose;
    # the state is returned to absorbed form, which is the convention
    # ``_SUState`` and ``gauge_fix`` share.  Measured at full rank, where the
    # SVD keeps everything and only the basis can differ: weighted and
    # unweighted routes agree to 1.3e-15 to 2.4e-15 on the four bonds
    # (1.294e-15, 2.420e-15, 1.778e-15, 1.908e-15 for h_AB, h_BA, v_AB,
    # v_BA; dense D=3, dt=0.05).  The `1.1e-15` this comment used to
    # carry was below the measured minimum -- the stage-2 table above has
    # always had the range right.
    for site, leg, inv_root in outer:
        out[site] = scale_bond_axis(out[site], leg, inv_root)

    return _SUState(A=out["A"], B=out["B"])


def _product_start(state: _SUState) -> _SUState:
    """A product-state start for :func:`_su_evolve`: one index kept per bond.

    Every bond keeps a single virtual index, on both of its ends, and the
    others are set to zero.  The bond dimension, labels, flows and blocks are
    unchanged, so the result is a valid ``max_D`` pair at Schmidt rank 1, and
    the gates build all of the entanglement.

    **Why (#869).**  From ``ipeps()``'s maximally random start the engine
    converges to the product state at ``D >= 4`` and stays there.  Measured,
    D=4 seed 0, rotated Heisenberg, dt=0.05: the collapsed site factorises
    as Neel (x) V (phys x virtual ``sigma_2/sigma_1`` = 0.009), and the bond
    spectrum ``[1, 0.61, 0.48, 0.36]`` belongs to V alone -- loop
    correlations in the virtual legs, which BP gauging cannot remove.  One
    gate adds the directions ``eps * s`` with ``eps = 0.025``, which truncation
    to D=4 discards.  That fixed point is stable for dt <= 0.3 and unstable
    for dt >= 0.4.  A rank-1 start has no V to trap the run.  Measured over
    seeds 0-3 at D=4 (800 steps, dt=0.05): this start reaches -0.667011 to
    -0.667012 on all four with no BP warning; damping the subleading
    directions by 0.3 failed on seed 1 (-0.658878, 796 warnings), and 60
    warm-up steps at dt=0.5 collapsed on seed 2.

    **Which index.**  Not index 0: on ``heisenberg_u1sz_init_pair`` every leg
    has charge 0 at index 0 and the physical charges are +-1, so keeping index
    0 everywhere leaves no allowed block and the pair is exactly zero.  The
    four indices are the ones that keep the most of the smaller of the two
    sites, ``min(|A_k|^2 / |A|^2, |B_k|^2 / |B|^2)``, over every stored entry
    of A.  On a U(1) pair with these flows, a nonzero rank-1 pair has opposite
    physical charges on A and B, so the start is Neel and never the
    ferromagnet, which the Heisenberg gate cannot entangle.

    The weights are read from the stored blocks (a dense tensor is one
    block), so the search costs the size of the stored data and never makes
    a symmetric site dense (#1313 review).

    Raises:
        ValueError: if no choice keeps both sites nonzero.
    """
    wA, nA = _entry_weights(state.A)
    wB, nB = _entry_weights(state.B)
    if nA == 0.0 or nB == 0.0:
        raise ValueError("_product_start: a site tensor of the input is zero.")
    a_bonds = [_BOND_OF_LEG["A", leg] for leg in _VIRTUAL_LEGS]
    b_bonds = [_BOND_OF_LEG["B", leg] for leg in _VIRTUAL_LEGS]
    best, best_choice = 0.0, None
    for ka in sorted(wA):
        choice = dict(zip(a_bonds, ka))
        kb = tuple(choice[b] for b in b_bonds)
        score = min(wA[ka] / nA, wB.get(kb, 0.0) / nB)
        if score > best:
            best, best_choice = score, choice
    if best_choice is None:
        raise ValueError(
            "_product_start: every choice of one index per bond leaves a site "
            "at zero, so the pair has no product-state component."
        )
    out = {"A": state.A, "B": state.B}
    for (site, leg), bond in _BOND_OF_LEG.items():
        dim = out[site].indices[out[site].labels().index(leg)].dim
        mask = jnp.zeros(dim).at[best_choice[bond]].set(1.0)
        out[site] = scale_bond_axis(out[site], leg, mask)
    return _SUState.from_pair(out["A"], out["B"])


def _entry_weights(t: Tensor) -> tuple[dict[tuple[int, ...], float], float]:
    """``sum_phys |t|^2`` per virtual index tuple ``(u, d, l, r)``, and ``|t|^2``.

    Read block by block: within a block, the j-th local index on a leg is the
    j-th occurrence of the block's charge in that leg's charges.  Only
    nonzero entries are kept.
    """
    labels = t.labels()
    virt = [labels.index(leg) for leg in _VIRTUAL_LEGS]
    phys = labels.index("phys")
    if isinstance(t, SymmetricTensor):
        charges = [np.asarray(ix.charges) for ix in t.indices]
        items = []
        for key, block in t.blocks.items():
            pos = [np.nonzero(charges[ax] == key[ax])[0] for ax in range(len(key))]
            items.append((pos, np.asarray(block)))
    else:
        a = np.asarray(t.todense())
        items = [([np.arange(n) for n in a.shape], a)]
    weights: dict[tuple[int, ...], float] = {}
    total = 0.0
    for pos, block in items:
        w = np.sum(np.abs(block) ** 2, axis=phys)
        # ``w`` keeps the virtual axes in label order, without ``phys``.
        order = [ax for ax in range(block.ndim) if ax != phys]
        perm = [order.index(ax) for ax in virt]
        w = np.transpose(w, perm)
        for local in zip(*np.nonzero(w)):
            k = tuple(int(pos[ax][i]) for ax, i in zip(virt, local))
            weights[k] = weights.get(k, 0.0) + float(w[local])
        total += float(np.sum(w))
    return weights, total


def _bond_dims(state: _SUState) -> dict[str, int]:
    """Every virtual leg's dimension, keyed ``"<bond>@<site>.<leg>"``.

    **Both** ends of each bond, i.e. all eight virtual legs, not the four ``IN``
    ends.  For a working :func:`_su_step` the two ends of a bond cannot disagree
    -- they come out of one SVD -- so reading one end would be sound *for the
    real step*.  But the only thing this feeds is a check on whether a step
    misbehaved, and a step that misbehaved on an ``OUT`` end alone is precisely
    the case a four-leg read would wave through.  Eight metadata reads cost
    nothing; scoping the check to the failures one already believes cannot
    happen is how a guard ends up unable to fail.
    """
    pair = {"A": state.A, "B": state.B}
    dims = {}
    for bond, ends in _BOND_ENDS.items():
        for site, leg in ends:
            t = pair[site]
            dims[f"{bond}@{site}.{leg}"] = t.indices[t.labels().index(leg)].dim
    return dims


def _require_uniform_bonds(state: _SUState, max_D: int, where: str) -> None:
    """Refuse a pair whose four bonds are not all at ``max_D``.

    **Why a mixed pair can be stepped at all.**  Before #887, ``gauge_fix`` read one ``D_h`` off ``A.r`` and one ``D_v`` off
    ``A.d`` and handed each to *both* bonds of that orientation
    (``ipeps_gauge._identity_weights``), so a pair whose two horizontal bonds
    differed genuinely could not be gauged, and a mixed pair was unreachable
    except by crashing.  #887 changed ``_identity_weights`` to
    size each of the four bonds from its own leg, and that mechanism is gone.
    Measured post-#887 (dense, ``D=3``, bypassing this guard by calling
    :func:`_su_step` directly, cycling ``h_AB``, ``v_AB``, ``h_BA``,
    ``v_BA``)::

        _identity_weights on {h_AB: 4, rest: 3}  -> {h_AB: 4, h_BA: 3,
                                                       v_AB: 3, v_BA: 3}
        gauge_fix on that pair                   -> converged=True,
                                                       15 iterations,
                                                       residual 6.387e-07
        max_D=2 (shrink) from D=3                -> all four steps complete,
                                                       uniform at 2
        max_D=4 (grow)   from D=3                -> all four steps complete,
                                                       uniform at 4

    **And the result is correct (#897), measured.**  Dense ``D=3`` seed 0
    (``_low_entanglement_state``), rotated Heisenberg, evolved 1600 steps at
    ``D=3`` (E = -0.662839), then 1600 more at the new ``max_D`` with the guard
    bypassed, against a fresh 1600-step run at that ``D`` (CTM at ``chi=24``
    for ``D=4``, ``16`` for ``D=2``)::

        D=3 -> 4   E = -0.667012 both   dE = -1.0e-14   all four spectra equal
        D=3 -> 2   E = -0.658880 both   dE = +4.4e-16   to five decimals

    So :func:`_su_evolve` accepts a pair at another ``D`` and re-dimensions
    it, on one condition: ``steps`` is a positive multiple of four, so the
    run ends on a whole cycle and every bond has been re-sized.  This guard
    now enforces only that: it refuses the input when the condition fails,
    and checks the pair at the end of every cycle.  Mid-cycle, a
    re-dimensioning run checks only the bond the step updated
    (:func:`_require_bond_at`).  Measured on one seed and one model; it is a
    whole-cycle rule, not a proof for every pair.

    The shipped engine cannot do this, and #887 did not change that,
    since ``ipeps_simple_update.py`` never calls ``ipeps_gauge``: measured this
    session (dense, ``D=3``), ``_simple_update_checkerboard_sweep`` at its
    **default** ``independent_bonds=False`` still raises a reshape
    ``TypeError`` at step index 1 for ``max_D != D`` in either direction, and
    completes all four steps under the non-default
    ``su_independent_bond_lambdas=True`` -- where four independent stored
    spectra mean no gauge is ever re-derived from a non-uniform pair -- which
    is the storage #882 deletes.

    Args:
        state:  The pair to check.
        max_D:  The dimension every virtual bond must already have.
        where:  Human-readable position, used in the message only.

    Raises:
        ValueError: if any virtual leg is not at ``max_D``.
    """
    dims = _bond_dims(state)
    off = {leg: d for leg, d in dims.items() if d != max_D}
    if off:
        raise ValueError(
            f"_su_evolve needs all four bonds at max_D={max_D}, but {where} "
            f"carries {dims} -- off on {off}.  A pair at another D can be "
            f"re-dimensioned to max_D, but only over whole cycles: steps must "
            f"then be a positive multiple of {len(_SU_CYCLE)}, so that every "
            f"bond is re-sized (#897)."
        )


def _require_bond_at(state: _SUState, bond: str, max_D: int, where: str) -> None:
    """Refuse a step that left the bond it updated at a dimension other than
    ``max_D``.  The mid-cycle form of :func:`_require_uniform_bonds` for a
    re-dimensioning run, where the bonds not yet updated this cycle still
    carry the old dimension (#897)."""
    dims = {k: d for k, d in _bond_dims(state).items() if k.startswith(bond + "@")}
    if any(d != max_D for d in dims.values()):
        raise ValueError(
            f"_su_evolve: {where} left bond {bond} at {dims}, not at max_D={max_D}."
        )


def _su_evolve(state: _SUState, gate: Tensor, max_D: int, steps: int) -> _SUState:
    """Run ``steps`` simple-update steps, cycling over the four bonds.

    **No lambda in the signature and none between the steps.**  That is the
    whole of what this function adds over :func:`_su_step`, and it is the point
    of #882's Phase 2: contrast
    ``ipeps_simple_update._simple_update_checkerboard_sweep``, which threads
    ``lam_h``/``lam_v`` and a ``phase0`` through the loop and hands back two
    spectra.  Here the only thing carried from one step to the next is the pair
    itself, in absorbed form, and each step re-derives its own gauge -- so
    there is no cached spectrum for a non-unitary gate on another bond to
    invalidate (#667, #851, #865, #869).

    **The caller owns the starting point, and at ``max_D >= 4`` it matters more
    than anything in this function.**  Simple update is imaginary-time
    evolution: it must start near the trivial state and move away from it.
    Handed a **maximally entangled** pair -- which is what
    ``jax.random.normal`` on ``(D, D, D, D, 2)`` gives, and what ``ipeps()``
    builds by default -- this engine converges to the **product state** at
    ``D=4`` on every seed and stays there.  Measured, ``D=4`` seed 0, 1600
    steps, CTM at ``chi=24``::

        maximally random init, this engine     -0.500000   (the product state)
        near-product init, this engine         -0.667012
        maximally random init, shipped engine  -0.667030

    So the engine is right and the starting point is wrong: damping the
    subleading virtual directions of the initial pair reproduces the shipped
    engine to ``1.8e-05``.  It is not a truncation artefact (the reading is
    flat in ``chi`` from 16 to 40) and not a rank collapse (the bond stays full
    rank at ``[1, 0.610, 0.482, 0.360]`` while every bond energy sits at exactly
    ``-0.2500``) -- the site tensor factorises into physical (x) virtual, and
    the entanglement that survives is in a sector the Hamiltonian cannot see.
    The shipped engine tolerates the random start only because its **stale**
    stored ``lambda`` sharpen through accumulation and break the flat
    degeneracy; the defect #882 removes was doing regularisation work.

    ``tests/test_ipeps_su.py`` carries both halves: ``_low_entanglement_state``
    for every acceptance cell, and
    ``test_su_evolve_collapses_from_a_maximally_random_init`` pinning what
    happens from the shipped one.  **Anything wiring this engine to a public
    entry point has to supply the starting point too** -- ``ipeps()``'s current
    default would collapse at ``D >= 4``.  :func:`_product_start` is that
    starting point: it reduces a pair to one index per bond, and from it the
    run reaches -0.667011 to -0.667012 at ``D=4`` on seeds 0-3 (#869).

    ``steps`` counts **bonds**, not cycles, matching the shipped convention
    (``ipeps_simple_update.py:276``, "Number of phases to run (not cycles)"), so
    Phase 4 can pass ``config.num_imaginary_steps`` through unchanged.  The
    cycle order is :data:`_SU_CYCLE`.

    **Where ``steps`` stops no longer decides the answer.**  That is #851's
    actual symptom: two stored spectra covered four inequivalent bonds, phases 0
    and 2 wrote the same slot, and ``steps % 4`` chose which bond's gauge got
    stamped on the lattice.  With nothing stored, stopping mid-cycle leaves the
    pair exactly as many gates as were applied and nothing else.  Under a
    ``dt=0`` gate the property is *exact*: measured, dense ``D=3``, ``steps`` 5
    through 8 land 1.8e-14 to 2.7e-14 from ``steps=4``.

    That test cannot fail on a broken implementation, though, and the trap is
    worth naming here because the plan shipped it as the headline check: with a
    ``dt=0`` gate at ``max_D == D``, an ``_su_evolve`` that ignores ``steps``
    and returns its input satisfies it at ``d = 0`` exactly.  The guards with
    teeth are the real-gate ones -- ``test_su_evolve_actually_evolves``
    (a no-op scores 5.0e-02 at ``steps=4``) and
    ``test_su_evolve_visits_four_distinct_bonds_per_cycle`` (evolving one bond
    four times scores 4.35e-02 to 6.44e-02).

    No ``phase0``.  The signature is fixed by #882 §11 and every call starts the
    cycle at ``h_AB``, so a caller that resumes by calling this a second time
    evolves ``h_AB`` twice and the last bond of the previous call's cycle never
    -- the hazard ``_simple_update_checkerboard_sweep``'s ``phase0`` exists to
    document.  Resume by asking for the total number of steps in one call, not
    by chaining.  (Chaining is not *wrong*, only a different Trotter ordering;
    nothing here goes stale across the boundary, which is exactly what the
    lambda-free carry buys.)

    Args:
        state: The pair, in absorbed form, with all four bonds at ``max_D``
               -- or at another ``D``, to re-dimension it (then ``steps`` must
               be a positive multiple of four; see :func:`_require_uniform_bonds`).
        gate:  Two-site gate, labels ``(si, sj, si_out, sj_out)``, built once
               from the initial pair -- ``phys`` is stable under a step, so it
               stays valid for the whole run (see :func:`_su_step`'s *Returns*).
        max_D: Bond dimension of the result.  If the pair is at another
               dimension, whole cycles re-size it (#897).
        steps: Number of **bonds** to update, a non-negative ``int``.  ``0``
               returns ``state`` itself.

    Returns:
        A new :class:`_SUState` in the same convention as the input -- same leg
        order, labels, flows and dimensions -- so a run compiles the traced
        gauge once.  ``steps=0`` returns the input object unchanged.

    Raises:
        TypeError: if ``steps`` is not an integer.  ``range`` would raise this
            anyway, three frames down and without naming the argument; ``bool``
            is rejected too, since ``steps=True`` meaning "one step" is not a
            call anybody intended to make.

            The check is on ``numbers.Integral``, not on ``int``, and that is
            load-bearing rather than tidiness: ``np.int64``/``np.int32`` are not
            ``int``, and ``iPEPSConfig.num_imaginary_steps``
            (``ipeps_config.py:524``) is an uncoerced dataclass field handed
            straight through at ``ipeps.py:451``, so an ``int`` check here would
            reject a perfectly ordinary numpy scalar the moment Phase 4 wires
            ``ipeps()`` to this function.  ``bool`` is excluded explicitly
            because it is ``Integral`` too -- that exclusion is the only reason
            ``steps=True`` raises.
        ValueError: if ``steps`` is negative; if the pair is not at ``max_D``
            and ``steps`` is not a positive multiple of four; or if a step
            leaves its bond, or a cycle leaves any bond, off ``max_D``.

            The bond check runs on the input **and** again after every step, and
            the two halves are different kinds of statement.  The input half is
            the precondition -- it is what a caller can get wrong, and it fires
            on real input (see :func:`_require_uniform_bonds`).  The post-step
            half is an **internal invariant**: given a well-formed input and a
            correct :func:`_su_step`, it cannot fire, and no truncation outcome
            makes it fire either.  That last part is measured rather than
            assumed, and it corrects an earlier justification of this guard which
            claimed an emptied charge sector would shrink the bond.  It does not:
            with ``base_charges=None``, ``linalg.svd``'s fallback allocation
            (``linalg.py:816-842``) spreads the budget across sectors and then
            *drains the excess to zero*, dropping sectors while keeping the total
            at exactly ``max_singular_values``.  On this module's own symmetric
            ``D=3`` ``theta`` the returned bond dimension is exactly ``max_D``
            for ``max_D`` in 1, 2, 3, 4, 5, 8, 12, 20 and 40, and under-delivers
            only past the pair's structural capacity (50: ``54 -> 50``,
            ``60 -> 50``) -- a regime ``max_D == D`` never reaches.

            It is kept anyway, as an assertion and not as a guard against an
            expected event: it is eight metadata reads, the message names the
            step and the bond, and -- since #887 -- the failure it would report
            no longer reliably announces itself on its own.  Measured (see
            :func:`_require_uniform_bonds`), a non-uniform pair can now be
            gauged and evolved through further steps rather than crashing, so
            without this check a drift here could propagate silently instead
            of stopping at the step that caused it, rather than surfacing a
            few frames below the caller the way it used to.  The one thing
            that reaches it is a broken ``_su_step``, which is exactly what
            ``test_su_evolve_names_the_step_that_broke_bond_uniformity``
            substitutes.

    Warns:
        RuntimeWarning: once per step whose internal ``gauge_fix`` did not
            converge, from :func:`_su_step`.  Not deduplicated here on purpose:
            Python's default filter already shows a given warning once per
            location, and a run where the gauge stops converging partway is
            exactly the silent-degradation shape #870 is a standing reminder of.

    Performance:
        Dense ``D=3``, warm, best of three at load 7: **0.027 s for 4 steps,
        0.082 s for 12, 0.596 s for 100** -- linear, ~6.0 ms a step, after a
        ~1.75 s first call that compiles the traced gauge.

        That is **+1.55 ms a step against the pre-fix engine**, measured back to
        back in the same session on the same pair (4.41 ms a step over 100
        steps), i.e. ~35%.  The cost is :func:`_su_step`'s stages 2 and 5: twelve
        ``scale_bond_axis`` calls a step, six in and six out, and they are
        *outside* the traced gauge, so each is a host dispatch.  It buys the
        difference between the product state and the Heisenberg energy, so it is
        not a trade anything would want reversed -- but if it ever needs paying
        back, folding the reweighting into the traced region is where to look,
        not dropping it.  Halving the ``_sqrt_and_inv_sqrt`` calls (six legs,
        three distinct weights) is **not** that lever: measured interleaved,
        three rounds each on the same box, three calls gives 5.56/6.45/6.84
        ms a step against six at 6.97/6.71/6.75, so the within-arm spread is
        wider than the difference.  It is kept for the de-duplication, not for
        the time.  Symmetric ``D=3`` takes the **eager** BP route -- that half
        is what ``ipeps_gauge``'s *Performance* says, and it carries no figure
        for this pair (its 0.92 ms and 2.47 ms are the dense/traced route).  The
        eager cost is measured here instead: **~38 s a step**, effectively all
        of it the BP solve -- 52 sweeps at ``gauge_fix``'s default ``tol`` at
        ~0.7 s a sweep, against 1.06 s for the whole traced dense step
        (``tests/test_ipeps_su.py``'s ``_CASES``).  So a symmetric hundred-step
        evolve is an hour and does not belong in a test suite; the tests here
        evolve on the dense arm and cover the block-sparse algebra through
        :func:`_su_step`'s own symmetric cells.

        :func:`_su_step` rescales the pair to max-abs 1 after its
        ``gauge_fix``, so each step's SVD sees a unit-scale pair whatever the
        previous one left behind.  That stops both the norm runaway of #870,
        where ``||Gamma||`` grew 300x an iteration into an f64 ``inf``, and
        its mirror image #964, where the scale ``gauge_fix`` returns fell to
        1e-33 and the pair to exactly zero.  (``gauge_fix``'s own max-abs
        rescale is internal to the BP solve and does not reach its output.)
    """
    if not isinstance(steps, numbers.Integral) or isinstance(steps, bool):
        raise TypeError(
            f"steps must be an int; got {type(steps).__name__} ({steps!r}).  "
            f"It counts bonds, so there is no meaning to give a fraction of one."
        )
    if steps < 0:
        raise ValueError(f"steps must be non-negative; got {steps}.")
    cycle = len(_SU_CYCLE)
    uniform_in = all(d == max_D for d in _bond_dims(state).values())
    if not uniform_in and (steps == 0 or steps % cycle):
        # Re-dimensioning is a whole-cycle operation (#897): only a multiple
        # of four steps re-sizes every bond, so anything else would hand back
        # a pair that is uniform at neither the old D nor the new one.
        _require_uniform_bonds(state, max_D, "the input pair")

    for i in range(steps):
        bond = _SU_CYCLE[i % cycle]
        state = _su_step(state, gate, max_D=max_D, bond=bond)
        if uniform_in or (i + 1) % cycle == 0:
            _require_uniform_bonds(state, max_D, f"the pair after step {i} ({bond})")
        else:
            _require_bond_at(state, bond, max_D, f"step {i} ({bond})")

    return state
