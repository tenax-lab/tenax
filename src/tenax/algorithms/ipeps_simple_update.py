"""iPEPS simple update functions for imaginary time evolution.

Contains 2-site Tensor-protocol simple update routines and the Trotter gate
builder, extracted from the monolithic ``ipeps.py``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms._tensor_utils import scale_bond_axis
from tenax.contraction.contractor import contract, truncated_svd
from tenax.core import EPS
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor

# ------------------------------------------------------------------ #
# 2-site Tensor-protocol simple update                                #
# ------------------------------------------------------------------ #

# Relative cutoff for the 1/lambda pseudo-inverse.  The Vidal update divides the
# outer lambdas back out, so a bond direction whose Schmidt value has gone to
# zero would otherwise produce inf * 0 = NaN (observed at D=3, dt=0.01).  Null
# directions are projected out instead, which is the standard simple-update
# regularization.  Lambdas are normalized to max == 1, so this is absolute too.
_LAMBDA_PINV_CUTOFF = 1e-12


def _inv_lambda(lam: jax.Array) -> jax.Array:
    """Pseudo-inverse of a bond-weight vector: 1/lam, or 0 on null directions."""
    return jnp.where(lam > _LAMBDA_PINV_CUTOFF, 1.0 / jnp.where(lam > 0, lam, 1.0), 0.0)


def _normalise_lambda(sigma: jax.Array) -> jax.Array:
    """Scale a Schmidt spectrum to ``max = 1`` exactly.

    ``sigma / (max(sigma) + EPS)`` was a no-op while ``max(sigma) >> EPS`` and
    inverted the moment it was not: at ``max(sigma) ~ 1e-15`` it returned a
    spectrum whose maximum was **0.643** rather than 1, the next sweep absorbed
    that shrunken lambda into ``theta``, ``sigma`` shrank again, and the state
    reached exactly zero two steps later.  An additive absolute epsilon in a
    denominator is the same defect as #748; the guard has to be relative.

    ``sigma`` is non-negative and descending, so ``max`` is ``sigma[0]``; an
    all-zero spectrum returns all zeros rather than dividing by nothing.
    """
    smax = jnp.max(sigma)
    return sigma / jnp.where(smax > 0, smax, 1.0)


def _truncation_base_charges(
    A: Tensor, leg: str, pin_sectors: bool = True
) -> np.ndarray | None:
    """The canonical bond charge layout to impose on the SVD, or ``None``.

    ``base_charges`` pins the new bond's per-sector *keep counts* to the old
    bond's layout.  That is a constraint on the truncation, not a relabelling:
    it stops the SVD from keeping the globally largest singular values.

    The fermionic single-site path needs it, because there ``A.l`` and ``A.r``
    are the same physical bond and the next step crashes if the layout drifts
    (#558/#559/#563).  On the bosonic 2-site checkerboard they are *different*
    bonds, nothing downstream requires a fixed layout, and the pin can only
    cost weight.  Measured on ``heisenberg_u1sz_init_pair(D=3, PRNGKey(0))``
    at step 0 (``h_AB``), pinned against global top-3 (kept weight in
    parentheses)::

        dt=0.05  global 10.832, 7.578, 4.546    (0.9996)  pinned: the same
        dt=0.5   global 11.082, 7.712, 4.401    (0.9531)  pinned: the same
        dt=2.0   global 17.532, 12.310, 12.201  (0.6451)
                 pinned 17.532, 12.310, 8.711   (0.5676)

    #865 first measured a much worse pin -- ``[4.611, 1.428, 0.159]`` kept
    against a top-3 of ``[6.378, 4.611, 4.183]``, 25.6% of the weight -- but
    that ``theta`` came from the mis-wired gate of #889, which dropped every
    charged sector before the SVD saw it.  With the gate fixed the pin is
    inert at ordinary time steps and still discards weight at large ones, so
    the bosonic path keeps the global truncation.

    ``pin_sectors=False`` restores the global top-D truncation on a fermionic
    2-site bond, which lets the SU move weight between sectors; the pin is
    required only on the 1-site path, where ``A.l``/``A.r`` are one bond.

    Returning ``None`` restores the global truncation, which is what minimises
    the 2-norm truncation error and what the dense path has always done.
    """
    if not pin_sectors:
        return None
    if not A.indices[A.labels().index(leg)].symmetry.is_fermionic:
        return None
    return np.asarray(A.indices[A.labels().index(leg)].charges)


class BondWeights(NamedTuple):
    """The Schmidt spectra of the **four** bonds of a checkerboard unit cell.

    A two-site checkerboard iPEPS has two inequivalent sites, hence four
    inequivalent nearest-neighbour bonds -- not two::

        h_AB : A.r <-> B.l          v_AB : A.d <-> B.u
        h_BA : B.r <-> A.l          v_BA : B.d <-> A.u

    Storing one horizontal and one vertical spectrum for all four made the
    result depend on ``num_imaginary_steps % 4``, because the four-phase sweep
    overwrote ``lam_h`` on phases 0 and 2 and whichever ran last was stamped
    onto both horizontal bonds (#851).  On the translation-uniform fixed point
    the AB and BA spectra coincide and that is harmless, but away from it --
    an asymmetric initial PEPS, a dimerized phase, or simply a sweep that has
    not converged -- they do not: measured ``|h_AB - h_BA| / |h|`` reaches
    **0.28** at D=3, dt=0.05, 60 steps.

    This lives here rather than in :mod:`tenax.algorithms.ipeps_bp_gauge`, which
    is where it was first written (#870), because the simple update is the lower
    layer and both need the same four bonds.  Two structurally identical
    ``NamedTuple``\\ s would type-check against each other by accident, which is
    the duplicate-implementation shape that already produced #828, #829 and
    #842; the BP gauge imports this one under the same public name.
    """

    h_AB: jax.Array
    h_BA: jax.Array
    v_AB: jax.Array
    v_BA: jax.Array

    @classmethod
    def ones(cls, D_h: int, D_v: int) -> BondWeights:
        """Unweighted bonds --- the state ``Gamma_L I Gamma_R``.

        This is a *state*, not a neutral initial guess: pass it only when the
        bonds really do carry no weight, e.g. for freshly initialised random
        ``Gamma`` tensors, or as the identity starting gauge of a sweep.
        Passing it for an already-evolved simple-update pair discards that
        pair's ``lambda`` and re-gauges a different state (see
        :func:`~tenax.algorithms.ipeps_bp_gauge.bp_gauge_checkerboard`).
        """
        return cls(
            h_AB=jnp.ones(D_h),
            h_BA=jnp.ones(D_h),
            v_AB=jnp.ones(D_v),
            v_BA=jnp.ones(D_v),
        )


#: Which bond shares a spectrum with which, when they are *not* independent.
#: ``A.r<->B.l`` and ``B.r<->A.l`` are both horizontal; ``A.d<->B.u`` and
#: ``B.d<->A.u`` are both vertical.
_PARTNER_BOND = {"h_AB": "h_BA", "h_BA": "h_AB", "v_AB": "v_BA", "v_BA": "v_AB"}


def _store(
    lambdas: BondWeights,
    bond: str,
    value: jax.Array,
    independent_bonds: bool,
) -> BondWeights:
    """Record a freshly computed spectrum on ``bond``.

    With ``independent_bonds=False`` it is also written to the partner bond,
    which reproduces the shared-spectrum behaviour exactly: the historical loop
    kept one ``lam_h`` that phases 0 and 2 both wrote, so the most recent write
    was in force on both horizontal bonds.  Mirroring it here is that same
    thing, said out loud.

    That is the default, and deliberately so -- see
    ``iPEPSConfig.su_independent_bond_lambdas`` for the measurements.  Sharing
    the spectrum constrains the two horizontal bonds to be equal, which is
    wrong away from the fixed point but suppresses a dimerising direction that
    four free bonds can otherwise follow.
    """
    updates = {bond: value}
    if not independent_bonds:
        updates[_PARTNER_BOND[bond]] = value
    return lambdas._replace(**updates)


def _to_physical_tensor(
    gamma: Tensor,
    *,
    lam_u: jax.Array,
    lam_d: jax.Array,
    lam_l: jax.Array,
    lam_r: jax.Array,
) -> Tensor:
    """Convert a Vidal ``Gamma`` site tensor to the physical iPEPS tensor.

    The simple-update routines keep the state in Vidal (``Gamma``-``lambda``)
    form: bare site tensors with the Schmidt weights held separately on the
    bonds.  The tensor a CTM contracts is the symmetric-gauge one, carrying
    ``sqrt(lambda)`` on **all four** virtual legs, so that every bond of the
    lattice picks up ``sqrt(lambda) * sqrt(lambda) = lambda`` exactly once.

    The four weights are named **by leg**, and keyword-only, on purpose: a
    checkerboard's ``A`` and ``B`` see the same bond through opposite legs
    (``A.r`` and ``B.l`` are one bond), so any signature that names them by
    orientation has to be read differently for the two sites and invites
    exactly the mix-up that was #851.  Use :func:`_to_physical_pair`, which
    does the mapping once.

    Args:
        gamma: Bare site tensor with labels ``(u, d, l, r, phys)``.
        lam_u: Spectrum of the bond on this site's ``u`` leg.
        lam_d: Spectrum of the bond on this site's ``d`` leg.
        lam_l: Spectrum of the bond on this site's ``l`` leg.
        lam_r: Spectrum of the bond on this site's ``r`` leg.

    Returns:
        The physical site tensor, normalized.
    """
    out = scale_bond_axis(gamma, "u", jnp.sqrt(lam_u))
    out = scale_bond_axis(out, "d", jnp.sqrt(lam_d))
    out = scale_bond_axis(out, "l", jnp.sqrt(lam_l))
    out = scale_bond_axis(out, "r", jnp.sqrt(lam_r))
    norm = float(out.norm())
    if norm > EPS:
        out = out * (1.0 / norm)
    return out


def _to_physical_pair(
    A: Tensor, B: Tensor, lambdas: BondWeights
) -> tuple[Tensor, Tensor]:
    """Both checkerboard sites out of Vidal form, each leg with its own bond.

    This is the one place the site-to-bond mapping is written down::

        A.u = v_BA   A.d = v_AB   A.l = h_BA   A.r = h_AB
        B.u = v_AB   B.d = v_BA   B.l = h_AB   B.r = h_BA

    Note ``A`` and ``B`` are mirror images of each other, not copies: ``A.r``
    and ``B.l`` are the *same* bond, so they must receive the *same* spectrum
    for the physical bond weight to come out as ``sqrt(lam) * sqrt(lam)``.
    """
    A_phys = _to_physical_tensor(
        A,
        lam_u=lambdas.v_BA,
        lam_d=lambdas.v_AB,
        lam_l=lambdas.h_BA,
        lam_r=lambdas.h_AB,
    )
    B_phys = _to_physical_tensor(
        B,
        lam_u=lambdas.v_AB,
        lam_d=lambdas.v_BA,
        lam_l=lambdas.h_AB,
        lam_r=lambdas.h_BA,
    )
    return A_phys, B_phys


def _simple_update_checkerboard_sweep(
    A: Tensor,
    B: Tensor,
    gate: Tensor,
    max_D: int,
    steps: int,
    lambdas: BondWeights | None = None,
    independent_bonds: bool = False,
    *,
    phase0: int = 0,
    pin_sectors: bool = True,
) -> tuple[Tensor, Tensor, BondWeights]:
    """Run ``steps`` phases of the four-bond checkerboard simple-update sweep.

    One canonical implementation, because there were three copies of this loop
    and each carried the same two defects: only two of the four bonds were
    evolved (#667), and only two Schmidt spectra were stored for the four that
    were (#851).

    The cycle covers every bond of the unit cell exactly once per four steps::

        phase 0: horizontal, left=A right=B  -> h_AB
        phase 1: vertical,   top=A  bottom=B -> v_AB
        phase 2: horizontal, left=B right=A  -> h_BA
        phase 3: vertical,   top=B  bottom=A -> v_BA

    Each call is handed all four spectra so that the outer legs of the pair
    being updated carry *their own* bond weights.  That is what makes the
    result independent of where the sweep stops: with two spectra, phases 0
    and 2 wrote the same slot, so ``steps % 4`` selected which bond's gauge
    was applied to the whole lattice.

    Returns the state in Vidal form; call :func:`_to_physical_pair` for the
    tensors a CTM should contract.

    Args:
        A, B:   Bare Vidal ``Gamma`` tensors, labels ``(u, d, l, r, phys)``.
        gate:   Trotter gate, labels ``(si, sj, si_out, sj_out)``.
        max_D:  Maximum bond dimension after each truncated SVD.
        steps:  Number of phases to run (not cycles).
        lambdas: Spectra to start from; ones if omitted.
        independent_bonds: Give each of the four bonds its own spectrum.  Off
                by default, which mirrors each freshly computed spectrum onto
                its partner and so reproduces the two-lambda behaviour that
                shipped, element for element.  See
                :attr:`iPEPSConfig.su_independent_bond_lambdas` for the trade.
        phase0: Phase to start the cycle on.  A caller resuming a sweep must
                pass the phase it stopped on, or the first bond is evolved
                twice and the second never.
        pin_sectors: Forwarded to every bond update's
                :func:`_truncation_base_charges`.  ``True`` (default) pins the
                fermionic bond's per-sector keep counts to its current layout;
                ``False`` lets the SVD take the globally largest singular
                values and move weight between sectors.
    """
    if lambdas is None:
        labels = A.labels()
        lambdas = BondWeights.ones(
            A.indices[labels.index("r")].dim, A.indices[labels.index("d")].dim
        )

    for step in range(steps):
        phase = (phase0 + step) % 4
        if phase == 0:
            A, B, h_AB = _simple_update_2site_horizontal_tensor(
                A,
                B,
                gate,
                lambdas.h_AB,
                lambdas.v_AB,
                max_D,
                lam_h_far=lambdas.h_BA,
                lam_v_other=lambdas.v_BA,
                pin_sectors=pin_sectors,
            )
            lambdas = _store(lambdas, "h_AB", h_AB, independent_bonds)
        elif phase == 1:
            A, B, v_AB = _simple_update_2site_vertical_tensor(
                A,
                B,
                gate,
                lambdas.h_AB,
                lambdas.v_AB,
                max_D,
                lam_v_far=lambdas.v_BA,
                lam_h_other=lambdas.h_BA,
                pin_sectors=pin_sectors,
            )
            lambdas = _store(lambdas, "v_AB", v_AB, independent_bonds)
        elif phase == 2:
            B, A, h_BA = _simple_update_2site_horizontal_tensor(
                B,
                A,
                gate,
                lambdas.h_BA,
                lambdas.v_BA,
                max_D,
                lam_h_far=lambdas.h_AB,
                lam_v_other=lambdas.v_AB,
                pin_sectors=pin_sectors,
            )
            lambdas = _store(lambdas, "h_BA", h_BA, independent_bonds)
        else:
            B, A, v_BA = _simple_update_2site_vertical_tensor(
                B,
                A,
                gate,
                lambdas.h_BA,
                lambdas.v_BA,
                max_D,
                lam_v_far=lambdas.v_AB,
                lam_h_other=lambdas.h_AB,
                pin_sectors=pin_sectors,
            )
            lambdas = _store(lambdas, "v_BA", v_BA, independent_bonds)

    return A, B, lambdas


def _graded_bond_update(
    A_abs: SymmetricTensor,
    B_abs: SymmetricTensor,
    gate: Tensor,
    leg_A: str,
    leg_B: str,
    max_D: int,
    base_charges: np.ndarray | None,
) -> tuple[SymmetricTensor, SymmetricTensor, jax.Array]:
    """Steps 3-8 of a bond update on fermionic tensors, graded (#1035 §5 step 6).

    The recipe Phase 1 certified against the Fock oracle (the truncated
    two-site update in ``tests/test_graded_contract_oracle.py``):

    * ``theta = graded_contract(A, B)`` over the shared bond;
    * the gate as a graded operator -- ``g[P_s, P_t, p_s, p_t]`` from the
      dense gate (``_H2``'s convention, the one the RDM readout is certified
      in), stored with the annihilation half reversed ``(P_s, P_t, p_t, p_s)``
      and applied as the *left* operand;
    * ``graded_svd`` (a Koszul reorder into ``left + right``, then ``svd``);
    * ``graded_reorder`` back to ``(u, d, l, r, phys)`` -- not ``permute_legs``,
      which is the sign-free move that made the old update hard-core-boson.

    ``svd`` leaves the new bond OUT on ``U`` and IN on ``Vh``; the site
    convention is the opposite (``A.r``/``A.d`` IN, ``B.l``/``B.u`` OUT).  Both
    ends are dualised, and the ``(-1)**p`` that reversing a contracted pair's
    orientation costs under rule 2 is put back as a twist on ``U``'s end, so
    ``A_new . B_new`` is still ``gate . theta``.  Flows in == flows out.

    Returns ``(A_new, B_new, sigma)``: bare Gamma tensors in site order, and
    the singular values of the new bond.
    """
    from tenax.algorithms._ctm_tensor_moves import _flip_leg_flow
    from tenax.core._graded import (
        graded_contract,
        graded_reorder,
        graded_svd,
        twist_legs,
    )

    site = list(A_abs.labels())  # (u, d, l, r, phys)
    a_free = [lab for lab in site if lab not in (leg_A, "phys")]
    b_free = [lab for lab in site if lab not in (leg_B, "phys")]
    A_ = A_abs.relabels(
        {leg_A: "_shared", "phys": "_p_A"} | {x: f"{x}_A" for x in a_free}
    )
    B_ = B_abs.relabels(
        {leg_B: "_shared", "phys": "_p_B"} | {x: f"{x}_B" for x in b_free}
    )
    theta = graded_contract(A_, B_)

    phys_A = A_abs.indices[site.index("phys")]
    phys_B = B_abs.indices[site.index("phys")]
    d = phys_A.dim
    g = np.asarray(gate.todense() if isinstance(gate, Tensor) else gate)
    g = np.einsum("ABab->ABba", g.reshape(d, d, d, d))
    # Promote, never demote (#1256): casting a complex gate to a real theta
    # dropped Im(gate) with only a ComplexWarning, and the real result made
    # every later update drop it again.  A gate whose imaginary part is
    # exactly zero is taken as real, so it does not make a real state complex.
    dtype = theta.dtype
    if np.iscomplexobj(g):
        if np.any(np.imag(g) != 0):
            dtype = jnp.result_type(dtype, jnp.complex64)
        else:
            g = np.real(g)
    G = SymmetricTensor.from_dense(
        jnp.asarray(g, dtype=dtype),
        (
            phys_A.relabel("_P_A"),  # new ket legs keep the site flow
            phys_B.relabel("_P_B"),
            phys_B.flip_flow().relabel("_p_B"),  # pairs with theta's ket leg
            phys_A.flip_flow().relabel("_p_A"),
        ),
    )
    M = graded_contract(G, theta)

    left = [f"{x}_A" for x in a_free] + ["_P_A"]
    right = [f"{x}_B" for x in b_free] + ["_P_B"]
    U, sigma, Vh, _ = graded_svd(
        M,
        left,
        right,
        "_bond",
        max_singular_values=max_D,
        base_charges=base_charges,
    )
    U = twist_legs(_flip_leg_flow(U, "_bond"), ["_bond"])
    Vh = _flip_leg_flow(Vh, "_bond")

    A_new = U.relabels({"_bond": leg_A, "_P_A": "phys"} | {f"{x}_A": x for x in a_free})
    B_new = Vh.relabels(
        {"_bond": leg_B, "_P_B": "phys"} | {f"{x}_B": x for x in b_free}
    )
    return graded_reorder(A_new, site), graded_reorder(B_new, site), sigma


def _is_fermionic_tensor(t: Tensor) -> bool:
    return isinstance(t, SymmetricTensor) and t.indices[0].symmetry.is_fermionic


def _finish_bond_update(A_new, B_new, lam_new, *, A_inv: dict, B_inv: dict):
    """Steps 9-10 of a bond update: remove the outer lambdas that steps 1-2
    absorbed, then normalise each tensor."""
    for leg, lam in A_inv.items():
        A_new = scale_bond_axis(A_new, leg, _inv_lambda(lam))
    for leg, lam in B_inv.items():
        B_new = scale_bond_axis(B_new, leg, _inv_lambda(lam))
    norm_A = float(A_new.norm())
    if norm_A > EPS:
        A_new = A_new * (1.0 / norm_A)
    norm_B = float(B_new.norm())
    if norm_B > EPS:
        B_new = B_new * (1.0 / norm_B)
    return A_new, B_new, lam_new


def _simple_update_2site_horizontal_tensor(
    A: Tensor,
    B: Tensor,
    gate: Tensor,
    lam_h: jax.Array,
    lam_v: jax.Array,
    max_D: int,
    *,
    lam_h_far: jax.Array | None = None,
    lam_v_other: jax.Array | None = None,
    pin_sectors: bool = True,
) -> tuple[Tensor, Tensor, jax.Array]:
    """2-site simple update on the horizontal bond (A.r <-> B.l).

    Works polymorphically with DenseTensor and SymmetricTensor.

    Returns the state in Vidal (``Gamma``-``lambda``) form: the site tensors are
    **bare**, with the bond weights carried only by the returned lambda.  Call
    :func:`_to_physical_tensor` to get the tensor a CTM should contract.

    The caller must evolve **all four** bonds of the checkerboard unit cell --
    this call covers ``A.r <-> B.l`` only.  Driving just this bond and its
    vertical partner leaves ``B.r <-> A.l`` and ``B.d <-> A.u`` unevolved and
    the state spuriously dimerized (#667).  Use
    :func:`_simple_update_checkerboard_sweep` rather than open-coding the
    four-phase loop.

    Args:
        A:     Left site tensor with labels (u, d, l, r, phys).
        B:     Right site tensor with labels (u, d, l, r, phys).
        gate:  Trotter gate with labels (si, sj, si_out, sj_out).
        lam_h: Spectrum of the bond being updated, ``A.r <-> B.l``.
        lam_v: Spectrum of the bond on ``A.d`` and ``B.u``.
        max_D: Maximum bond dimension after SVD.
        lam_h_far:   Spectrum of the *other* horizontal bond, ``B.r <-> A.l``.
                     Defaults to ``lam_h``.
        lam_v_other: Spectrum of the *other* vertical bond, ``B.d <-> A.u``.
                     Defaults to ``lam_v``.
        pin_sectors: Forwarded to :func:`_truncation_base_charges`.

    Returns:
        (A_new, B_new, lam_h_new).

    .. note::
        The two defaults are **exact for a translation-uniform (one-site)
        ansatz**, where all four bonds of the unit cell are the same bond and
        therefore carry the same spectrum by construction.  For a genuine
        two-site checkerboard they are not: the AB and BA bonds are
        inequivalent, and substituting one for the other is #851 -- measured
        at up to 28% of the spectrum away from the symmetric fixed point.
    """
    lam_h_far = lam_h if lam_h_far is None else lam_h_far
    lam_v_other = lam_v if lam_v_other is None else lam_v_other

    # 1. Absorb outer lambdas onto A: u<-lam_v_other, d<-lam_v, l<-lam_h_far
    #    + shared lambda on A.r<-lam_h.  A.u and A.d are different bonds
    #    (B.d<->A.u and A.d<->B.u respectively), hence different spectra.
    A_abs = scale_bond_axis(A, "u", lam_v_other)
    A_abs = scale_bond_axis(A_abs, "d", lam_v)
    A_abs = scale_bond_axis(A_abs, "l", lam_h_far)
    A_abs = scale_bond_axis(A_abs, "r", lam_h)

    # 2. Absorb outer lambdas onto B: u<-lam_v, d<-lam_v_other,
    #    r<-lam_h_far (NOT l -- that is the shared bond, already on A.r).
    #    B is the mirror of A: B.u is the bond A.d sees, so it takes lam_v.
    B_abs = scale_bond_axis(B, "u", lam_v)
    B_abs = scale_bond_axis(B_abs, "d", lam_v_other)
    B_abs = scale_bond_axis(B_abs, "r", lam_h_far)

    if _is_fermionic_tensor(A_abs):
        # Steps 3-8, graded (#1035 §5 step 6).
        A_new, B_new, sigma = _graded_bond_update(
            A_abs,
            B_abs,
            gate,
            "r",
            "l",
            max_D,
            _truncation_base_charges(A, "r", pin_sectors),
        )
        lam_h_new = _normalise_lambda(sigma)
        return _finish_bond_update(
            A_new,
            B_new,
            lam_h_new,
            A_inv={"u": lam_v_other, "d": lam_v, "l": lam_h_far},
            B_inv={"u": lam_v, "d": lam_v_other, "r": lam_h_far},
        )

    # 3. Contract A.r with B.l
    A_left = A_abs.relabel("r", "shared")
    B_right = B_abs.relabels(
        {
            "u": "u_B",
            "d": "d_B",
            "l": "shared",
            "r": "r_B",
            "phys": "phys_B",
        }
    )
    theta = contract(A_left, B_right)

    # 4. Apply gate
    theta = theta.relabel("phys", "si")
    theta = theta.relabel("phys_B", "sj")
    theta = contract(theta, gate)

    # 5. Truncated SVD.  ``base_charges`` pins the new bond's charge layout to
    #    the old one, which is a *constraint*, not a free choice: it fixes the
    #    per-sector keep counts, so the truncation can no longer take the
    #    globally largest singular values.  Only the fermionic single-site path
    #    needs it (#558/#559/#563), where ``A.l`` and ``A.r`` are the same
    #    physical bond and the next step crashes if the layout drifts.  Here
    #    they are different bonds, and the pin can only discard weight (at
    #    dt=2.0 it keeps 0.568 of it against 0.645) -- see
    #    :func:`_truncation_base_charges`.
    base_charges = _truncation_base_charges(A, "r", pin_sectors)
    U, sigma, Vh, s_full = truncated_svd(
        theta,
        left_labels=["u", "d", "l", "si_out"],
        right_labels=["u_B", "d_B", "r_B", "sj_out"],
        new_bond_label="bond_new",
        max_singular_values=max_D,
        base_charges=base_charges,
    )

    # 6. New lambda, normalised to max 1.
    lam_h_new = _normalise_lambda(sigma)

    # 7. Reconstruct A_new from U: labels are (u, d, l, si_out, bond_new)
    #    Reorder so bond_new is in the r position: (u, d, l, bond_new, si_out).
    #    permute_legs, not transpose: U is a planar-convention factor (#997)
    #    and its storage order is bookkeeping -- a Koszul sign here corrupted
    #    the state on every fermionic bond update (#994 class).
    #    Gamma stays BARE (#667): the shared bond's weight lives in lam_h_new and
    #    is re-absorbed in full by step 1 of the next sweep.  Scaling it in here
    #    as well made the bond carry lambda**1.5, which drove the state to the
    #    product state -- see ``_to_physical_tensor`` for how it comes back.
    A_new = U.permute_legs((0, 1, 2, 4, 3))
    A_new = A_new.relabels({"bond_new": "r", "si_out": "phys"})

    # 8. Reconstruct B_new from Vh: labels are (bond_new, u_B, d_B, r_B, sj_out)
    #    Transpose so bond_new is in the l position: (u_B, d_B, bond_new, r_B, sj_out)
    B_new = Vh.permute_legs((1, 2, 0, 3, 4))
    B_new = B_new.relabels(
        {"bond_new": "l", "u_B": "u", "d_B": "d", "r_B": "r", "sj_out": "phys"}
    )

    # 9. Remove outer lambdas -- exactly the ones absorbed in steps 1 and 2.
    inv_lam_v = _inv_lambda(lam_v)
    inv_lam_v_other = _inv_lambda(lam_v_other)
    inv_lam_h_far = _inv_lambda(lam_h_far)
    A_new = scale_bond_axis(A_new, "u", inv_lam_v_other)
    A_new = scale_bond_axis(A_new, "d", inv_lam_v)
    A_new = scale_bond_axis(A_new, "l", inv_lam_h_far)

    B_new = scale_bond_axis(B_new, "u", inv_lam_v)
    B_new = scale_bond_axis(B_new, "d", inv_lam_v_other)
    B_new = scale_bond_axis(B_new, "r", inv_lam_h_far)

    # 10. Normalize each tensor
    norm_A = float(A_new.norm())
    if norm_A > EPS:
        A_new = A_new * (1.0 / norm_A)
    norm_B = float(B_new.norm())
    if norm_B > EPS:
        B_new = B_new * (1.0 / norm_B)

    return A_new, B_new, lam_h_new


def _simple_update_2site_vertical_tensor(
    A: Tensor,
    B: Tensor,
    gate: Tensor,
    lam_h: jax.Array,
    lam_v: jax.Array,
    max_D: int,
    *,
    lam_v_far: jax.Array | None = None,
    lam_h_other: jax.Array | None = None,
    pin_sectors: bool = True,
) -> tuple[Tensor, Tensor, jax.Array]:
    """2-site simple update on the vertical bond (A.d <-> B.u).

    Works polymorphically with DenseTensor and SymmetricTensor.  Returns bare
    Vidal ``Gamma`` tensors -- see the horizontal counterpart above, including
    the note on when the two optional spectra may be defaulted (#851).

    Args:
        A:     Top site tensor with labels (u, d, l, r, phys).
        B:     Bottom site tensor with labels (u, d, l, r, phys).
        gate:  Trotter gate with labels (si, sj, si_out, sj_out).
        lam_h: Spectrum of the bond on ``A.r`` and ``B.l``.
        lam_v: Spectrum of the bond being updated, ``A.d <-> B.u``.
        max_D: Maximum bond dimension after SVD.
        lam_v_far:   Spectrum of the *other* vertical bond, ``B.d <-> A.u``.
                     Defaults to ``lam_v``.
        lam_h_other: Spectrum of the *other* horizontal bond, ``B.r <-> A.l``.
                     Defaults to ``lam_h``.
        pin_sectors: Forwarded to :func:`_truncation_base_charges`.

    Returns:
        (A_new, B_new, lam_v_new).
    """
    lam_v_far = lam_v if lam_v_far is None else lam_v_far
    lam_h_other = lam_h if lam_h_other is None else lam_h_other

    # 1. Absorb outer lambdas onto A: u<-lam_v_far, l<-lam_h_other, r<-lam_h
    #    + shared lambda on A.d<-lam_v
    A_abs = scale_bond_axis(A, "u", lam_v_far)
    A_abs = scale_bond_axis(A_abs, "d", lam_v)
    A_abs = scale_bond_axis(A_abs, "l", lam_h_other)
    A_abs = scale_bond_axis(A_abs, "r", lam_h)

    # 2. Absorb outer lambdas onto B: d<-lam_v_far, l<-lam_h, r<-lam_h_other
    #    (NOT u -- that is the shared bond, already on A.d).  B is the mirror
    #    of A, so its l/r take the opposite pair to A's.
    B_abs = scale_bond_axis(B, "d", lam_v_far)
    B_abs = scale_bond_axis(B_abs, "l", lam_h)
    B_abs = scale_bond_axis(B_abs, "r", lam_h_other)

    if _is_fermionic_tensor(A_abs):
        # Steps 3-8, graded (#1035 §5 step 6).
        A_new, B_new, sigma = _graded_bond_update(
            A_abs,
            B_abs,
            gate,
            "d",
            "u",
            max_D,
            _truncation_base_charges(A, "d", pin_sectors),
        )
        lam_v_new = _normalise_lambda(sigma)
        return _finish_bond_update(
            A_new,
            B_new,
            lam_v_new,
            A_inv={"u": lam_v_far, "l": lam_h_other, "r": lam_h},
            B_inv={"d": lam_v_far, "l": lam_h, "r": lam_h_other},
        )

    # 3. Contract A.d with B.u
    A_top = A_abs.relabel("d", "shared")
    B_bottom = B_abs.relabels(
        {
            "u": "shared",
            "d": "d_B",
            "l": "l_B",
            "r": "r_B",
            "phys": "phys_B",
        }
    )
    theta = contract(A_top, B_bottom)

    # 4. Apply gate
    theta = theta.relabel("phys", "si")
    theta = theta.relabel("phys_B", "sj")
    theta = contract(theta, gate)

    # 5. Truncated SVD.  See the horizontal counterpart for why the canonical
    #    charge layout is imposed only on the fermionic path (#563, #865).
    base_charges = _truncation_base_charges(A, "d", pin_sectors)
    U, sigma, Vh, s_full = truncated_svd(
        theta,
        left_labels=["u", "l", "r", "si_out"],
        right_labels=["d_B", "l_B", "r_B", "sj_out"],
        new_bond_label="bond_new",
        max_singular_values=max_D,
        base_charges=base_charges,
    )

    # 6. New lambda, normalised to max 1.
    lam_v_new = _normalise_lambda(sigma)

    # 7. Reconstruct A_new from U: labels are (u, l, r, si_out, bond_new)
    #    Transpose so bond_new is in the d position: (u, bond_new, l, r, si_out)
    #    Gamma stays BARE -- see the horizontal counterpart above (#667).
    A_new = U.permute_legs((0, 4, 1, 2, 3))
    A_new = A_new.relabels({"bond_new": "d", "si_out": "phys"})

    # 8. Reconstruct B_new from Vh: labels are (bond_new, d_B, l_B, r_B, sj_out)
    #    Transpose so bond_new is in the u position: (bond_new, d_B, l_B, r_B, sj_out)
    #    Already in the right order for (u, d, l, r, phys)
    B_new = Vh.relabels(
        {"bond_new": "u", "d_B": "d", "l_B": "l", "r_B": "r", "sj_out": "phys"}
    )

    # 9. Remove outer lambdas -- exactly the ones absorbed in steps 1 and 2.
    inv_lam_v_far = _inv_lambda(lam_v_far)
    inv_lam_h = _inv_lambda(lam_h)
    inv_lam_h_other = _inv_lambda(lam_h_other)
    A_new = scale_bond_axis(A_new, "u", inv_lam_v_far)
    A_new = scale_bond_axis(A_new, "l", inv_lam_h_other)
    A_new = scale_bond_axis(A_new, "r", inv_lam_h)

    B_new = scale_bond_axis(B_new, "d", inv_lam_v_far)
    B_new = scale_bond_axis(B_new, "l", inv_lam_h)
    B_new = scale_bond_axis(B_new, "r", inv_lam_h_other)

    # 10. Normalize each tensor
    norm_A = float(A_new.norm())
    if norm_A > EPS:
        A_new = A_new * (1.0 / norm_A)
    norm_B = float(B_new.norm())
    if norm_B > EPS:
        B_new = B_new * (1.0 / norm_B)

    return A_new, B_new, lam_v_new


def _make_trotter_gate_tensor(
    hamiltonian_gate: jax.Array | Tensor,
    dt: float,
    site_tensor: Tensor | None = None,
) -> Tensor:
    """Build the Trotter gate exp(-dt * H) as a 4-leg Tensor.

    When *site_tensor* is provided, the gate indices use the same symmetry
    and physical charges as the site tensor's physical leg.  If the site
    tensor is a ``SymmetricTensor``, the gate is built via ``from_dense``
    so that it matches the type and can be contracted directly.

    Args:
        hamiltonian_gate: 2-site Hamiltonian as (d,d,d,d) array or Tensor.
        dt: Imaginary time step.
        site_tensor: Optional reference tensor whose physical index provides
                     symmetry and charge information for the gate.

    Returns:
        Tensor with labels (si, sj, si_out, sj_out).
    """
    if isinstance(hamiltonian_gate, Tensor):
        H_dense = hamiltonian_gate.todense()
    else:
        H_dense = jnp.asarray(hamiltonian_gate)

    d = H_dense.shape[0]
    H_mat = H_dense.reshape(d * d, d * d)
    H_mat = 0.5 * (H_mat + H_mat.conj().T)
    eigvals, eigvecs = jnp.linalg.eigh(H_mat)
    gate_mat = eigvecs @ jnp.diag(jnp.exp(-dt * eigvals)) @ eigvecs.conj().T
    # The sweeps contract the FIRST pair (si, sj) with the state's physical
    # legs and keep (si_out, sj_out) as the new ones, so axes 0/1 must hold
    # the matrix COLUMNS (inputs): G[i1,i2,o1,o2] = U[(o1 o2),(i1 i2)] = U.T
    # reshaped.  A plain reshape put the rows there, which applied
    # exp(-dt*H^T) -- invisible for every real-symmetric gate, but a complex
    # Hermitian Sy-type gate drove the state to the ground state of -H while
    # the (corrected, #966) energy measured +H: the opposite extremum
    # (#968 review).
    gate_4leg = gate_mat.T.reshape(d, d, d, d)

    # Derive index metadata from site tensor's physical leg if available
    if site_tensor is not None:
        phys_idx = site_tensor.indices[-1]  # last leg = phys
        sym = phys_idx.symmetry
        charges = phys_idx.charges
        ket_flow = phys_idx.flow
    else:
        sym = U1Symmetry()
        charges = np.zeros(d, dtype=np.int32)
        ket_flow = FlowDirection.IN

    # si/sj contract against the site's phys legs, so they take the OPPOSITE
    # flow with the same charges -- the one convention on which block-sparse
    # (pairs by charge value) and dense (pairs by position) contraction agree
    # (#834).  Same-flow legs put each product block on the key
    # Q_theta - 2(q_si + q_sj) and dropped every q_si + q_sj != 0 sector
    # without a warning; the OUT si_out then came back as an OUT phys leg
    # (#889).  si_out/sj_out become the new phys legs, so they take the
    # site's own flow.
    gate_in_flow = FlowDirection(-int(ket_flow))
    indices = (
        TensorIndex.from_charges(sym, charges.copy(), gate_in_flow, label="si"),
        TensorIndex.from_charges(sym, charges.copy(), gate_in_flow, label="sj"),
        TensorIndex.from_charges(sym, charges.copy(), ket_flow, label="si_out"),
        TensorIndex.from_charges(sym, charges.copy(), ket_flow, label="sj_out"),
    )

    if isinstance(site_tensor, SymmetricTensor):
        return SymmetricTensor.from_dense(gate_4leg, indices)

    return DenseTensor(gate_4leg, indices)
