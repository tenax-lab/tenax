"""Stable automatic differentiation utilities for iPEPS.

Implements the solutions from Francuz et al., Phys. Rev. Research 7, 013237
(2025) for stable AD through CTM:

1. Custom truncated SVD with Lorentzian regularization for degenerate singular
   values and the full truncation correction term.
2. CTM fixed-point implicit differentiation (avoids storing all CTM iterations).
3. Gauge fixing for element-wise CTM convergence.
"""

from __future__ import annotations

import logging
import math
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import gmres as jax_gmres

from tenax.algorithms._ad_primitives import (
    CTMRGGradientError as CTMRGGradientError,
)
from tenax.algorithms._ad_primitives import (
    _fix_svd_signs as _fix_svd_signs,
)
from tenax.algorithms._ad_primitives import (
    _svd_sector_backward as _svd_sector_backward,
)
from tenax.algorithms._ad_primitives import (
    regularized_eigh as regularized_eigh,
)
from tenax.algorithms._ad_primitives import (
    regularized_svd as regularized_svd,
)
from tenax.algorithms._ad_primitives import (
    truncated_svd_ad as truncated_svd_ad,
)
from tenax.algorithms._ad_primitives import (
    truncated_svd_ad_vh_only as truncated_svd_ad_vh_only,
)
from tenax.algorithms._ad_primitives import (
    truncated_svd_symmetric_ad as truncated_svd_symmetric_ad,
)
from tenax.algorithms._arnoldi import (
    arnoldi_spectral_radius as arnoldi_spectral_radius,
)
from tenax.algorithms._ctm_tensor import (
    CTMTensorEnv,
    _build_double_layer_tensor,
    _ctm_tensor_sweep_multisite,
    initialize_ctm_tensor_env,
)
from tenax.algorithms._ctm_tensor import (
    _ctm_sv_diff as _ctm_sv_diff_tensor,
)
from tenax.algorithms._ctm_tensor import (
    _forced_corner_rank as _forced_corner_rank,
)
from tenax.algorithms._ctm_tensor import (
    _max_virtual_bond_dim as _max_virtual_bond_dim,
)
from tenax.algorithms._split_ctm_tensor import (
    _split_ctm_tensor_sweep,
    ctm_split_tensor,
)
from tenax.algorithms.ipeps_config import CTMConfig, resolve_forward_gauge
from tenax.contraction.contractor import contract
from tenax.linalg import _dense_svd

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 2. Config tuple helpers (shared by all CTM AD paths)
# ---------------------------------------------------------------------------


_PM_STR_TO_INT = {"eigh": 0, "qr": 1, "svd": 2}
_PM_INT_TO_STR = {0: "eigh", 1: "qr", 2: "svd"}


_CONV_METHOD_STR_TO_INT = {"sv": 0, "elementwise": 1}
_CONV_METHOD_INT_TO_STR = {0: "sv", 1: "elementwise"}


# Any value missing here is silently encoded as 0 == "auto" by the ``.get``
# below, so a new ``projector_backward`` spelling that is not added to BOTH
# maps round-trips to "auto" at the JIT boundary and is quietly ignored.
# "flow" (#983) is exactly such a value -- omitting it would re-freeze the
# 2x2 projectors on the very explicit-AD path the option exists to fix.
_PB_STR_TO_INT = {"auto": 0, "standard": 1, "lorentzian": 2, "flow": 3}
_PB_INT_TO_STR = {0: "auto", 1: "standard", 2: "lorentzian", 3: "flow"}


# The legacy ``ad_utils`` CTM paths (``ctm_tensor_converge``,
# ``ctm_tensor_converge_explicit``) are not the implicit-AD fixed point, so the
# ``forward_gauge="auto"`` default resolves to "phase" here -- never to
# "bond_phase", which these paths refuse, and never to "qr": the int encoding
# below sends every unknown spelling to 0 == "qr" via ``.get(..., 0)``, so an
# unresolved "auto" reaching it would silently switch a default run from the
# phase gauge to QR.
_FG_STR_TO_INT = {"qr": 0, "sigma": 1, "phase": 2, "none": 3, "bond_phase": 4}
_FG_INT_TO_STR = {v: k for k, v in _FG_STR_TO_INT.items()}


def _legacy_forward_gauge(config) -> str:
    """The concrete gauge a legacy ``ad_utils`` path runs for ``config``.

    Resolves ``"auto"`` as a non-implicit path (-> ``"phase"``); explicit
    values pass through.  Duck-typed configs without the attribute keep the
    historical ``"qr"``.
    """
    if getattr(config, "ctm_mixing", 0.0) > 0.0:
        # CTMConfig admits ``"auto"`` with mixing (it is bond_phase on the
        # fused implicit path); these paths resolve it to phase and implement
        # no mixing, so refuse rather than silently run unmixed (#1060).
        raise ValueError(
            f"ctm_mixing={config.ctm_mixing!r} is not implemented on the legacy "
            "ad_utils CTM paths; use optimize_gs_ad's implicit-AD path with "
            "forward_gauge='bond_phase' (or the 'auto' default)."
        )
    if getattr(config, "ctm_anderson_depth", 0) > 0:
        # Same reason as mixing (#1264).
        raise ValueError(
            f"ctm_anderson_depth={config.ctm_anderson_depth!r} is not "
            "implemented on the legacy ad_utils CTM paths; use optimize_gs_ad's "
            "implicit-AD path with forward_gauge='bond_phase' (or the 'auto' "
            "default)."
        )
    return resolve_forward_gauge(
        getattr(config, "forward_gauge", "qr"), implicit_ad=False
    )


def _config_to_tuple(config) -> tuple:
    """Pack CTMConfig into a hashable tuple for JAX tracing."""
    return (
        config.chi,
        config.max_iter,
        config.conv_tol,
        int(config.renormalize),
        _PM_STR_TO_INT.get(config.projector_method, 0),
        config.min_iter,
        int(getattr(config, "ad_regularize_svd", True)),
        int(getattr(config, "gmres_precondition", True)),
        {"vjp": 0, "gmres": 1}.get(getattr(config, "ad_backward_method", "vjp"), 0),
        _CONV_METHOD_STR_TO_INT.get(getattr(config, "ctm_conv_method", "sv"), 0),
        _FG_STR_TO_INT.get(_legacy_forward_gauge(config), 0),
        _PB_STR_TO_INT.get(getattr(config, "projector_backward", "auto"), 0),
        int(getattr(config, "adjoint_arnoldi_precheck", True)),
        tuple(tuple(x) for x in config.chi_ramp)
        if getattr(config, "chi_ramp", None)
        else (),
    )


def _config_from_tuple(config_tuple: tuple):
    """Reconstruct CTMConfig from a packed tuple."""
    pm_int = config_tuple[4] if len(config_tuple) > 4 else 0
    min_iter = config_tuple[5] if len(config_tuple) > 5 else 10
    ad_regularize_svd = bool(config_tuple[6]) if len(config_tuple) > 6 else True
    gmres_precondition = bool(config_tuple[7]) if len(config_tuple) > 7 else False
    ad_bwd_int = config_tuple[8] if len(config_tuple) > 8 else 0
    ad_backward_method = {0: "vjp", 1: "gmres"}.get(ad_bwd_int, "vjp")
    conv_method_int = config_tuple[9] if len(config_tuple) > 9 else 0
    ctm_conv_method = _CONV_METHOD_INT_TO_STR.get(conv_method_int, "sv")
    forward_gauge_int = config_tuple[10] if len(config_tuple) > 10 else 0
    forward_gauge = _FG_INT_TO_STR.get(forward_gauge_int, "qr")
    pb_int = config_tuple[11] if len(config_tuple) > 11 else 0
    projector_backward = _PB_INT_TO_STR.get(pb_int, "auto")
    adjoint_arnoldi_precheck = (
        bool(config_tuple[12]) if len(config_tuple) > 12 else True
    )
    chi_ramp_encoded = config_tuple[13] if len(config_tuple) > 13 else ()
    chi_ramp = [tuple(x) for x in chi_ramp_encoded] if chi_ramp_encoded else None
    return CTMConfig(
        chi=config_tuple[0],
        max_iter=config_tuple[1],
        conv_tol=config_tuple[2],
        renormalize=bool(config_tuple[3]),
        projector_method=_PM_INT_TO_STR.get(pm_int, "eigh"),
        min_iter=min_iter,
        ad_regularize_svd=ad_regularize_svd,
        gmres_precondition=gmres_precondition,
        ad_backward_method=ad_backward_method,
        ctm_conv_method=ctm_conv_method,
        forward_gauge=forward_gauge,
        projector_backward=projector_backward,
        adjoint_arnoldi_precheck=adjoint_arnoldi_precheck,
        chi_ramp=chi_ramp,
    )


# ---------------------------------------------------------------------------
# 3. Standard CTM (Tensor protocol) fixed-point implicit differentiation
# ---------------------------------------------------------------------------


def _wrap_tensor(data, original):
    """Wrap dense data back into a Tensor preserving the original index structure."""
    from tenax.core.tensor import SymmetricTensor

    if isinstance(original, SymmetricTensor):
        return SymmetricTensor.from_dense(data, original.indices, tol=float("inf"))
    return type(original)(data, original.indices)


def _transfer_matrix_leading_eigvec(T_dense, n_iter=30):
    """Compute leading right eigenvector of the double-layer transfer matrix.

    T_dense has shape (chi, D2, chi).  The transfer matrix is
    T_{(a,c),(b,d)} = T_{a,D2,b} * conj(T_{c,D2,d}) summed over D2.
    """
    chi = T_dense.shape[0]
    rho = jnp.eye(chi, dtype=T_dense.dtype)
    for _ in range(n_iter):
        # rho_new = sum_D2 T^* . rho . T^T
        rho = jnp.einsum("aib,cd,cid->ab", T_dense.conj(), rho, T_dense)
        rho = rho / (jnp.linalg.norm(rho) + 1e-30)
    return rho


def _wrap_sigma(sigma_data, contract_idx, output_idx, env_tensor):
    """Wrap a dense sigma matrix as a Tensor matching *env_tensor*'s type.

    The sigma is a chi x chi gauge transform.  ``contract_idx`` is the
    TensorIndex of the env leg that sigma contracts with; ``output_idx`` is
    the TensorIndex for the resulting (free) leg.

    For DenseTensor envs this creates a DenseTensor.
    For SymmetricTensor envs this creates a SymmetricTensor via from_dense,
    preserving block-sparse structure (sigma is block-diagonal when the
    transfer matrix respects the symmetry, which it does by construction).
    """
    from tenax.core.tensor import DenseTensor, SymmetricTensor

    indices = (output_idx, contract_idx)
    if isinstance(env_tensor, SymmetricTensor):
        return SymmetricTensor.from_dense(sigma_data, indices, tol=float("inf"))
    return DenseTensor(sigma_data, indices)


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


def _apply_sigma_to_corner(corner, s_left_data, s_right_data, left_label, right_label):
    """Apply sigma gauge to a corner: s_left^H @ corner @ s_right.

    ``s_left^H`` contracts with the leg labeled ``left_label``; ``s_right``
    contracts with the leg labeled ``right_label``.  Legs are found by
    label, not position (#798) — the 2x2 sweep leaves corners axis-reversed
    and label-based `contract` is indifferent to that, so this function
    must be too.
    """
    idx0 = _index_by_label(corner, left_label)
    idx1 = _index_by_label(corner, right_label)
    # Temporary output labels — must not collide with existing labels
    tmp0 = ("_sigma_out", idx0.label)
    tmp1 = ("_sigma_out", idx1.label)

    # s_left^H: conjugate transpose. Row index = output (tmp0), col = idx0 (contracts).
    s_left_dag = _wrap_sigma(s_left_data.conj().T, idx0, idx0.relabel(tmp0), corner)
    # s_right: row index = idx1 (contracts), col = output (tmp1).
    # Sigma has shape (chi, chi) with layout (output, contract) — but here
    # we need (contract, output) so transpose the data.
    s_right = _wrap_sigma(s_right_data.T, idx1, idx1.relabel(tmp1), corner)
    # Contract: s_left_dag @ corner @ s_right
    # s_left_dag has labels (tmp0, idx0.label), corner has (idx0.label, idx1.label)
    # -> intermediate has (tmp0, idx1.label)
    # s_right has labels (tmp1, idx1.label) -> result has (tmp0, tmp1)
    result = contract(s_left_dag, corner, s_right)
    return result.relabel(tmp0, idx0.label).relabel(tmp1, idx1.label)


def _apply_sigma_to_edge(edge, s_data, bra_label, ket_label):
    """Apply sigma gauge to an edge: s^H on ``bra_label``, s on ``ket_label``.

    The same sigma acts on both chi legs (they live on the same bond
    family).  Legs are found by label, not position (#798): T3 and T4 are
    *stored* axis-reversed relative to the ring order (``(t3_r, d2, t3_l)``
    and ``(t4_d, l2, t4_u)``), so a positional read puts the conjugated
    factor on the wrong side of those edges.  Invisible for real
    environments (s^H = s^T), wrong for complex ones — and either way the
    read should not depend on storage order.
    """
    idx_l = _index_by_label(edge, bra_label)
    idx_r = _index_by_label(edge, ket_label)
    tmp_l = ("_sigma_out", idx_l.label)
    tmp_r = ("_sigma_out", idx_r.label)

    # s^H on the left chi leg: (tmp_l, idx_l.label)
    s_dag = _wrap_sigma(s_data.conj().T, idx_l, idx_l.relabel(tmp_l), edge)
    # s on the right chi leg: (tmp_r, idx_r.label) with transposed data
    s_right = _wrap_sigma(s_data.T, idx_r, idx_r.relabel(tmp_r), edge)
    result = contract(s_dag, edge, s_right)
    return result.relabel(tmp_l, idx_l.label).relabel(tmp_r, idx_r.label)


def _sigma_gauge_fix_env(env_new, env_old):
    """Fix gauge via transfer-matrix eigenvector alignment (sigma gauge).

    Aligns env_new to env_old so that the environment converges element-wise
    (not just spectrally). Based on arxiv:2311.11894.

    Sigma computation densifies edge tensors (chi x D^2 x chi) for the
    power-method transfer-matrix eigenvector — this is acceptable because
    the edge tensor size is at most chi x D^2 x chi (e.g. 16 x 9 x 16 =
    2304 elements at chi=16, D=3), which is always small.

    Sigma application uses label-based Tensor contractions, preserving
    SymmetricTensor type when the environment carries one.  The sigma
    matrix itself is chi x chi (small), wrapped as the same Tensor type
    as the environment.

    Returns ``env_new`` unaligned when its shapes differ from ``env_old``'s
    (static check; e.g. the sweep after a chi bump, #975): an alignment
    needs a reference at the same chi, so it resets across a chi change, as
    ``"bond_phase"`` falls back on a chi-inventory change.
    """
    if any(
        tuple(i.dim for i in getattr(env_new, f).indices)
        != tuple(i.dim for i in getattr(env_old, f).indices)
        for f in ("C1", "C2", "C3", "C4", "T1", "T2", "T3", "T4")
    ):
        return env_new
    # Densify edge tensors for sigma computation (small: chi x D^2 x chi).
    T1_n_d = env_new.T1.todense()
    T2_n_d = env_new.T2.todense()
    T3_n_d = env_new.T3.todense()
    T4_n_d = env_new.T4.todense()
    T1_o_d = env_old.T1.todense()
    T2_o_d = env_old.T2.todense()
    T3_o_d = env_old.T3.todense()
    T4_o_d = env_old.T4.todense()

    def _compute_sigma(T_new, T_old):
        """Compute sigma = Q_new @ Q_old^H from transfer matrix eigenvectors."""
        rho_new = _transfer_matrix_leading_eigvec(T_new)
        rho_old = _transfer_matrix_leading_eigvec(T_old)
        Q_new, R_new = jnp.linalg.qr(rho_new)
        Q_old, R_old = jnp.linalg.qr(rho_old)
        signs_new = jnp.sign(jnp.diag(R_new))
        signs_old = jnp.sign(jnp.diag(R_old))
        signs_new = jnp.where(signs_new == 0, 1.0, signs_new)
        signs_old = jnp.where(signs_old == 0, 1.0, signs_old)
        Q_new = Q_new * signs_new[None, :]
        Q_old = Q_old * signs_old[None, :]
        return Q_new @ Q_old.conj().T

    # stop_gradient on the sigmas: at the converged fixed point sigma = I,
    # so its derivative w.r.t. the environment is not needed for implicit
    # differentiation — only the CTM step Jacobian matters.  Without this,
    # the QR inside _compute_sigma produces NaN VJPs when the transfer-matrix
    # eigenvector density matrix is rank-deficient (chi > D^2).
    s1 = jax.lax.stop_gradient(_compute_sigma(T1_n_d, T1_o_d))
    s2 = jax.lax.stop_gradient(_compute_sigma(T2_n_d, T2_o_d))
    s3 = jax.lax.stop_gradient(_compute_sigma(T3_n_d, T3_o_d))
    s4 = jax.lax.stop_gradient(_compute_sigma(T4_n_d, T4_o_d))

    # Apply sigma to corners and edges, identifying legs BY LABEL (#798).
    # Bond map (verified connectivity, see _ctm_tensor_energy.py):
    #   top row (s1):    c1_r <-> t1_l,  t1_r <-> c2_l
    #   right col (s2):  c2_d <-> t2_u,  t2_d <-> c3_u
    #   bottom row (s3): c3_l <-> t3_l,  t3_r <-> c4_u
    #   left col (s4):   c4_r <-> t4_u,  t4_d <-> c1_d
    # Around the ring each bond gets its sigma once conjugated (bra, the
    # in-leg) and once plain (ket, the out-leg), so contracting any bond
    # yields s s^H = 1: the transform is a pure gauge and gauge-invariant
    # content is exactly preserved.  The old positional read applied bond
    # gauges to the wrong legs — on the 2x2 layout for C1-C3 (the sweep
    # writes corners axis-reversed) and on the canonical layout for C4
    # (stored (c4_r, c4_u), reverse of the ring order assumed here) — which
    # is not a gauge transform at all and corrupted the environment on
    # every sigma-gauged sweep (energy off by O(1e-3) at D=2, O(1e-2) at
    # D=3).  Preserves SymmetricTensor type via label-based contraction.
    C1_f = _apply_sigma_to_corner(env_new.C1, s4, s1, "c1_d", "c1_r")
    C2_f = _apply_sigma_to_corner(env_new.C2, s1, s2, "c2_l", "c2_d")
    C3_f = _apply_sigma_to_corner(env_new.C3, s2, s3, "c3_u", "c3_l")
    C4_f = _apply_sigma_to_corner(env_new.C4, s3, s4, "c4_u", "c4_r")

    # Edges: s^H on the ring in-leg, s on the ring out-leg.
    T1_f = _apply_sigma_to_edge(env_new.T1, s1, "t1_l", "t1_r")
    T2_f = _apply_sigma_to_edge(env_new.T2, s2, "t2_u", "t2_d")
    T3_f = _apply_sigma_to_edge(env_new.T3, s3, "t3_l", "t3_r")
    T4_f = _apply_sigma_to_edge(env_new.T4, s4, "t4_u", "t4_d")

    return CTMTensorEnv(
        C1=C1_f,
        C2=C2_f,
        C3=C3_f,
        C4=C4_f,
        T1=T1_f,
        T2=T2_f,
        T3=T3_f,
        T4=T4_f,
    )


def _sigma_gauge_fix_ctm_tensor(env_new, env_old):
    """Fix gauge of CTMTensorEnv via transfer-matrix eigenvector alignment.

    Computes sigma matrices from the leading eigenvectors of the transfer
    matrices of ``env_new`` and ``env_old``, then applies them so that
    ``env_new`` converges to ``env_old`` element-wise (not just spectrally).

    This is the gauge-fixing approach from arxiv:2311.11894, used by YASTN
    to make the VJP backward Neumann series converge.

    Sigma application is label-based (#798): it delegates to
    ``_sigma_gauge_fix_env`` (this module), which identifies every corner
    and edge leg by label against the verified bond connectivity of
    ``_ctm_tensor_energy`` (top s1: c1_r<->t1_l, t1_r<->c2_l; right s2:
    c2_d<->t2_u, t2_d<->c3_u; bottom s3: c3_l<->t3_l, t3_r<->c4_u; left
    s4: c4_r<->t4_u, t4_d<->c1_d).  The previous implementation here read
    corner legs positionally from ``todense()`` arrays and hardcoded a C4
    map that contradicted that connectivity (sigma_bottom on c4_r,
    sigma_left on c4_u), so a bond gauge could land on the wrong leg --
    on the 2x2 sweep's axis-reversed corner layout for C1-C3 and on the
    canonical layout for C4 -- which is not a gauge transform at all
    (measured: |dE| = 6.9e-03 per application on a random D=2 state at
    chi=6; invisible only when lattice symmetry makes all four sigmas
    coincide).

    After the sigma alignment, the residual global U(1) phase per tensor
    is removed by aligning with ``env_old`` (kept from the original
    implementation: sigma pins the bond gauges only up to a per-tensor
    phase, which is itself a pure gauge for the energy but shows up in
    element-wise convergence checks).
    """
    fixed = _sigma_gauge_fix_env(env_new, env_old)

    def _fix_phase(fixed_t, old_t):
        """Remove residual global U(1) phase by aligning with the old tensor.

        The label-based contraction in ``_sigma_gauge_fix_env`` does not
        guarantee the output axis order matches ``old_t``'s storage order,
        so the overlap is computed after permuting to ``old_t``'s label
        order -- an element-wise dot across mismatched axes would compute
        a meaningless (though still unit-modulus, hence harmless-to-energy)
        phase.
        """
        old_labels = tuple(i.label for i in old_t.indices)
        fixed_labels = tuple(i.label for i in fixed_t.indices)
        perm = tuple(fixed_labels.index(lab) for lab in old_labels)
        fixed_aligned = jnp.transpose(fixed_t.todense(), perm)
        dot = jnp.sum(old_t.todense().ravel().conj() * fixed_aligned.ravel())
        phase = dot / (jnp.abs(dot) + 1e-30)
        return fixed_t * jnp.conj(phase)

    return CTMTensorEnv(
        C1=_fix_phase(fixed.C1, env_old.C1),
        C2=_fix_phase(fixed.C2, env_old.C2),
        C3=_fix_phase(fixed.C3, env_old.C3),
        C4=_fix_phase(fixed.C4, env_old.C4),
        T1=_fix_phase(fixed.T1, env_old.T1),
        T2=_fix_phase(fixed.T2, env_old.T2),
        T3=_fix_phase(fixed.T3, env_old.T3),
        T4=_fix_phase(fixed.T4, env_old.T4),
    )


def _gauge_fix_ctm_tensor(env):
    """Fix gauge of CTMTensorEnv via QR decomposition of corners.

    Performs dense QR on corner and edge arrays, then wraps results back
    into Tensor objects preserving the original index structure.  All
    dense operations (``todense()``, ``jnp.linalg.qr``, ``jnp.einsum``)
    are JAX-differentiable.

    For SymmetricTensor with trivial charges (all zeros), the dense
    round-trip is cheap (single block).  For non-trivial charges, the
    ``from_dense(..., tol=inf)`` wrapping preserves the charge layout.
    """

    # Extract dense arrays — for SymmetricTensor with trivial charges
    # this is essentially free (single block covers the full tensor).
    C1, C2, C3, C4 = (c.todense() for c in (env.C1, env.C2, env.C3, env.C4))
    T1, T2, T3, T4 = (t.todense() for t in (env.T1, env.T2, env.T3, env.T4))

    def _sign_fixed_qr(M):
        """QR with positive diagonal on R (removes sign ambiguity)."""
        Q, R = jnp.linalg.qr(M)
        signs = jnp.sign(jnp.diag(R))
        # Replace zeros with 1 to avoid multiplying by 0
        signs = jnp.where(signs == 0, 1.0, signs)
        return Q * signs[None, :], R * signs[:, None]

    # C1 = Q1 @ R1 → C1_new = R1, absorb Q1^H into T1 (left) and T4 (left)
    Q1, R1 = _sign_fixed_qr(C1)
    C1_new = R1
    T1_new = jnp.einsum("ab,bdc->adc", Q1.conj().T, T1)
    T4_new = jnp.einsum("ab,bdc->adc", Q1.conj().T, T4)

    # C2 = Q2 @ R2 → C2_new = R2, absorb Q2 into T1 (right) and Q2^H into T2 (top)
    Q2, R2 = _sign_fixed_qr(C2)
    C2_new = R2
    T1_new = jnp.einsum("adb,bc->adc", T1_new, Q2)
    T2_new = jnp.einsum("ab,bdc->adc", Q2.conj().T, T2)

    # C3 = Q3 @ R3 → C3_new = R3, absorb Q3 into T2 (bottom) and T3 (right)
    Q3, R3 = _sign_fixed_qr(C3)
    C3_new = R3
    T2_new = jnp.einsum("adb,bc->adc", T2_new, Q3)
    T3_new = jnp.einsum("adb,bc->adc", T3, Q3)

    # C4 = Q4 @ R4 → C4_new = R4, absorb Q4^H into T3 (left) and Q4 into T4 (bottom)
    Q4, R4 = _sign_fixed_qr(C4)
    C4_new = R4
    T3_new = jnp.einsum("ab,bdc->adc", Q4.conj().T, T3_new)
    T4_new = jnp.einsum("adb,bc->adc", T4_new, Q4)

    return CTMTensorEnv(
        C1=_wrap_tensor(C1_new, env.C1),
        C2=_wrap_tensor(C2_new, env.C2),
        C3=_wrap_tensor(C3_new, env.C3),
        C4=_wrap_tensor(C4_new, env.C4),
        T1=_wrap_tensor(T1_new, env.T1),
        T2=_wrap_tensor(T2_new, env.T2),
        T3=_wrap_tensor(T3_new, env.T3),
        T4=_wrap_tensor(T4_new, env.T4),
    )


_EPS_PHASE = 0.1  # threshold fraction for "large" element (variPEPS default)


def _frob_phase_fix(arr):
    """Frobenius-normalize and fix the global U(1) phase of a dense array.

    1. Normalize by Frobenius norm (differentiable; norm wrapped in
       ``stop_gradient`` so the backward only sees the tangential gradient
       component — see #362 for why the radial path through divide-by-norm
       produces NaN on SymmetricTensor with empty charge sectors).
    2. Fix the phase by making the first "large" element (|x| >= EPS_PHASE *
       max|arr|) real-positive (variPEPS ``_post_process_CTM_tensors``).

    Shared by :func:`_phase_fix_ctm_tensor` (fused env) and
    :func:`_phase_fix_split_ctm_tensor` (split env).
    """
    norm = jnp.linalg.norm(arr)
    arr = arr / jax.lax.stop_gradient(norm + 1e-30)
    # Find first element with |x| >= EPS_PHASE * max(|arr|)
    flat = arr.ravel()
    abs_flat = jnp.abs(flat)
    abs_max = jnp.max(abs_flat)
    threshold = _EPS_PHASE * abs_max
    # Use argmax on a mask to find the first qualifying element
    mask = abs_flat >= threshold
    # jnp.argmax returns first True in the mask
    idx = jnp.argmax(mask)
    val = flat[idx]
    phase = val / (jnp.abs(val) + 1e-30)
    return arr * jnp.conj(phase)


def _phase_fix_ctm_tensor(env):
    """Fix gauge of CTMTensorEnv via Frobenius normalization + phase fixing.

    For each corner and edge tensor:
    1. Normalize by Frobenius norm (differentiable).
    2. Fix the global U(1) phase by making the first large element
       real-positive (variPEPS ``_post_process_CTM_tensors`` approach).

    This is simpler than sigma gauge (no transfer matrix eigenvector
    computation) and works identically in Python loops and JIT while_loop.

    Uses todense/from_dense round-trip.  Environment tensors are small
    (chi x chi corners, chi x D^2 x chi edges), so this is acceptable.
    The from_dense re-projection into block structure is needed for
    numerical stability over many CTM sweeps.
    """
    C1 = _frob_phase_fix(env.C1.todense())
    C2 = _frob_phase_fix(env.C2.todense())
    C3 = _frob_phase_fix(env.C3.todense())
    C4 = _frob_phase_fix(env.C4.todense())
    T1 = _frob_phase_fix(env.T1.todense())
    T2 = _frob_phase_fix(env.T2.todense())
    T3 = _frob_phase_fix(env.T3.todense())
    T4 = _frob_phase_fix(env.T4.todense())

    return CTMTensorEnv(
        C1=_wrap_tensor(C1, env.C1),
        C2=_wrap_tensor(C2, env.C2),
        C3=_wrap_tensor(C3, env.C3),
        C4=_wrap_tensor(C4, env.C4),
        T1=_wrap_tensor(T1, env.T1),
        T2=_wrap_tensor(T2, env.T2),
        T3=_wrap_tensor(T3, env.T3),
        T4=_wrap_tensor(T4, env.T4),
    )


def _phase_fix_split_ctm_tensor(env):
    """Fix gauge of a ``SplitCTMTensorEnv`` (Γ phase-fix over its 12 tensors).

    The split env carries the same residual U(1) gauge freedom as the fused
    :class:`CTMTensorEnv`, but on a 12-tensor (4 corners + 8 ket/bra edge
    halves) layout.  Without a per-tensor gauge fix the converged split env
    has no *element-wise* fixed point: the rank-1-seeded corner spectrum
    ``[0.5, 0.5, 0, 0]`` leaves a degenerate 2-d subspace that rotates each
    sweep, so the residual oscillates forever while the gauge-invariant
    energy is machine-stable (#463).  Applying :func:`_frob_phase_fix` to
    each tensor pins that gauge, giving the element-wise fixed point the
    implicit Neumann backward (variPEPS Eq. 18-19) needs to converge.

    Mirrors :func:`_phase_fix_ctm_tensor` exactly — same per-tensor
    Frobenius-normalize + first-large-element phase fix, same
    ``todense``/``from_dense`` round-trip — but over the split fields.
    """
    C1 = _frob_phase_fix(env.C1.todense())
    C2 = _frob_phase_fix(env.C2.todense())
    C3 = _frob_phase_fix(env.C3.todense())
    C4 = _frob_phase_fix(env.C4.todense())
    T1k = _frob_phase_fix(env.T1_ket.todense())
    T1b = _frob_phase_fix(env.T1_bra.todense())
    T2k = _frob_phase_fix(env.T2_ket.todense())
    T2b = _frob_phase_fix(env.T2_bra.todense())
    T3k = _frob_phase_fix(env.T3_ket.todense())
    T3b = _frob_phase_fix(env.T3_bra.todense())
    T4k = _frob_phase_fix(env.T4_ket.todense())
    T4b = _frob_phase_fix(env.T4_bra.todense())

    from tenax.algorithms._split_ctm_tensor_init import SplitCTMTensorEnv

    return SplitCTMTensorEnv(
        C1=_wrap_tensor(C1, env.C1),
        C2=_wrap_tensor(C2, env.C2),
        C3=_wrap_tensor(C3, env.C3),
        C4=_wrap_tensor(C4, env.C4),
        T1_ket=_wrap_tensor(T1k, env.T1_ket),
        T1_bra=_wrap_tensor(T1b, env.T1_bra),
        T2_ket=_wrap_tensor(T2k, env.T2_ket),
        T2_bra=_wrap_tensor(T2b, env.T2_bra),
        T3_ket=_wrap_tensor(T3k, env.T3_ket),
        T3_bra=_wrap_tensor(T3b, env.T3_bra),
        T4_ket=_wrap_tensor(T4k, env.T4_ket),
        T4_bra=_wrap_tensor(T4b, env.T4_bra),
    )


# ---------------------------------------------------------------------------
# Per-bond (per-chi-index) phase gauge, referenced to the previous env (#841)
# ---------------------------------------------------------------------------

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

# An index whose weight in its component's Gram power is below this fraction
# of the component's largest is left unrotated (w = 1).  Its weight is a
# fourth power of the env amplitudes on that index (G = S S^H with S ~ |X|^2),
# so 1e-24 leaves indices of relative amplitude ~1e-6 and above fully aligned
# and only touches entries that are already at the 1e-12 level.
_BOND_WEIGHT_FLOOR = 1e-24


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


def _bond_structures_match(envs_new, envs_ref) -> bool:
    """Static check: same coords and identical chi-leg dims and charges.

    Charges and dims are static metadata (pytree aux data), so this is a
    Python-level branch that is safe under ``jit`` / ``vjp`` tracing.  A
    mismatch means the step changed the chi inventory (chi bump, sector
    reshuffle), where index-by-index alignment is undefined.
    """
    if set(envs_new) != set(envs_ref):
        return False
    for c in envs_new:
        for f, labs in _BOND_CHI_LEGS.items():
            t_new = getattr(envs_new[c], f)
            t_ref = getattr(envs_ref[c], f)
            if t_new.ndim != t_ref.ndim:
                return False
            for lab in labs:
                if _bond_leg_signature(t_new, lab) != _bond_leg_signature(t_ref, lab):
                    return False
    return True


def _bond_component_phases(G, components):
    """Unit-modulus per-index phases from a family Gram matrix ``G``.

    In the exact case ``G[i, k] = w_i conj(w_k) W[i, k]`` with ``W >= 0``, so
    ``G^n = D_w W^n D_w^H`` and column ``k`` of ``G^n`` carries ``w_i conj(w_k)``
    wherever ``(W^n)[i, k] > 0``.  ``W`` can be block-diagonal (Codex P2 on
    #1057): then an index outside the anchor's block gets no phase from it.
    So every connected component (static, :func:`_bond_static_components`)
    gets its own anchor, its heaviest index, and ``n = 2^m >= dim`` (by
    repeated squaring of that component alone, so a weak component cannot
    underflow against a strong one) covers any component's diameter.  The phases are
    exact up to ONE phase per component; :func:`_bond_phase_fix_envs` fixes
    those from the block overlaps.  Indices at (relative) zero weight in
    their component are left unrotated.
    """
    n = G.shape[0]
    w = jnp.ones((n,), dtype=G.dtype)
    for comp in components:
        # Square each component on its own, with its own rescale: a shared
        # rescale lets a weak component (e.g. 1e-12 of the dominant one)
        # underflow to zero after ~5 squarings, and its indices would then
        # be left unrotated (Codex P2 on #1057).
        Gc = G[np.ix_(comp, comp)]
        Pc = Gc
        for _ in range(max(1, math.ceil(math.log2(max(len(comp), 2)))) + 1):
            Pc = Pc @ Pc
            # A positive rescale changes no phase: keep it out of the VJP.
            scale = jax.lax.stop_gradient(jnp.max(jnp.abs(Pc)))
            Pc = Pc / jnp.where(scale > 0, scale, 1.0)
        anchor = jnp.argmax(jnp.real(jnp.diagonal(Gc)))
        v = Pc[:, anchor]
        absv = jnp.abs(v)
        keep = absv > _BOND_WEIGHT_FLOOR * jnp.max(absv)
        # Fence the ARGUMENT (not just the output) so an unkept index never
        # divides by zero in either the primal or the VJP.
        v_safe = jnp.where(keep, v, jnp.ones_like(v))
        w = w.at[comp].set(v_safe / jnp.abs(v_safe))
    return w


def _bond_static_components(families, blocks, axes, fam_of, dims):
    """Connected components of every family's Gram pattern, from charges only.

    ``G_F`` couples chi indices ``i, k`` of family ``F`` iff some tensor on
    the family has overlap entries in rows (or columns) ``i`` and ``k`` of
    one column (row).  Each stored block is dense, so the pattern -- and its
    components -- is fixed by the block structure: static under ``jit``.
    A DenseTensor is one full block, i.e. one component per family.

    Known limit (Codex P2 on #1057): components come from the block
    STRUCTURE, not the values.  A stored block whose entries split a family
    into numerically disconnected pieces (e.g. a dense env with diagonal
    chi x chi slices, or exact zeros from rank deficiency) is still one
    component here, so only the anchor's piece is aligned.  The components
    must be static under ``jit``; a value-dependent split would need a
    traced connectivity pass.  The failure is loud, not silent: the leftover
    per-piece sign keeps the forward from an element-wise fixed point, and
    the #841 stationarity guard warns.

    Families are referred to by their position in ``families``; ``dims``
    gives each family's chi dimension.  Returns ``(comps, comp_of)``:
    ``comps[f]`` is the list of index arrays of family ``f``'s components
    (an index no block touches is its own, dead, component) and
    ``comp_of[(f, i)]`` the component of index ``i``.
    """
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

    for key, blks in blocks.items():
        c, f = key
        out_l, in_l = _BOND_CHI_LEGS[f]
        fa, fb = fam_of[(c, out_l)], fam_of[(c, in_l)]
        a, b = axes[key]
        for _bk, _blk, pos in blks:
            ia, ib = pos[a], pos[b]
            if len(ia) == 0 or len(ib) == 0:
                continue
            # rows of S (out-leg family) are coupled through shared columns
            for i in ia:
                union(("f", fa, int(i)), ("col", key, int(ib[0])))
            for j in ib:
                union(("col", key, int(j)), ("f", fa, int(ia[0])))
            # columns of S (in-leg family) are coupled through shared rows
            for j in ib:
                union(("f", fb, int(j)), ("row", key, int(ia[0])))
            for i in ia:
                union(("row", key, int(i)), ("f", fb, int(ib[0])))

    comps: dict = {}
    comp_of: dict = {}
    for fi in range(len(families)):
        groups: dict = {}
        for i in range(dims[fi]):
            groups.setdefault(find(("f", fi, i)), []).append(i)
        lst = sorted((np.asarray(g) for g in groups.values()), key=lambda g: g[0])
        comps[fi] = lst
        for ci, g in enumerate(lst):
            for i in g:
                comp_of[(fi, int(i))] = ci
    return comps, comp_of


def _bond_component_sync(families, S, w_fam, comps, comp_of, blocks, axes, fam_of):
    """Residual phase per (family, component) after level-1 alignment.

    Relations (one per tensor ``X`` and (out-component, in-component) patch
    its blocks touch): ``B = t_X conj(sigma_a) sigma_b |B|``, with ``B`` the
    level-1-aligned overlap summed over the patch.  The schedule of which
    unknown each round determines, and from which candidate relations, is
    static (block structure only); which candidate is used is the heaviest
    ``|B|`` at run time.  Unknowns no relation reaches keep phase 1.
    Returns ``{(family, component): phase}``.
    """
    multi = {fi for fi in range(len(families)) if len(comps[fi]) > 1}
    sig = {
        (fi, ci): None for fi in range(len(families)) for ci in range(len(comps[fi]))
    }
    one = jnp.ones((), dtype=next(iter(w_fam.values())).dtype)
    if not multi:
        return {k: one for k in sig}

    # Static relations: (tensor key, sigma_a node, sigma_b node, rows, cols).
    rel_keys = {}
    for key, blks in blocks.items():
        c, f = key
        out_l, in_l = _BOND_CHI_LEGS[f]
        fa, fb = fam_of[(c, out_l)], fam_of[(c, in_l)]
        a, b = axes[key]
        for _bk, _blk, pos in blks:
            if len(pos[a]) == 0 or len(pos[b]) == 0:
                continue
            ca = comp_of[(fa, int(pos[a][0]))]
            cb = comp_of[(fb, int(pos[b][0]))]
            rel_keys[(key, (fa, ca), (fb, cb))] = (comps[fa][ca], comps[fb][cb])
    relations = list(rel_keys.items())

    # Pin the largest component of every family (a uniform family phase is a
    # per-tensor phase, which stage 3 sets).
    known = set()
    for fi in range(len(families)):
        big = max(range(len(comps[fi])), key=lambda ci: len(comps[fi][ci]))
        known.add(("s", (fi, big)))
    rounds = []
    while True:
        newly: dict = {}
        for r, ((key, na, nb), _idx) in enumerate(relations):
            vars_ = {("t", key)} if na == nb else {("t", key), ("s", na), ("s", nb)}
            unknown = [v for v in vars_ if v not in known]
            if len(unknown) == 1:
                newly.setdefault(unknown[0], []).append(r)
        if not newly:
            # Every remaining relation has >= 2 unknowns.  The relations then
            # admit a phase family that preserves every relation value, and a
            # transformation preserving every patch's t conj(sigma_a) sigma_b
            # leaves every block of the env unchanged: pinning one unknown is
            # exact.  (Measured case: sectors a D^2 leg never couples, where
            # flipping one sector on every family is the identity.)
            pend = [
                v
                for (key, na, nb), _idx in relations
                for v in (
                    {("t", key)} if na == nb else {("t", key), ("s", na), ("s", nb)}
                )
                if v not in known
            ]
            if not pend:
                break
            pin = min(pend, key=repr)
            rounds.append({pin: []})
            known.add(pin)
            continue
        rounds.append(newly)
        known |= set(newly)

    # Patch overlaps after level 1: S' = S * (w_a (x) conj(w_b)).
    beta, weight = [], []
    for (key, na, nb), (ra, cb_idx) in relations:
        wa = w_fam[na[0]][ra]
        wb = w_fam[nb[0]][cb_idx]
        Bv = jnp.sum(S[key][np.ix_(ra, cb_idx)] * wa[:, None] * jnp.conj(wb)[None, :])
        aB = jnp.abs(Bv)
        B_safe = jnp.where(aB > 0, Bv, jnp.ones_like(Bv))
        beta.append(B_safe / jnp.abs(B_safe))
        weight.append(jax.lax.stop_gradient(aB))

    # Every sigma starts at 1 (the pinned ones stay there; unreached ones
    # keep it); each round only reads values set by earlier rounds.
    val = {("s", k): one for k in sig}
    for newly in rounds:
        updates = {}
        for u, rs in newly.items():
            if not rs:  # pinned
                updates[u] = one
                continue
            cands, wts = [], []
            for r in rs:
                (key, na, nb), _idx = relations[r]
                be = beta[r]
                if na == nb:
                    cand = be  # t_X
                elif u == ("t", key):
                    cand = be * val[("s", na)] * jnp.conj(val[("s", nb)])
                elif u == ("s", na):
                    cand = jnp.conj(be) * val[("t", key)] * val[("s", nb)]
                else:
                    cand = be * jnp.conj(val[("t", key)]) * val[("s", na)]
                cands.append(cand)
                wts.append(weight[r])
            wts = jnp.stack(wts)
            pick = jnp.stack(cands)[jnp.argmax(wts)]
            updates[u] = jnp.where(jnp.max(wts) > 0, pick, one)
        val.update(updates)
    return {k: val[("s", k)] for k in sig}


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


def _bond_ref_blocks(t_new, t_ref):
    """The reference's blocks in ``t_new``'s leg order, keyed like ``t_new``."""
    new_labels = tuple(i.label for i in t_new.indices)
    ref_labels = tuple(i.label for i in t_ref.indices)
    perm = tuple(ref_labels.index(lab) for lab in new_labels)
    out = {}
    for key, blk, _pos in _bond_blocks(t_ref):
        new_key = None if key is None else tuple(key[p] for p in perm)
        out[new_key] = jax.lax.stop_gradient(jnp.transpose(blk, perm))
    return out


def _bond_phase_fix_envs(envs_new, envs_ref, families):
    """Per-bond phase gauge: align ``envs_new`` to ``envs_ref`` index by index.

    ``forward_gauge="bond_phase"`` (#841).  Three stages, block-sparse on a
    ``SymmetricTensor`` env (no ``todense``; the only dense objects are the
    chi x chi overlap and Gram matrices of each bond):

    1. Per-tensor Frobenius normalisation (as :func:`_frob_phase_fix`, norm
       under ``stop_gradient``).  Its reference-free phase is not applied:
       stage 3 replaces every tensor's global phase anyway, so it would
       cancel exactly.
    2. One unit-modulus factor per chi index of every bond family (see
       :func:`_bond_gauge_families`), ``w`` on out-legs and ``conj(w)`` on
       in-legs, so every contracted pair is unchanged: an exact gauge
       transform of the energy, every RDM, and the CTM sweep.  ``w`` is read
       off the family Gram matrix of the overlaps ``conj(ref) * new``
       (:func:`_bond_leading_phase`), which is independent of the other
       legs' signs and of each tensor's global phase, so recovering a pure
       gauge ``new = g . ref`` is exact, not a local-optimum search.  A
       per-index factor is diagonal on each charge sector of the chi leg, so
       it is one broadcast multiply per block.
    3. One global phase per tensor, the phase of ``<ref, new>`` after stage
       2 (a per-tensor scalar; the energy normalises every RDM, so it is a
       gauge too).  Exactly zero overlap keeps phase 1.

    The per-tensor global phase of ``"phase"`` cannot absorb the
    per-chi-index Z2 signs the 2x2 projector SVD re-draws each sweep (#841:
    at D=3 the M' anchor makes those signs a period-2 map), which is why
    ``"phase"`` leaves an exact 2-cycle; this gauge removes it because the
    reference pins every index.

    Differentiation: the reference is always ``stop_gradient`` (the implicit
    backward linearizes ``fix(step(env), env_ref)`` with a frozen reference,
    which has the same fixed point).  For real envs the factors are +-1, a
    piecewise-constant function whose derivative is zero wherever it is
    defined, so they are computed from ``stop_gradient`` inputs -- exact,
    and free of the ``0/0`` VJP at a sign boundary.  For complex envs the
    phases vary smoothly with the step output and are differentiated.

    Falls back to the ``"phase"`` gauge (:func:`_phase_fix_ctm_tensor`) when
    the chi inventory of ``envs_new`` and ``envs_ref`` differs (static
    check; e.g. the sweep after a chi bump).
    """
    coords = tuple(envs_new)
    fields = tuple(_BOND_CHI_LEGS)
    if not _bond_structures_match(envs_new, envs_ref):
        return {c: _phase_fix_ctm_tensor(envs_new[c]) for c in coords}

    tensors = {(c, f): getattr(envs_new[c], f) for c in coords for f in fields}
    blocks, refs, axes = {}, {}, {}
    for key, t in tensors.items():
        blks = _bond_blocks(t)
        norm = jnp.sqrt(sum(jnp.sum(jnp.abs(b) ** 2) for _k, b, _p in blks))
        inv = 1.0 / jax.lax.stop_gradient(norm + 1e-30)
        blocks[key] = [(k, b * inv, p) for k, b, p in blks]
        refs[key] = _bond_ref_blocks(t, getattr(envs_ref[key[0]], key[1]))
        labs = tuple(i.label for i in t.indices)
        out_l, in_l = _BOND_CHI_LEGS[key[1]]
        axes[key] = (labs.index(out_l), labs.index(in_l))

    first = next(iter(blocks.values()))[0][1]
    is_complex = jnp.iscomplexobj(first)

    def _probe(x):
        return x if is_complex else jax.lax.stop_gradient(x)

    # S[X] = overlap conj(ref) * new summed over the D^2 leg, as a chi x chi
    # (out-leg, in-leg) matrix assembled block by block.
    # Exact case: S = t * conj(w_out) ⊗ w_in ⊙ (>= 0).
    S = {}
    for key, blks in blocks.items():
        a, b = axes[key]
        t = tensors[key]
        dim_a, dim_b = t.indices[a].dim, t.indices[b].dim
        Sk = None
        for bk, blk, pos in blks:
            rblk = refs[key].get(bk)
            if rblk is None:
                continue
            M = jnp.conj(rblk) * _probe(blk)
            rest = tuple(k for k in range(M.ndim) if k not in (a, b))
            if rest:
                M = jnp.sum(M, axis=rest)
            if a > b:
                M = M.T
            if Sk is None:
                Sk = jnp.zeros((dim_a, dim_b), dtype=M.dtype)
            Sk = Sk.at[np.ix_(pos[a], pos[b])].add(M)
        if Sk is None:
            Sk = jnp.zeros((dim_a, dim_b), dtype=first.dtype)
        S[key] = Sk

    # Level 1 -- per-index phases w within each Gram component.  A pure
    # family gauge makes the new/ref ratio conj(w) on out-legs and w on
    # in-legs, and both Gram forms below are then w_i conj(w_k) * (>= 0),
    # independent of every other leg and of the tensor's global phase.
    fam_of = {leg: fi for fi, fam in enumerate(families) for leg in fam}
    dims = {}
    for fi, fam in enumerate(families):
        c0, lab0 = fam[0]
        dims[fi] = _index_by_label(tensors[(c0, _BOND_LABEL_FIELD[lab0])], lab0).dim
    comps, comp_of = _bond_static_components(families, blocks, axes, fam_of, dims)
    w_fam = {}
    for fi, fam in enumerate(families):
        G = None
        for c, lab in fam:
            Sk = S[(c, _BOND_LABEL_FIELD[lab])]
            term = (
                jnp.conj(Sk) @ Sk.T if lab in _BOND_OUT_LABELS else Sk.T @ jnp.conj(Sk)
            )
            G = term if G is None else G + term
        w_fam[fi] = _bond_component_phases(G, comps[fi])

    # Level 2 -- one residual phase sigma per (family, component).  Where a
    # family's Gram is block-diagonal (e.g. charge sectors a D^2 leg does not
    # couple), level 1 leaves each component's phase free, and no single
    # per-tensor phase absorbs a relative sector sign.  After level 1 the
    # overlap summed over a (component_a, component_b) patch of tensor X is
    # B = t_X conj(sigma_a) sigma_b |B|; propagate the sigmas (and t) through
    # these relations along a static schedule, picking the heaviest patch at
    # each step.  One component per family is pinned (a uniform family phase
    # is absorbed by the per-tensor phases).  With one component per family
    # -- every real CTM env measured -- all sigmas are pinned and this is
    # the identity.
    sigma = _bond_component_sync(
        families, S, w_fam, comps, comp_of, blocks, axes, fam_of
    )
    w_leg = {}
    for fi, fam in enumerate(families):
        w = w_fam[fi]
        if len(comps[fi]) > 1:
            fac = jnp.ones_like(w)
            for ci, g in enumerate(comps[fi]):
                fac = fac.at[g].set(sigma[(fi, ci)])
            w = w * fac
        for leg in fam:
            w_leg[leg] = w

    out = {c: {} for c in coords}
    for key, blks in blocks.items():
        c, f = key
        out_l, in_l = _BOND_CHI_LEGS[f]
        a, b = axes[key]
        # The family phase w enters as w on the out-leg, conj(w) on the
        # in-leg: each contracted (out, in) pair picks up w_i conj(w_i) = 1.
        w_a = w_leg[(c, out_l)]
        w_b = jnp.conj(w_leg[(c, in_l)])
        scaled = []
        ov = jnp.zeros((), dtype=jnp.result_type(first.dtype, w_a.dtype))
        for bk, blk, pos in blks:
            sh_a = [1] * blk.ndim
            sh_a[a] = -1
            sh_b = [1] * blk.ndim
            sh_b[b] = -1
            g = blk * w_a[pos[a]].reshape(sh_a) * w_b[pos[b]].reshape(sh_b)
            scaled.append(g)
            rblk = refs[key].get(bk)
            if rblk is not None:
                ov = ov + jnp.sum(jnp.conj(rblk) * _probe(g))
        aov = jnp.abs(ov)
        ov_safe = jnp.where(aov > 0, ov, jnp.ones_like(ov))
        phase = jnp.conj(ov_safe) / jnp.abs(ov_safe)
        out[c][f] = _bond_rebuild(tensors[key], [g * phase for g in scaled])
    return {c: CTMTensorEnv(**out[c]) for c in coords}


_BOND_FIX_JIT_CACHE: dict = {}


def _bond_phase_fix_envs_jit(envs_new, envs_ref, families):
    """JIT-compiled :func:`_bond_phase_fix_envs` for the eager forward loop.

    The eager loop would otherwise dispatch a few hundred tiny ops per sweep.
    ``families`` is static (hashable tuple); the env structure is pytree aux
    data, so a new chi inventory retraces rather than mis-aligning.
    """
    fn = _BOND_FIX_JIT_CACHE.get(families)
    if fn is None:
        fn = jax.jit(partial(_bond_phase_fix_envs, families=families))
        _BOND_FIX_JIT_CACHE[families] = fn
    return fn(envs_new, envs_ref)


def _refuse_bond_phase_on_legacy_path(gauge_mode) -> None:
    """The ``ad_utils`` CTM paths treat every unknown gauge as QR; say so
    instead of silently running a different gauge than the one requested."""
    if gauge_mode == "bond_phase":
        raise NotImplementedError(
            "forward_gauge='bond_phase' is implemented on the implicit-AD path "
            "(ctm_energy_implicit) only, not on the legacy ad_utils CTM paths."
        )


def _needs_paired_sweep(A) -> bool:
    """Check if A is a SymmetricTensor with non-trivial virtual charges."""
    from tenax.core.tensor import SymmetricTensor

    if not isinstance(A, SymmetricTensor):
        return False
    import numpy as _np

    virtual_charges = [_np.sort(A.indices[i].charges) for i in range(4)]
    has_nontrivial = any(not _np.all(vc == 0) for vc in virtual_charges)
    all_same = all(
        _np.array_equal(virtual_charges[0], virtual_charges[i]) for i in range(1, 4)
    )
    return has_nontrivial and all_same


def _ctm_sv_diff_local(sv_new, sv_old, max_rank=None):
    """Compute max abs diff between normalized SVs.

    ``max_rank`` is forwarded rather than dropped: this wrapper is a production
    caller of the guarded criterion, and swallowing the argument would leave
    the AD path returning ``inf`` on every identical rank-one comparison, so a
    ``D=1`` product state would burn ``config.max_iter`` on each forward
    evaluation instead of recognising an exact fixed point (#903 review).

    The alias on the import above is why this site was missed twice: a grep for
    ``_ctm_sv_diff(`` does not match ``_ctm_sv_diff_tensor(``.
    """
    return _ctm_sv_diff_tensor(sv_new, sv_old, max_rank=max_rank)


def _flatten_envs(envs):
    """Flatten ``{Coord: CTMTensorEnv}`` to a flat tuple of leaves in coord-sorted order."""
    result = ()
    for c in sorted(envs):
        result = result + tuple(jax.tree.leaves(envs[c]))
    return result


def _unflatten_envs_init(env_init_leaves, site_tensors, chi):
    """Unflatten env_init_leaves into ``{Coord: CTMTensorEnv}``, or None."""
    if env_init_leaves is None:
        return None
    # Use first site tensor as template
    first_tensor = next(iter(site_tensors.values()))
    template = initialize_ctm_tensor_env(first_tensor, chi)
    treedef = jax.tree.structure(template)
    n = len(jax.tree.leaves(template))
    envs = {}
    offset = 0
    for c in sorted(site_tensors):
        envs[c] = jax.tree.unflatten(
            treedef, list(env_init_leaves[offset : offset + n])
        )
        offset += n
    return envs


def _ctm_tensor_step_multisite(
    site_leaves,
    env_leaves,
    neighbors,
    chi,
    renormalize,
    projector_method,
    site_treedefs,
    env_treedef,
    n_env_per_site,
    double_layers=None,
    sigma_gauge_ref_leaves=None,
    skip_gauge=False,
    gauge_mode="qr",
    projector_backward="auto",
):
    """One multisite CTM sweep + gauge fix, flat leaves to flat leaves.

    Works for any number of sites (1-site, 2-site, etc.).

    If *double_layers* is provided, it is used directly (avoids redundant
    recomputation when site tensors are constant, e.g. in the GMRES backward pass).

    If *sigma_gauge_ref_leaves* is provided, uses sigma gauge fixing
    (aligning output to the reference environment) instead of QR gauge.

    If *skip_gauge* is True, no gauge fix is applied (used in backward
    to avoid QR NaN on rank-deficient corners where D² < chi).

    *gauge_mode* selects the gauge fix when sigma_gauge_ref_leaves is None
    and skip_gauge is False: ``"qr"`` (default) or ``"phase"``
    (Frobenius normalization + phase fixing, variPEPS-style).
    """
    # Unflatten site tensors
    coords = sorted(site_treedefs)
    site_tensors = {}
    site_offset = 0
    for c in coords:
        td = site_treedefs[c]
        n_leaves = td.num_leaves
        site_tensors[c] = jax.tree.unflatten(
            td, site_leaves[site_offset : site_offset + n_leaves]
        )
        site_offset += n_leaves

    # Unflatten env tensors
    envs = {}
    env_offset = 0
    for c in coords:
        envs[c] = jax.tree.unflatten(
            env_treedef, list(env_leaves[env_offset : env_offset + n_env_per_site])
        )
        env_offset += n_env_per_site

    # Build double layers if not cached
    if double_layers is None:
        double_layers = {
            c: _build_double_layer_tensor(A) for c, A in site_tensors.items()
        }

    envs, _, _ = _ctm_tensor_sweep_multisite(
        envs,
        double_layers,
        neighbors,
        chi,
        renormalize,
        projector_method,
        projector_backward=projector_backward,
    )

    if sigma_gauge_ref_leaves is not None:
        # Sigma gauge: align output with reference (converged) environment
        ref_envs = {}
        ref_offset = 0
        for c in coords:
            ref_envs[c] = jax.tree.unflatten(
                env_treedef,
                list(sigma_gauge_ref_leaves[ref_offset : ref_offset + n_env_per_site]),
            )
            ref_offset += n_env_per_site
        envs = {c: _sigma_gauge_fix_ctm_tensor(envs[c], ref_envs[c]) for c in envs}
    elif skip_gauge:
        pass  # no gauge fix — used in backward to avoid QR NaN on rank-deficient corners
    elif gauge_mode == "phase":
        envs = {c: _phase_fix_ctm_tensor(e) for c, e in envs.items()}
    else:
        envs = {c: _gauge_fix_ctm_tensor(e) for c, e in envs.items()}

    return _flatten_envs(envs)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def ctm_tensor_converge(
    site_tensors,
    env_init_leaves,
    neighbors,
    config_tuple: tuple,
) -> tuple[jax.Array, ...]:
    """Unified multisite Tensor-protocol CTM with implicit differentiation.

    Handles 1-site (with ``SINGLE_SITE_NEIGHBORS``) and multi-site
    (e.g. ``CHECKERBOARD_NEIGHBORS``) unit cells through a single code path.

    Args:
        site_tensors:    Dict ``{Coord: Tensor}`` of iPEPS site tensors.
        env_init_leaves: Flat tuple of env leaf arrays for warm-start, or None.
        neighbors:       Neighbor map ``{Coord: {direction: Coord}}``.
        config_tuple:    CTMConfig fields packed as tuple for JAX tracing.

    Returns:
        Flat tuple of environment pytree leaf arrays (all sites, coord-sorted).
    """
    warnings.warn(
        "ctm_tensor_converge is deprecated. Use ctm_energy_implicit from "
        "tenax.algorithms._ctm_energy_ad instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    config = _config_from_tuple(config_tuple)
    envs_init = _unflatten_envs_init(env_init_leaves, site_tensors, config.chi)
    envs = _ctm_tensor_multisite_fixed_point(
        site_tensors, neighbors, config, envs_init=envs_init
    )
    return _flatten_envs(envs)


def _ctm_tensor_converge_fwd(site_tensors, env_init_leaves, neighbors, config_tuple):
    """Forward pass -- run multisite Tensor CTM, cache tensors and envs."""
    config = _config_from_tuple(config_tuple)
    envs_init = _unflatten_envs_init(env_init_leaves, site_tensors, config.chi)
    envs = _ctm_tensor_multisite_fixed_point(
        site_tensors, neighbors, config, envs_init=envs_init
    )
    out = _flatten_envs(envs)
    residuals = (site_tensors, envs, env_init_leaves)
    return out, residuals


def _ctm_tensor_converge_bwd(neighbors, config_tuple, residuals, g):
    """Backward pass via implicit differentiation of multisite CTM fixed point."""
    site_tensors, envs, env_init_leaves = residuals
    config = _config_from_tuple(config_tuple)

    coords = sorted(site_tensors)

    # Build treedefs for each site tensor
    site_treedefs = {c: jax.tree.structure(site_tensors[c]) for c in coords}

    # All envs share the same treedef
    env_treedef = jax.tree.structure(envs[coords[0]])
    n_env_per_site = len(jax.tree.leaves(envs[coords[0]]))

    # Flatten site and env leaves
    site_leaves = ()
    for c in coords:
        site_leaves = site_leaves + tuple(jax.tree.leaves(site_tensors[c]))
    env_leaves = _flatten_envs(envs)

    _refuse_bond_phase_on_legacy_path(_legacy_forward_gauge(config))
    use_sigma = _legacy_forward_gauge(config) == "sigma"

    if use_sigma:
        # --- YASTN-style backward: relative sigma-gauged step function ---
        #
        # The step function for the backward computes:
        #   g(A, env) = sigma_fix(CTM_step(A, env), stop_gradient(env))
        #
        # where sigma_fix aligns the sweep output to the (detached) input
        # via relative transfer-matrix eigenvector alignment.  This mirrors
        # the forward's _sigma_gauge_fix_ctm_tensor(env_new, env_old) and
        # the explicit-AD path's _one_sweep_sigma pattern (line ~1756).
        #
        # The stop_gradient on the reference ensures gradients flow only
        # through the forward map, not through the alignment target.
        #
        # Reference: YASTN fixed_pt.py FixedPoint.fixed_point_iter (arxiv:2311.11894)

        def step_fn_sigma(s_leaves, e_leaves):
            """One CTM sweep + relative sigma gauge alignment."""
            e_ref = tuple(jax.lax.stop_gradient(x) for x in e_leaves)
            swept = _ctm_tensor_step_multisite(
                s_leaves,
                e_leaves,
                neighbors,
                config.chi,
                config.renormalize,
                config.projector_method,
                site_treedefs,
                env_treedef,
                n_env_per_site,
                sigma_gauge_ref_leaves=e_ref,
                projector_backward=getattr(config, "projector_backward", "auto"),
            )
            return swept

        _, vjp_env_fn = jax.vjp(lambda e: step_fn_sigma(site_leaves, e), env_leaves)
        _, vjp_site_fn = jax.vjp(lambda s: step_fn_sigma(s, env_leaves), site_leaves)
    else:
        # Skip gauge fix in backward step to avoid QR NaN on rank-deficient
        # corners (D² < chi).  At the fixed point the gauge is already fixed.
        def step_fn(s_leaves, e_leaves):
            return _ctm_tensor_step_multisite(
                s_leaves,
                e_leaves,
                neighbors,
                config.chi,
                config.renormalize,
                config.projector_method,
                site_treedefs,
                env_treedef,
                n_env_per_site,
                skip_gauge=True,
                projector_backward=getattr(config, "projector_backward", "auto"),
            )

        _, vjp_env_fn = jax.vjp(lambda e: step_fn(site_leaves, e), env_leaves)
        _, vjp_site_fn = jax.vjp(lambda s: step_fn(s, env_leaves), site_leaves)

    max_fp_iter = min(config.max_iter, 50)

    # --- Arnoldi spectral-radius precheck ---
    if getattr(config, "adjoint_arnoldi_precheck", True):
        g_flat = jnp.concatenate([gi.ravel() for gi in g])
        shapes = [gi.shape for gi in g]
        sizes = [gi.size for gi in g]
        splits = jnp.cumsum(jnp.array(sizes[:-1]))

        def _flat_matvec(v_flat):
            chunks = jnp.split(v_flat, splits)
            v_tuple = tuple(c.reshape(s) for c, s in zip(chunks, shapes))
            jt_v = vjp_env_fn(v_tuple)[0]
            return jnp.concatenate([ji.ravel() for ji in jt_v])

        rho = arnoldi_spectral_radius(_flat_matvec, g_flat, n_iter=20)
        _logger.info("Arnoldi precheck: rho(J^T) = %.4f", rho)

        arnoldi_threshold = getattr(config, "adjoint_arnoldi_threshold", 5.0)
        if rho >= arnoldi_threshold:
            raise CTMRGGradientError(spectral_radius=rho)

    if config.ad_backward_method == "gmres":
        # --- GMRES path: solve (I - J^T) lam = g directly ---
        def apply_I_minus_Jt(v):
            Jt_v = vjp_env_fn(v)[0]
            return tuple(vi - ji for vi, ji in zip(v, Jt_v))

        precond = None
        lam, info = jax_gmres(
            apply_I_minus_Jt,
            g,
            x0=g,
            tol=config.conv_tol,
            maxiter=max_fp_iter,
            M=precond,
        )
        d_site_leaves = vjp_site_fn(lam)[0]
    else:
        # --- YASTN-style iterative VJP (Neumann series) ---
        #
        # Accumulate lam = sum_{n=0}^{inf} (J^T_env)^n @ g in env space,
        # then project to site space once: d_site = (dstep/dA)^T @ lam.
        #
        # With sigma gauge in the step function, J^T should have
        # spectral radius < 1 in the physical subspace.
        #
        # Convergence is checked via the projected site gradient (EMA),
        # following YASTN fixed_pt.py (arxiv:2311.11894).
        grads = g
        lam = g  # accumulated Neumann sum

        prev_site_grad = None
        diff_ema = None
        alpha_ema = 0.4

        for it in range(max_fp_iter):
            grads = vjp_env_fn(grads)[0]  # grads = J^T @ grads

            # Check if all cotangents are small (converged in env space)
            grads_inf = max(float(jnp.max(jnp.abs(gi))) for gi in grads)
            if grads_inf < config.conv_tol:
                break

            # Accumulate Neumann sum
            lam = tuple(li + gi for li, gi in zip(lam, grads))

            # Check convergence via projected site gradient (every 10 steps)
            if (it + 1) % 10 == 0 or it == max_fp_iter - 1:
                site_grad = vjp_site_fn(lam)[0]
                site_grad_flat = jnp.concatenate(
                    [si.ravel() for si in jax.tree.leaves(site_grad)]
                )
                if prev_site_grad is not None:
                    grad_diff = float(jnp.linalg.norm(site_grad_flat - prev_site_grad))
                    if grad_diff < config.conv_tol:
                        break
                    # EMA-based divergence detection
                    if diff_ema is not None and grad_diff > 2 * diff_ema:
                        break
                    diff_ema = (
                        alpha_ema * grad_diff + (1 - alpha_ema) * diff_ema
                        if diff_ema is not None
                        else grad_diff
                    )
                prev_site_grad = site_grad_flat

            # Safety: stop if lam is diverging
            lam_norm = sum(float(jnp.sum(li**2)) for li in lam) ** 0.5
            if not math.isfinite(lam_norm) or lam_norm > 1e15:
                lam = tuple(li - gi for li, gi in zip(lam, grads))  # undo last
                break

        d_site_leaves = vjp_site_fn(lam)[0]

    # Unflatten site gradients back into dict matching site_tensors structure
    d_site_tensors = {}
    offset = 0
    for c in coords:
        td = site_treedefs[c]
        n = td.num_leaves
        d_site_tensors[c] = jax.tree.unflatten(td, d_site_leaves[offset : offset + n])
        offset += n

    # Zero gradient for env_init
    if env_init_leaves is None:
        d_env_init = None
    else:
        d_env_init = tuple(jnp.zeros_like(x) for x in env_init_leaves)
    return (d_site_tensors, d_env_init)


ctm_tensor_converge.defvjp(_ctm_tensor_converge_fwd, _ctm_tensor_converge_bwd)


# ---------------------------------------------------------------------------
# 4. Multisite Tensor-protocol CTM fixed-point loop (shared by all paths)
# ---------------------------------------------------------------------------


def _env_chi(envs):
    """Infer chi from the first corner of the first site's environment."""
    first_env = next(iter(envs.values()))
    return first_env.C1.todense().shape[0]


def _ctm_tensor_multisite_fixed_point_chi_ramp(
    site_tensors, neighbors, config, envs_init=None
):
    """Run multisite CTM with chi-ramp schedule (warmup at small chi)."""
    from dataclasses import replace as _replace

    chi_ramp = config.chi_ramp
    envs = envs_init
    prev_chi = _env_chi(envs) if envs is not None else None

    for stage_idx, (stage_chi, stage_sweeps) in enumerate(chi_ramp):
        is_last = stage_idx == len(chi_ramp) - 1
        stage_config = _replace(config, chi=stage_chi, chi_ramp=None)

        if not is_last and stage_sweeps is not None:
            stage_config = _replace(
                stage_config, max_iter=stage_sweeps, min_iter=0, conv_tol=0.0
            )
        elif is_last and stage_sweeps is not None:
            stage_config = _replace(stage_config, max_iter=stage_sweeps)

        # Re-initialize when chi changes (including envs_init from a
        # previous optimizer step at a different chi).  Zero-padding the
        # old environment biases CTM toward a suboptimal fixed point;
        # identity initialization at the new chi converges correctly.
        if prev_chi is not None and stage_chi != prev_chi:
            envs = None

        envs = _ctm_tensor_multisite_fixed_point(
            site_tensors, neighbors, stage_config, envs_init=envs
        )
        prev_chi = stage_chi

    return envs


def _ctm_tensor_multisite_fixed_point(site_tensors, neighbors, config, envs_init=None):
    """Run multisite Tensor-protocol CTM to convergence with gauge fixing."""
    chi_ramp = getattr(config, "chi_ramp", None)
    if chi_ramp is not None:
        return _ctm_tensor_multisite_fixed_point_chi_ramp(
            site_tensors, neighbors, config, envs_init=envs_init
        )

    double_layers = {c: _build_double_layer_tensor(A) for c, A in site_tensors.items()}
    envs = (
        envs_init
        if envs_init is not None
        else {
            c: initialize_ctm_tensor_env(A, config.chi) for c, A in site_tensors.items()
        }
    )

    use_elementwise = getattr(config, "ctm_conv_method", "sv") == "elementwise"
    gauge_mode = _legacy_forward_gauge(config)
    _refuse_bond_phase_on_legacy_path(gauge_mode)
    use_sigma = gauge_mode == "sigma"
    use_none = gauge_mode == "none"
    use_phase = gauge_mode == "phase"
    prev_svs = {}
    prev_env_arrays = {}

    # #903 P1: rank 1 is a collapse only when the *state* could carry more, so
    # a D=1 product state certifies instead of burning the budget.  Defined
    # here, above the loop and outside every branch -- the previous round
    # assigned an equivalent inside one arm of a conditional and every call
    # through the other arm raised UnboundLocalError.
    # Per coordinate, not per cell (#903 review).  A cell-wide aggregate is
    # wrong in both directions: `min` lets one trivial site exempt every
    # corner (fails open), and `max` makes a legitimate D=1 coordinate blind
    # on every sweep so the loop can never certify it (fails closed, but
    # wrongly).  The reachable rank is a property of the site sitting at that
    # coordinate, so it is computed there.  Built before the loop and outside
    # every branch.
    # Keyed to every site that can CONTRIBUTE to a corner, not to the
    # coordinate the corner is stored under (#903 review, P1).  In the 2x2
    # recipe `_ctm_tensor_sweep_multisite` builds a destination's C1 from a
    # *neighbour's* double layer (`s_src = neighbors[s_dst]["top"]`), so
    # `envs[c].C1` is not necessarily produced by the site at `c`.  Keying on
    # `c` alone gives a D=1 destination fed by a rich source `max_rank=1` --
    # accepting a collapsed corner -- and the reverse mismatch leaves a
    # legitimate comparison blind forever.
    #
    # Taking the max over the contributing set is the conservative reading:
    # a larger bound can only make the exemption harder to obtain, so a
    # mis-attribution fails closed rather than certifying.
    # ONE bound for the whole cell: the max over every site (#898, #916).
    #
    # Six successive derivations of a per-corner bound were each a correct fix
    # to the previous one and each still under-covered: `indices[0]`, then
    # `min` across sites, then `max` across sites, then per coordinate, then
    # `{c} | neighbours(c)` -- which still misses the DIAGONAL sites of the
    # four-site plaquettes the 2x2 projectors are built from.  Every miss
    # failed OPEN: too small a bound certifies a collapsed corner, and nothing
    # downstream can tell.
    #
    # A global max cannot under-cover, by construction, in any recipe.  The
    # price is that a legitimate D=1 coordinate in a heterogeneous cell is no
    # longer exempt and will spend its budget -- the safe direction, and the
    # exemption only ever mattered for uniformly trivial states, where the
    # global max still equals 1.
    _mr = _forced_corner_rank(
        max(_max_virtual_bond_dim(A) ** 2 for A in site_tensors.values())
    )

    for i in range(config.max_iter):
        envs_old = envs if use_sigma else None
        envs, _, _ = _ctm_tensor_sweep_multisite(
            envs,
            double_layers,
            neighbors,
            config.chi,
            config.renormalize,
            config.projector_method,
            projector_backward=getattr(config, "projector_backward", "auto"),
        )
        if use_none:
            pass  # no gauge fix — rely on projector stability
        elif use_phase:
            envs = {c: _phase_fix_ctm_tensor(e) for c, e in envs.items()}
        elif use_sigma and i > 0:
            envs = {c: _sigma_gauge_fix_ctm_tensor(envs[c], envs_old[c]) for c in envs}
        else:
            envs = {c: _gauge_fix_ctm_tensor(e) for c, e in envs.items()}

        if i + 1 < config.min_iter:
            continue

        converged = True
        if use_elementwise:
            for c in sorted(envs):
                env_arrays = tuple(
                    t.todense()
                    for t in (
                        envs[c].C1,
                        envs[c].C2,
                        envs[c].C3,
                        envs[c].C4,
                        envs[c].T1,
                        envs[c].T2,
                        envs[c].T3,
                        envs[c].T4,
                    )
                )
                if c in prev_env_arrays:
                    for curr, prev in zip(env_arrays, prev_env_arrays[c]):
                        diff = float(jnp.max(jnp.abs(curr - prev)))
                        if diff >= config.conv_tol:
                            converged = False
                            break
                    if not converged:
                        break
                else:
                    converged = False
                prev_env_arrays[c] = env_arrays
        else:
            for c in sorted(envs):
                sv = _dense_svd(envs[c].C1.todense(), compute_uv=False)
                if c in prev_svs:
                    if (
                        float(_ctm_sv_diff_local(sv, prev_svs[c], max_rank=_mr))
                        >= config.conv_tol
                    ):
                        converged = False
                else:
                    converged = False
                prev_svs[c] = sv
        if converged:
            break

    return envs


# ---------------------------------------------------------------------------
# 4b. Explicit differentiation CTM (backprop through unrolled iterations)
# ---------------------------------------------------------------------------


def ctm_tensor_converge_explicit(
    site_tensors,
    env_init_leaves,
    neighbors,
    config_tuple: tuple,
    num_steps: int | None = None,
    warmup_steps: int = 0,
) -> tuple[jax.Array, ...]:
    """CTM convergence with explicit (unrolled) autodiff.

    Runs *warmup_steps* iterations without gradient tracking, then
    *num_steps* fully differentiable iterations (including through
    projectors via regularized SVD).  Each backprop step is wrapped
    in ``jax.checkpoint`` to trade memory for recomputation.

    Args:
        site_tensors:    Dict ``{Coord: Tensor}`` of iPEPS site tensors.
        env_init_leaves: Flat tuple of env leaf arrays for warm-start, or None.
        neighbors:       Neighbor map.
        config_tuple:    CTMConfig fields packed as tuple.
        num_steps:       Backprop CTM iterations (default: config.max_iter).
        warmup_steps:    Warmup iterations with stop_gradient (default: 0).

    Returns:
        Flat tuple of environment pytree leaf arrays.
    """
    warnings.warn(
        "ctm_tensor_converge_explicit is deprecated. Use ctm_energy_explicit "
        "from tenax.algorithms._ctm_energy_ad instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    config = _config_from_tuple(config_tuple)
    envs_init = _unflatten_envs_init(env_init_leaves, site_tensors, config.chi)

    double_layers = {c: _build_double_layer_tensor(A) for c, A in site_tensors.items()}
    envs = (
        envs_init
        if envs_init is not None
        else {
            c: initialize_ctm_tensor_env(A, config.chi) for c, A in site_tensors.items()
        }
    )

    gauge_mode = _legacy_forward_gauge(config)
    _refuse_bond_phase_on_legacy_path(gauge_mode)
    use_sigma = gauge_mode == "sigma"
    use_phase = gauge_mode == "phase"
    use_none = gauge_mode == "none"
    if use_phase:
        _gauge_fn = _phase_fix_ctm_tensor
    elif use_none:
        _gauge_fn = lambda e: e  # noqa: E731 — diagnostic: no gauge fix
    else:
        _gauge_fn = _gauge_fix_ctm_tensor

    # Phase 1: Warmup — no gradient tracking
    for wi in range(warmup_steps):
        envs_old = envs if use_sigma else None
        envs, _, _ = _ctm_tensor_sweep_multisite(
            envs,
            double_layers,
            neighbors,
            config.chi,
            config.renormalize,
            config.projector_method,
            projector_backward=getattr(config, "projector_backward", "auto"),
        )
        if use_sigma and wi > 0:
            envs = {c: _sigma_gauge_fix_ctm_tensor(envs[c], envs_old[c]) for c in envs}
        else:
            envs = {c: _gauge_fn(e) for c, e in envs.items()}
    if warmup_steps > 0:
        envs = jax.tree.map(jax.lax.stop_gradient, envs)

    # Phase 2: Backprop — fully differentiable with checkpointing.
    # Sigma gauge aligns each sweep's output to its stop_gradient input,
    # stabilizing the backward graph.  The stop_gradient copy ensures
    # sigma compares post-sweep vs pre-sweep (not self vs self).
    n = num_steps if num_steps is not None else config.max_iter
    env_treedef = jax.tree.structure(envs)

    if use_sigma:

        @jax.checkpoint
        def _one_sweep_sigma(env_leaves_flat):
            envs_inner = jax.tree.unflatten(env_treedef, env_leaves_flat)
            envs_prev = jax.tree.map(jax.lax.stop_gradient, envs_inner)
            envs_inner, _, _ = _ctm_tensor_sweep_multisite(
                envs_inner,
                double_layers,
                neighbors,
                config.chi,
                config.renormalize,
                config.projector_method,
                projector_backward=getattr(config, "projector_backward", "auto"),
            )
            envs_inner = {
                c: _sigma_gauge_fix_ctm_tensor(envs_inner[c], envs_prev[c])
                for c in envs_inner
            }
            return tuple(jax.tree.leaves(envs_inner))

        env_leaves_flat = tuple(jax.tree.leaves(envs))
        for _ in range(n):
            env_leaves_flat = _one_sweep_sigma(env_leaves_flat)
    else:

        @jax.checkpoint
        def _one_sweep(env_leaves_flat):
            envs_inner = jax.tree.unflatten(env_treedef, env_leaves_flat)
            envs_inner, _, _ = _ctm_tensor_sweep_multisite(
                envs_inner,
                double_layers,
                neighbors,
                config.chi,
                config.renormalize,
                config.projector_method,
                projector_backward=getattr(config, "projector_backward", "auto"),
            )
            envs_inner = {c: _gauge_fn(e) for c, e in envs_inner.items()}
            return tuple(jax.tree.leaves(envs_inner))

        env_leaves_flat = tuple(jax.tree.leaves(envs))
        for _ in range(n):
            env_leaves_flat = _one_sweep(env_leaves_flat)

    return _flatten_envs(jax.tree.unflatten(env_treedef, env_leaves_flat))


# ---------------------------------------------------------------------------
# 5. Split CTM (Tensor protocol) fixed-point implicit differentiation
# ---------------------------------------------------------------------------


def _split_ctm_tensor_step(
    A_flat: jax.Array,
    env_tuple: tuple[jax.Array, ...],
    chi: int,
    chi_I: int,
    renormalize: bool,
    A_template,
    env_template,
) -> tuple[jax.Array, ...]:
    """One split-CTM sweep as function of (A_flat, env_flat).

    Reconstructs Tensor objects from flat arrays using templates,
    runs one sweep, and returns the flattened environment.
    """
    # Reconstruct A from flat
    A = jax.tree.unflatten(jax.tree.structure(A_template), (A_flat,))

    # Reconstruct env from tuple of arrays
    env_leaves = list(env_tuple)
    env = jax.tree.unflatten(jax.tree.structure(env_template), env_leaves)

    env_new = _split_ctm_tensor_sweep(env, A, chi, chi_I, renormalize)

    return tuple(jax.tree.leaves(env_new))


def ctm_split_tensor_fixed_point(
    A,
    chi: int,
    max_iter: int = 100,
    conv_tol: float = 1e-8,
    chi_I: int | None = None,
    renormalize: bool = True,
):
    """Split-CTM with implicit differentiation at fixed point.

    Forward: run split-CTM to convergence.
    Backward: solve ``(I - J^T) lambda = g`` for the VJP via GMRES.

    Args:
        A:          iPEPS site tensor (DenseTensor or SymmetricTensor).
        chi:        Environment bond dimension.
        max_iter:   Maximum CTM iterations.
        conv_tol:   Convergence tolerance.
        chi_I:      Interlayer bond dimension.
        renormalize: Renormalize environment at each step.

    Returns:
        Converged SplitCTMTensorEnv.
    """
    return ctm_split_tensor(A, chi, max_iter, conv_tol, chi_I, renormalize)


def ctm_split_tensor_converge_explicit(
    A,
    chi: int,
    max_iter: int = 100,
    chi_I: int | None = None,
    renormalize: bool = True,
    num_steps: int | None = None,
    warmup_steps: int = 0,
    recipe: str = "2x2",
    projector_backward: str = "auto",
    _recipe_warning_emitted: bool = False,
):
    """Split-CTM with explicit (unrolled) autodiff.

    Same warmup/backprop structure as ``ctm_tensor_converge_explicit`` but
    for the split-CTM (Tensor) path: runs *warmup_steps* sweeps under
    ``stop_gradient``, then *num_steps* fully differentiable sweeps.

    Args:
        A:              iPEPS site tensor.
        chi:            Environment bond dimension.
        max_iter:       Default backprop steps if ``num_steps`` is None.
        chi_I:          Interlayer bond dimension (default: ``chi``).
        renormalize:    Renormalize environment at each step.
        num_steps:      Backprop iterations (overrides ``max_iter``).
        warmup_steps:   Warmup iterations wrapped in ``stop_gradient``.
        recipe:         ``"2x2"`` (default) or ``"1x1"``.  See
                        :func:`~tenax.algorithms._split_ctm_tensor_convergence.ctm_split_tensor`
                        — ``"1x1"`` collapses the environment to rank-1 corners
                        and is kept only for regression bisection (#726, #746).

    Returns:
        Converged SplitCTMTensorEnv.
    """
    from tenax.algorithms._ctm_tensor_convergence import (
        SINGLE_SITE_NEIGHBORS,
        _warn_recipe_1x1_deprecated,
    )
    from tenax.algorithms._split_ctm_tensor_convergence import (
        _split_ctm_sweep_multisite,
    )

    # #911: once per convergence call, at the boundary the caller reaches.
    # ``_recipe_warning_emitted`` is private, for the one internal caller
    # that already warned with a stacklevel pointing at the user's line:
    # ``ctm_energy_split_explicit`` warns and then delegates here, so
    # without it one operation emitted two full deprecations, the second
    # attributed to the internal delegation (#921 review r4).
    if recipe == "1x1" and not _recipe_warning_emitted:
        _warn_recipe_1x1_deprecated("ctm_split_tensor_converge_explicit")
    from tenax.algorithms._split_ctm_tensor_init import (
        initialize_split_ctm_tensor_env,
    )

    if chi_I is None:
        chi_I = chi
    if recipe not in ("2x2", "1x1"):
        raise ValueError(
            f"Unknown split CTM recipe {recipe!r}: expected '1x1' or '2x2'."
        )

    env = initialize_split_ctm_tensor_env(A, chi, chi_I)

    if recipe == "2x2":
        # A uniform 1-site lattice is the multisite path with a
        # self-referential neighbour map, so the 2x2 plaquette projector
        # applies verbatim (mirrors ``ctm_split_tensor``).
        bar = A.bar()

        def sweep(e):
            return _split_ctm_sweep_multisite(
                {(0, 0): e},
                {(0, 0): A},
                {(0, 0): bar},
                SINGLE_SITE_NEIGHBORS,
                chi,
                chi_I,
                renormalize,
                recipe="2x2",
                projector_backward=projector_backward,
            )[(0, 0)]
    else:

        def sweep(e):
            return _split_ctm_tensor_sweep(e, A, chi, chi_I, renormalize)

    for _ in range(warmup_steps):
        env = sweep(env)
    if warmup_steps > 0:
        env = jax.tree.map(jax.lax.stop_gradient, env)

    n = num_steps if num_steps is not None else max_iter
    for _ in range(n):
        env = sweep(env)

    return env
