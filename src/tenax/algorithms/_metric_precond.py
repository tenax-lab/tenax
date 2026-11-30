"""Metric preconditioning for iPEPS AD optimization.

Implements the local tangent-space metric (quantum geometric tensor)
as an implicit matrix-vector product, and GMRES-based preconditioning
for CG and L-BFGS optimizers.

Reference: Rader et al., arXiv:2511.09546
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres as jax_gmres

from tenax.algorithms._ctm_tensor_init import CTMTensorEnv
from tenax.contraction.contractor import contract

if TYPE_CHECKING:
    from tenax.algorithms.ipeps_config import iPEPSConfig
    from tenax.core.tensor import Tensor

# ---------------------------------------------------------------------------
# 1. Single-site environment contraction
# ---------------------------------------------------------------------------


def _contract_single_site_environment(env: CTMTensorEnv) -> jnp.ndarray:
    """Contract the 8 CTM tensors into E_{u2, d2, l2, r2}.

    Contracts C1-T1-C2-T2-C3-T3-C4-T4 around the central site,
    leaving the 4 D²-dimensional legs that connect to the site open.

    Returns:
        Dense array of shape (D², D², D², D²).
    """
    # Top row: C1·T1·C2
    C1 = env.C1.relabel("c1_r", "t1_l")
    top_left = contract(C1, env.T1)  # (c1_d, u2, t1_r)
    C2 = env.C2.relabel("c2_l", "t1_r")
    top = contract(top_left, C2)  # (c1_d, u2, c2_d)

    # Bottom row: C4·T3·C3
    C4 = env.C4.relabel("c4_u", "t3_r")
    bot_left = contract(C4, env.T3)  # (c4_r, d2, t3_l)
    C3 = env.C3.relabel("c3_l", "t3_l")
    bot = contract(bot_left, C3)  # (c4_r, d2, c3_u)

    # Left side: top · T4   (contract c1_d ↔ t4_d, leave c4_r for bot)
    T4 = env.T4.relabels({"t4_d": "c1_d", "t4_u": "c4_r"})
    left = contract(top, T4)  # (u2, c2_d, l2, c4_r)

    # Right side: T2 relabelled to match top and bot chi bonds
    T2 = env.T2.relabels({"t2_u": "c2_d", "t2_d": "c3_u"})

    # Combine left with T2  (contract c2_d)
    left_right = contract(left, T2)  # (u2, l2, c4_r, r2, c3_u)

    # Close with bottom  (contract c4_r and c3_u)
    E_tensor = contract(left_right, bot, output_labels=["u2", "d2", "l2", "r2"])
    return E_tensor.todense()


# ---------------------------------------------------------------------------
# 2. Norm environment matvec
# ---------------------------------------------------------------------------


def norm_environment_matvec(
    A: Tensor,
    env: CTMTensorEnv,
    v: Tensor,
) -> jnp.ndarray:
    """Apply the single-site norm environment metric to vector v.

    This is the *raw* metric ``N``, carrying the CTM environment's arbitrary
    overall scale; :func:`precondition_gradient` inverts the normalised
    ``N ‖A‖² / ⟨A|N|A⟩`` instead.

    Computes ``(N·v)_{u',d',l',r',s} = E_{(u,u'),(d,d'),(l,l'),(r,r')} v_{u,d,l,r,s}``
    where E is the CTM environment contracted around the central site.

    The physical index passes through unchanged (delta_{s,s'} under the metric).

    Fusing convention: D² = ket(slow) * D + bra(fast), matching
    ``_build_double_layer_tensor`` in ``_ctm_tensor_init.py``.

    Args:
        A: iPEPS site tensor (used only for shape metadata).
        env: Converged CTM environment.
        v: Input vector, same type and shape as A.

    Returns:
        Dense array of shape ``(D, D, D, D, d)``.
    """
    E = _contract_single_site_environment(env)
    v_dense = v.todense()
    D = v_dense.shape[0]
    d = v_dense.shape[-1]
    # Nv[A,B,C,D,s] = sum_{a,b,c,d} E[aA, bB, cC, dD] * v[a,b,c,d,s]
    #
    # Reshape E from (D², D², D², D²) to (D^4, D^4) matrix mapping
    # ket indices to bra indices, then apply as matmul.  This avoids
    # 8-dim einsum which crashes XLA autotuning on GPU for small D.
    #
    # E[i,j,k,l] with i=a*D+A (ket-slow fusing).  We need:
    #   E_mat[A*D³+B*D²+C*D+D_, a*D³+b*D²+c*D+d_]
    # = E[a*D+A, b*D+B, c*D+C, d_*D+D_]
    #
    # Reshape to (D,D, D,D, D,D, D,D), transpose bra indices out,
    # then flatten.  The 8-dim intermediate is fine as a reshape+transpose
    # (no einsum/fusion needed — XLA handles permutations natively).
    E_mat = _metric_matrix(E, D)
    v_mat = v_dense.reshape(D**4, d)
    Nv_mat = E_mat @ v_mat  # (D^4, d)
    return Nv_mat.reshape(D, D, D, D, d)


# ---------------------------------------------------------------------------
# 3. GMRES-based gradient preconditioning
# ---------------------------------------------------------------------------


def _metric_matrix(E: jnp.ndarray, D: int) -> jnp.ndarray:
    """Reshape the contracted environment into the ``(D^4, D^4)`` metric.

    ``E_mat[bra, ket]`` with ``E_mat[A*D³+B*D²+C*D+D_, a*D³+b*D²+c*D+d_] =
    E[a*D+A, b*D+B, c*D+C, d_*D+D_]`` (ket-slow fusing, see
    :func:`norm_environment_matvec`).  Built by reshape + transpose rather
    than an 8-dim einsum, which crashes XLA autotuning on GPU for small D.
    """
    return (
        E.reshape(D, D, D, D, D, D, D, D)
        .transpose(1, 3, 5, 7, 0, 2, 4, 6)
        .reshape(D**4, D**4)
    )


def _normalized_metric_matrix(A: Tensor, env: CTMTensorEnv) -> jnp.ndarray | None:
    """The local metric of the *normalised* state, ``N ‖A‖² / ⟨A|N|A⟩``.

    ``N`` (the contracted single-site environment) carries the overall scale
    of the CTM tensors, which is a normalisation *convention* (each CTM move
    rescales C/T, and two exact gauges of one environment -- e.g.
    ``forward_gauge="phase"`` vs ``"bond_phase"`` -- differ in it).  Dividing
    by the Rayleigh quotient ``⟨A|N|A⟩ / ⟨A|A⟩`` removes it: the result is
    invariant under ``env -> c·env`` (any nonzero ``c``, including a phase or
    sign) and under ``A -> a·A``, and its expectation value along ``A`` is
    exactly 1.  ``⟨A|N|A⟩`` is the single-site norm ``⟨ψ|ψ⟩`` per site, so
    for the unit-norm site tensors the optimiser carries this is
    ``N / ⟨ψ|ψ⟩``: the metric of the normalised state, consistent with the
    ratio energy ``⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`` whose gradient is already divided by
    ``⟨ψ|ψ⟩`` (Rader et al. Eq. 9/11 write ``N`` for an unnormalised ``ψ``
    and leave its scale implicit).

    ``⟨A|N|A⟩`` is evaluated with the same operator that is inverted, so it
    is the right normaliser for that operator whatever its sign/phase.

    Returns:
        The ``(D^4, D^4)`` normalised metric, or ``None`` if the norm is
        degenerate: non-finite, or ``|⟨A|N|A⟩| <= eps·‖N‖_F·‖A‖²`` (``A`` is
        numerically in the null space of ``N``; a relative floor, so the
        test itself is invariant under both rescalings).
    """
    E = _contract_single_site_environment(env)
    A_dense = A.todense()
    D = A_dense.shape[0]
    d = A_dense.shape[-1]
    E_mat = _metric_matrix(E, D)
    A_mat = A_dense.reshape(D**4, d)
    norm_A_sq = jnp.real(jnp.vdot(A_mat, A_mat))
    psi_norm = jnp.vdot(A_mat, E_mat @ A_mat)  # <psi|psi> per site
    eps = jnp.finfo(jnp.result_type(E_mat.dtype, A_mat.dtype)).eps
    floor = eps * jnp.linalg.norm(E_mat) * norm_A_sq
    if not bool(jnp.isfinite(psi_norm)) or not float(jnp.abs(psi_norm)) > float(floor):
        return None
    N_hat = E_mat * (norm_A_sq / psi_norm)
    if not jnp.iscomplexobj(A_dense):
        # A real state has a real symmetric metric; a complex environment for
        # it differs only by an overall phase, which the division just
        # cancelled.  Drop the roundoff imaginary part so the GMRES matvec
        # keeps the real RHS's dtype (Codex P2 on #1068).
        N_hat = jnp.real(N_hat)
    return N_hat


@partial(jax.jit, static_argnames=("tol", "maxiter"))
def _jit_metric_gmres_solve(E_mat, delta, g_flat, *, tol, maxiter):
    """Solve ``(N̂ + delta*I) x = g`` by GMRES, compiled once per configuration.

    JAX's GMRES is a ``lax.while_loop``.  Called outside a jit with a
    ``matvec`` closure built fresh on every call, the loop was traced and
    compiled on every call -- twice per optimizer step (1.38 s per step on
    GPU at 2-site D=3 chi=16).  Here the matvec is built inside the trace and
    ``E_mat``, ``delta`` and ``g_flat`` are traced arguments, so a later call
    with new values and the same shapes reuses the compiled loop (cf. #1087).
    ``x0 = g_flat`` as before.
    """
    n_virt = E_mat.shape[0]
    d = g_flat.shape[0] // n_virt

    def matvec(v_flat):
        Nv_mat = E_mat @ v_flat.reshape(n_virt, d)
        return Nv_mat.reshape(-1) + delta * v_flat

    x, _ = jax_gmres(matvec, g_flat, x0=g_flat, tol=tol, maxiter=maxiter)
    return x


def precondition_gradient(
    A: Tensor,
    env: CTMTensorEnv,
    grad: Tensor,
    delta: float,
    config: iPEPSConfig,
) -> jnp.ndarray:
    """Solve ``(N̂ + delta*I) g' = g`` via GMRES, ``N̂ = N ‖A‖² / ⟨A|N|A⟩``.

    ``N`` is the local (single-site) norm metric of Rader et al.,
    arXiv:2511.09546, Eq. 11.  It is normalised by its Rayleigh quotient at
    ``A`` (see :func:`_normalized_metric_matrix`), so ``g'`` does not depend
    on the arbitrary overall scale of the CTM environment, nor on the scale
    of ``A``.  Consequently ``delta`` is measured relative to ``N̂``'s
    expectation value along the current state, which is exactly 1: a
    ``delta`` of 1 regularises the metric by its own scale along ``A``.
    (Before this normalisation ``delta`` was relative to whatever scale the
    CTM tensors happened to carry.)

    Degenerate norm (``⟨A|N|A⟩`` zero or non-finite): the metric is
    unusable, so a ``RuntimeWarning`` is emitted and ``grad`` is returned
    unpreconditioned (the identity ``H_0`` of plain L-BFGS / CG), never a
    NaN direction.

    Args:
        A: Current iPEPS site tensor (Dense or Symmetric; densified, as is
            the gradient -- both are single-site sized).
        env: Converged CTM environment (from energy step).
        grad: Energy gradient w.r.t. A (same Tensor type).
        delta: Regularization parameter (|dE| or ||g||^2), relative to the
            normalised metric (see above).
        config: iPEPS config with GMRES settings.

    Returns:
        Preconditioned gradient as dense array, shape ``(D, D, D, D, d)``.
    """
    g_dense = grad.todense()
    D = g_dense.shape[0]
    d = g_dense.shape[-1]
    g_flat = g_dense.reshape(-1)

    E_mat = _normalized_metric_matrix(A, env)
    if E_mat is None:
        warnings.warn(
            "metric preconditioner: degenerate state norm <A|N|A> (zero or "
            "non-finite); returning the unpreconditioned gradient",
            RuntimeWarning,
            stacklevel=2,
        )
        return g_dense

    g_precond = _jit_metric_gmres_solve(
        E_mat,
        # One dtype for every caller (a Python float on some steps, a JAX
        # scalar on others), so the compiled solve is not keyed on it.
        jnp.asarray(delta, dtype=jnp.real(g_flat).dtype),
        g_flat,
        tol=config.metric_gmres_tol,
        maxiter=config.metric_gmres_maxiter,
    )
    return g_precond.reshape(D, D, D, D, d)


def precondition_gradient_multisite(
    site_tensors: dict,
    envs: dict,
    grads: dict,
    delta: float,
    config: iPEPSConfig,
) -> dict:
    """Apply metric preconditioning independently per site.

    The metric is block-diagonal in site index (local approximation),
    so each site's gradient is preconditioned using its own environment,
    normalised by that site's own ``⟨A|N|A⟩`` (each site's CTM environment
    carries an independent scale; see :func:`precondition_gradient`).

    Args:
        site_tensors: ``{(r, c): Tensor}`` current site tensors.
        envs: ``{(r, c): CTMTensorEnv}`` converged environments.
        grads: ``{(r, c): Tensor}`` gradients per site.
        delta: Regularization parameter.
        config: iPEPS config.

    Returns:
        ``{(r, c): jnp.ndarray}`` preconditioned gradients per site.
    """
    return {
        key: precondition_gradient(
            site_tensors[key], envs[key], grads[key], delta, config
        )
        for key in grads
    }


# ---------------------------------------------------------------------------
# 4. L-BFGS two-loop recursion (Nocedal Algorithm 7.4)
# ---------------------------------------------------------------------------

LBFGS_PAIR_RTOL = 1e-8  # a pair enters when s.y > LBFGS_PAIR_RTOL |s| |y|


def keep_lbfgs_pair(s: jnp.ndarray, y: jnp.ndarray) -> bool:
    """Whether the curvature pair (s, y) enters the L-BFGS history.

    Yes when s.y > ``LBFGS_PAIR_RTOL`` |s| |y|: the angle of s and y
    decides, not their size.  A negative, a zero or a nearly orthogonal pair
    is dropped.  For complex parameters s.y is Re(s^H y), the inner product
    of the real and imaginary parts.

    Every hand-rolled L-BFGS loop uses this rule: the dense 1x1, 2-site and
    multisite loops of ``ipeps_optimize`` and the charged C4v loop.  The
    dense loops had an absolute floor, s.y > 1e-10, which depends on the
    energy scale.  At D=2, chi=16 it dropped every pair once |g| fell below
    about 8e-6, all with cos(s, y) = 0.26-0.99.
    """
    sy = float(jnp.real(jnp.vdot(s, y)))
    return sy > LBFGS_PAIR_RTOL * float(jnp.linalg.norm(s)) * float(jnp.linalg.norm(y))


def lbfgs_two_loop(
    grad: jnp.ndarray,
    history: list[tuple[jnp.ndarray, jnp.ndarray, float]],
    h0_matvec: Callable[[jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    """L-BFGS two-loop recursion (Nocedal Algorithm 7.4).

    Computes ``H_k @ grad`` where ``H_k`` is the L-BFGS approximation to the
    inverse Hessian, with ``h0_matvec`` providing the initial ``H_0``.

    Args:
        grad: Gradient vector (flat 1D array).
        history: List of ``(s_k, y_k, rho_k)`` tuples, oldest first.
            ``s_k = x_{k+1} - x_k``, ``y_k = g_{k+1} - g_k``,
            ``rho_k = 1 / (y_k . s_k)``.
        h0_matvec: Function applying the initial inverse Hessian ``H_0``.
            Standard L-BFGS: ``lambda v: gamma * v``.
            Metric-preconditioned: GMRES solve of ``(N + delta*I) v = q``.

    Returns:
        L-BFGS direction ``H_k @ grad`` (flat 1D array).
    """
    q = grad.copy()
    alphas = []

    # First loop: newest to oldest
    for s, y, rho in reversed(history):
        alpha = rho * jnp.vdot(s, q)
        q = q - alpha * y
        alphas.append(alpha)
    alphas.reverse()

    # Apply initial inverse Hessian
    r = h0_matvec(q)

    # Second loop: oldest to newest
    for i, (s, y, rho) in enumerate(history):
        beta = rho * jnp.vdot(y, r)
        r = r + s * (alphas[i] - beta)

    return r
