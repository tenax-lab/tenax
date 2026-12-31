"""Reference-mode dense C4v CTM forward fixed-point utilities.

This module provides the forward fixed-point map used by the opt-in
reference-mode iPEPS AD path. Backward/implicit differentiation is added
separately.

References
----------
- Liao, Liu, Wang, Xiang, "Differentiable Programming Tensor Networks",
  Phys. Rev. X 9, 031041 (2019). arXiv:1903.09650.
  Original implicit-diff CTM recipe; notes the near-singular ``(I - J^T)``
  adjoint system and the need for regularization.
- Francuz, Schmoll, Rizzi, Eisert, Naumann, "Stable and efficient
  differentiation of tensor network algorithms",
  Phys. Rev. Research 7, 013237 (2025). arXiv:2311.11894.
  The paper this reference-mode C4v path implements (dense C4v fixed-point
  backward, truncated-eigh Lorentzian VJP).
- Naumann, Weerda, Rizzi, Eisert, Schmoll, "variPEPS — a versatile tensor
  network library for variational ground state simulations in two spatial
  dimensions", SciPost Phys. Codebases (arXiv:2308.12358). Similar Krylov
  adjoint with diagonal scaling; we mirror its damping strategy.

The gauge of the fixed point (#1324, #1327)
-------------------------------------------
The implicit backward differentiates ``x* = f(x*, A)`` and so needs the
fixed point to hold element-wise.  A plain sweep does not give that: the
eigensolver picks the kept projector's column basis freely, the diagonal
``C`` does not see it, and ``T`` changes by O(1) on every sweep while its
gauge-invariant content has converged.  The backward then solved the
adjoint system of a point that is not a fixed point, and the gradient
missed finite differences by a factor of up to 3 (#1324).

So the forward ends with a *polish*: sweeps that end in the canonical
gauge of ``_ctm_tensor_c4v._c4v_canonical_rotation``
(``_c4v_sweep_with_projector(canonical_gauge=True)``), run until ``(C, T)``
stops changing element-wise, and the backward differentiates that same
map.  The canonical gauge is a function of the output alone, so the map
is invariant under a gauge transform of its input.  An earlier fix
aligned each projector to a fixed reference projector instead.  That
reference lives in the *input* space, whose basis is itself gauge
dependent, so on a state with a paired corner spectrum (``w, -w`` or
``w, w``) the aligned sweep went round a two-element gauge orbit, and its
Jacobian had eigenvalues +1 and -1, which make the adjoint system
singular (#1327).
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab as _krylov_bicgstab
from jax.scipy.sparse.linalg import gmres as _krylov_gmres

from tenax.algorithms._ctm_tensor_c4v import (
    _c4v_sweep,
    _c4v_sweep_with_projector,
    _c4v_to_full_env,
)
from tenax.algorithms._ctm_tensor_convergence import (
    _ctm_sv_diff,
    _forced_corner_rank,
    _max_virtual_bond_dim,
)
from tenax.algorithms._ctm_tensor_init import (
    _build_double_layer_tensor,
    initialize_ctm_tensor_env,
)
from tenax.algorithms._lorentzian_eigh import (
    _truncated_eigh_lorentzian_backward,
    truncated_eigh_regularized,
)
from tenax.algorithms.ipeps_config import CTMConfig
from tenax.core.tensor import DenseTensor, SymmetricTensor, Tensor
from tenax.linalg import _dense_svd

__all__ = [
    "_truncated_eigh_lorentzian_backward",
    "_solve_linear_adjoint",
    "ctm_tensor_c4v_reference_backward",
    "ctm_tensor_c4v_reference_converge_reduced",
    "ctm_tensor_c4v_reference_fixed_point",
    "truncated_eigh_regularized",
]


def _tree_sub(a, b):
    return jax.tree.map(lambda x, y: x - y, a, b)


def _tree_l2_norm(tree) -> float:
    leaves = jax.tree.leaves(tree)
    if not leaves:
        return 0.0
    total = sum(jnp.sum(jnp.abs(x) ** 2) for x in leaves)
    return float(jnp.sqrt(total))


def _tree_all_finite(tree) -> bool:
    leaves = jax.tree.leaves(tree)
    return all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def _ctm_tensor_c4v_reference_fixed_point_reduced(
    A: Tensor,
    config: CTMConfig,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Run dense C4v CTM to a fixed point (reduced C/T representation)."""
    if isinstance(A, SymmetricTensor):
        raise TypeError(
            "ctm_ad_mode='c4v_reference' currently supports dense tensors only."
        )
    if not isinstance(A, DenseTensor):
        raise TypeError(
            f"Expected DenseTensor for reference C4v mode, got {type(A).__name__}."
        )

    a = _build_double_layer_tensor(A)
    env = initialize_ctm_tensor_env(A, config.chi)

    C = env.C1.relabels({"c1_d": "c_a", "c1_r": "c_b"})
    T = env.T1.relabels({"t1_l": "t_l", "u2": "D2", "t1_r": "t_r"})

    prev_sv = None
    residual = float("inf")
    converged = False
    iters = 0
    min_iter = max(int(getattr(config, "min_iter", 1)), 1)

    for it in range(int(config.max_iter)):
        C, T = _c4v_sweep(C, T, a, config.chi, config.projector_method)
        iters = it + 1
        current_sv = _dense_svd(C.todense(), compute_uv=False)

        if prev_sv is not None:
            residual = float(
                _ctm_sv_diff(
                    current_sv,
                    prev_sv,
                    max_rank=_forced_corner_rank(_max_virtual_bond_dim(a)),
                )
            )
            if iters >= min_iter and residual < float(config.conv_tol):
                converged = True
                break
        prev_sv = current_sv

    C, T, P_ref, gauge_residual, polish_iters = _polish_to_elementwise_fixed_point(
        C, T, a, config
    )
    meta = {
        "iters": iters,
        "residual": residual,
        "converged": converged and gauge_residual < float(config.conv_tol),
        "gauge_residual": gauge_residual,
        "polish_iters": polish_iters,
        "P_ref": P_ref,
    }
    return C, T, meta


def _rel_change(new: Tensor, old: Tensor) -> float:
    old_d = old.todense()
    return float(jnp.linalg.norm(new.todense() - old_d) / jnp.linalg.norm(old_d))


def _polish_to_elementwise_fixed_point(C: Tensor, T: Tensor, a: Tensor, config):
    """Sweep in a fixed gauge until ``(C, T)`` is fixed element-wise.

    Real input sweeps in the canonical gauge (#1327).  Complex input sweeps
    against one fixed reference projector ``P*``, the first sweep's (#1324):
    there the C4v gauge group is real orthogonal, which cannot remove the
    eigensolver's complex column phases, and on a complex D=2 state at
    chi=4 (``_complex_state(5)`` of the #1327 tests) the canonical-gauge
    polish ended at a change of 0.591 after 200 sweeps.  Stops when the
    largest relative element-wise change of ``C`` and ``T`` over one sweep
    is below ``conv_tol``, or after ``max_iter`` sweeps.  Returns
    ``(C, T, P*, change, sweeps)``, with ``P* = None`` on real input.
    """
    P_ref = None
    change = float("inf")
    sweeps = 0
    if jnp.iscomplexobj(T.todense()):
        C, T, P_ref = _c4v_sweep_with_projector(
            C, T, a, config.chi, config.projector_method
        )
        sweeps = 1
    for _ in range(max(int(config.max_iter), 1)):
        C_new, T_new, _P = _c4v_sweep_with_projector(
            C,
            T,
            a,
            config.chi,
            config.projector_method,
            canonical_gauge=P_ref is None,
            align_to=P_ref,
        )
        sweeps += 1
        if sweeps > 1:
            change = max(_rel_change(C_new, C), _rel_change(T_new, T))
        C, T = C_new, T_new
        if change < float(config.conv_tol):
            break
    return C, T, P_ref, change, sweeps


def ctm_tensor_c4v_reference_fixed_point(
    A: Tensor,
    config: CTMConfig,
) -> tuple[Any, dict[str, Any]]:
    """Run dense C4v CTM to a fixed point and return diagnostics."""
    C, T, meta = _ctm_tensor_c4v_reference_fixed_point_reduced(A, config)
    env_full = _c4v_to_full_env(C, T)
    return env_full, meta


def _build_env_diag_preconditioner(
    C: Tensor,
    T: Tensor,
    diag_shift: float,
):
    c_scale = 1.0 / (jnp.mean(jnp.abs(C.todense())) + diag_shift)
    t_scale = 1.0 / (jnp.mean(jnp.abs(T.todense())) + diag_shift)

    def precondition(v):
        v_c, v_t = v
        return (v_c * c_scale, v_t * t_scale)

    return precondition


def _solve_linear_adjoint(
    apply_i_minus_jt,
    rhs,
    config: CTMConfig,
    *,
    preconditioner=None,
) -> tuple[Any, dict[str, Any]]:
    """Solve ``(I - J^T) lambda = rhs`` with reference-mode Krylov policy."""
    maxiter = int(config.adjoint_maxiter)
    tol = float(config.adjoint_tol)
    requested = str(config.adjoint_solver)
    residual_target = max(tol * 10.0, 1e-12)

    def _solve_bicg(x0):
        lam, info = _krylov_bicgstab(
            apply_i_minus_jt,
            rhs,
            x0=x0,
            tol=tol,
            maxiter=maxiter,
            M=preconditioner,
        )
        return lam, info

    def _solve_gmres(x0):
        lam, info = _krylov_gmres(
            apply_i_minus_jt,
            rhs,
            x0=x0,
            tol=tol,
            maxiter=maxiter,
            restart=min(maxiter, 20),
            M=preconditioner,
        )
        return lam, info

    def _residual_norm(lam):
        return _tree_l2_norm(_tree_sub(apply_i_minus_jt(lam), rhs))

    def _is_success(lam, info, residual, *, solver: str) -> bool:
        if not _tree_all_finite(lam) or not jnp.isfinite(residual):
            return False
        if solver == "gmres" and int(info) != 0:
            return False
        return residual <= residual_target

    used_fallback = False
    if requested == "gmres":
        lam, info = _solve_gmres(rhs)
        solver_used = "gmres"
        residual = _residual_norm(lam)
    else:
        lam, info = _solve_bicg(rhs)
        solver_used = "bicgstab"
        residual = _residual_norm(lam)
        if not _is_success(lam, info, residual, solver="bicgstab"):
            lam, info = _solve_gmres(lam)
            solver_used = "gmres"
            residual = _residual_norm(lam)
            used_fallback = True

    converged = _is_success(lam, info, residual, solver=solver_used)
    meta = {
        "solver_requested": requested,
        "solver_used": solver_used,
        "used_fallback": used_fallback,
        "residual": residual,
        "tol": tol,
        "maxiter": maxiter,
        "info": None if info is None else int(info),
        "converged": bool(converged),
    }
    if not converged:
        raise RuntimeError(
            f"Reference-mode Krylov adjoint solver ({solver_used}) failed to "
            f"converge: residual={float(residual):.3e}, target<={residual_target:.3e}, "
            f"info={meta['info']}. Using a non-solution would corrupt gradients. "
            f"Increase adjoint_maxiter or loosen adjoint_tol."
        )
    return lam, meta


def _ctm_tensor_c4v_reference_implicit_backward(
    A: DenseTensor,
    C: Tensor,
    T: Tensor,
    g: tuple[Tensor, Tensor],
    config: CTMConfig,
    P_ref: Tensor | None = None,
) -> tuple[DenseTensor, dict[str, Any]]:
    """Matrix-free implicit backward for reference-mode C4v CTM.

    Differentiates the canonical-gauge sweep that the forward polish
    converged with, of which ``(C, T)`` is an element-wise fixed point
    (#1324, #1327).
    """
    a = _build_double_layer_tensor(A)
    g_c, g_t = g

    # The map the forward polish converged with: the canonical gauge on real
    # input, the alignment to the fixed reference projector on complex input.
    def _canonical_map(c, t, a_site):
        c, t, _P = _c4v_sweep_with_projector(
            c,
            t,
            a_site,
            config.chi,
            config.projector_method,
            canonical_gauge=P_ref is None,
            align_to=P_ref,
        )
        return c, t

    def _step_env(env_pair):
        c_in, t_in = env_pair
        return _canonical_map(c_in, t_in, a)

    _, vjp_env_fn = jax.vjp(_step_env, (C, T))

    def _step_site(A_in):
        return _canonical_map(C, T, _build_double_layer_tensor(A_in))

    _, vjp_site_fn = jax.vjp(_step_site, A)

    # Tikhonov-damped adjoint matvec. Near a CTM fixed point, ``J`` has
    # eigenvalues approaching 1 along the slowest-decaying modes, so
    # ``(I - J^T)`` is near-singular and Krylov solvers stall. Adding
    # ``tau * I`` shifts every eigenvalue by ``+tau``, bounding the condition
    # number at ``(sigma_max + tau) / tau`` at the cost of an O(tau) bias in
    # the gradient along the near-null directions. See the module docstring
    # for references (Liao et al. 2019; Francuz et al. 2025; variPEPS).
    from tenax.algorithms.ipeps_config import adjoint_tikhonov_for

    # Default 0.0 (#1327): the canonical-gauge sweep has no gauge eigenvalue
    # at 1, so the undamped solve converges.
    # P_ref is set exactly for complex input (the #1324 alignment), where the
    # undamped default is not measured; real input defaults to 0.0.
    tikhonov = adjoint_tikhonov_for(
        config, "c4v_reference" if P_ref is None else "c4v_reference_complex"
    )

    if tikhonov > 0.0:

        def _apply_i_minus_jt(v):
            jtv = vjp_env_fn(v)[0]
            base = _tree_sub(v, jtv)
            return jax.tree.map(lambda b, w: b + tikhonov * w, base, v)
    else:

        def _apply_i_minus_jt(v):
            jtv = vjp_env_fn(v)[0]
            return _tree_sub(v, jtv)

    precond = _build_env_diag_preconditioner(
        C, T, float(getattr(config, "adjoint_diag_shift", 1e-12))
    )
    lam, solve_meta = _solve_linear_adjoint(
        _apply_i_minus_jt,
        (g_c, g_t),
        config,
        preconditioner=precond,
    )
    solve_meta["tikhonov"] = tikhonov
    dA = vjp_site_fn(lam)[0]
    return dA, solve_meta


def ctm_tensor_c4v_reference_backward(
    A: DenseTensor,
    C: Tensor,
    T: Tensor,
    g_c: Tensor,
    g_t: Tensor,
    config: CTMConfig,
    *,
    P_ref: Tensor | None = None,
) -> tuple[DenseTensor, dict[str, Any]]:
    """Run one implicit-adjoint solve for diagnostics/testing.

    ``(C, T)`` must be an element-wise fixed point of the forward's polish,
    as ``_ctm_tensor_c4v_reference_fixed_point_reduced`` returns it, and
    ``P_ref`` its ``meta["P_ref"]``: ``None`` on real input (the canonical
    gauge), the reference projector on complex input.
    """
    return _ctm_tensor_c4v_reference_implicit_backward(
        A, C, T, (g_c, g_t), config, P_ref
    )


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def ctm_tensor_c4v_reference_converge_reduced(
    A: DenseTensor,
    config: CTMConfig,
) -> tuple[Tensor, Tensor]:
    """Fixed-point converger returning reduced C4v env ``(C, T)``."""
    C, T, _meta = _ctm_tensor_c4v_reference_fixed_point_reduced(A, config)
    return C, T


def _ctm_tensor_c4v_reference_converge_reduced_fwd(A: DenseTensor, config: CTMConfig):
    C, T, meta = _ctm_tensor_c4v_reference_fixed_point_reduced(A, config)
    return (C, T), (A, C, T, meta["P_ref"])


def _ctm_tensor_c4v_reference_converge_reduced_bwd(
    config: CTMConfig,
    residuals,
    g,
):
    A, C, T, P_ref = residuals
    g_c, g_t = g
    dA, _solve_meta = _ctm_tensor_c4v_reference_implicit_backward(
        A, C, T, (g_c, g_t), config, P_ref
    )
    return (dA,)


ctm_tensor_c4v_reference_converge_reduced.defvjp(
    _ctm_tensor_c4v_reference_converge_reduced_fwd,
    _ctm_tensor_c4v_reference_converge_reduced_bwd,
)
