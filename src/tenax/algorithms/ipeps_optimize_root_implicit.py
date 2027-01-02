"""Ground-state optimization driven by root implicit AD (#715).

Wires the root-implicit ``*_energy_and_grad`` entry points into
``optimize_gs_ad`` behind ``CTMConfig.ctm_ad_mode="root_implicit"``.

Root implicit differentiation (arXiv:2607.15030) characterises the converged
environment as the root of an *algebraic* equation ``F(y, p) = 0`` and gets the
gradient from a single un-nested linear solve.  No SVD or eigh backward appears
anywhere in the gradient path, which is the point: #566 (block-sparse AD
compile wall) and #687 (symmetric CTM AD accuracy floor) are specifically those
VJPs inside the compiled backward.

.. important::
    **This is not a speed optimization.**  Per #715's own cost/benefit, the
    crossover where implicit beats fixed-point appears only at large ``D²χ``;
    at ``D = 3-4``, ``chi = 16-24`` we are on the wrong side of it, and our
    fixed-point baseline is *better* than the one the paper benchmarks against
    (they pay a nested Sylvester solve for sparse SVDs; we take a thin SVD with
    JAX's closed-form VJP).  The reasons to use this path are **stability**
    (it removes the degenerate-singular-value failure class outright) and
    block-sparse accuracy/compile cost.

Architectural note -- why this is a separate optimizer loop rather than a
backward swap.  The ``*_energy_and_grad`` entry points replace the *whole*
``value_and_grad``, not just the backward: each runs its own CTM convergence
(``max_iter``, ``conv_tol``, ``min_iter``, ``polish_steps``) and takes **no
warm-start environment**.  So every optimizer step reconverges CTM from cold,
and the knobs that ride on a warm-started environment -- chi auto-bump,
chi ramping, environment checkpointing -- have nothing to attach to.  Those
hard-error in :func:`validate_root_implicit_config` rather than silently
no-op; this codebase has been burned repeatedly by silent inapplicability
(#723, #760, #762).
"""

from __future__ import annotations

__all__ = [
    "optimize_gs_ad_root_implicit",
    "root_implicit_variant",
    "validate_root_implicit_config",
]

import logging
import time as _time
import warnings

import jax
import jax.numpy as jnp

from tenax.algorithms.ipeps_config import iPEPSConfig
from tenax.core.tensor import DenseTensor, Tensor

_logger = logging.getLogger(__name__)

# ``ctm_ad_mode`` values handled here.  "root_implicit" auto-selects among the
# *dense* variants from the unit cell and ``gs_c4v``; the symmetric variant must
# be asked for by name, because it is far and away the most expensive engine
# here -- 4.78 GB and ~180 s for a single gradient at D=2, chi=4 (8.63 GB before
# #731).  ``gs_c4v=True`` on a 1x1 cell selects the paper's §III C4v engine,
# which optimises the C4v coefficients.  Measured against ``c4v_reference``
# (benchmarks/bench_c4v_root_implicit.py): FD-accurate to 1e-7 and 1.0-2.2x
# faster per gradient at D=2-4, chi=8-36.
ROOT_IMPLICIT_MODES = ("root_implicit", "root_implicit_symmetric")


def root_implicit_variant(config: iPEPSConfig) -> str:
    """Return which root-implicit engine ``config`` selects.

    ``"asym"`` (dense 1x1), ``"c4v"`` (dense 1x1 with ``gs_c4v=True``),
    ``"cell"`` (dense multisite) or ``"symmetric"``.

    **This does not validate the unit cell.**  ``"root_implicit_symmetric"``
    selects the symmetric engine on the mode alone, so a non-1x1 unit cell
    still returns ``"symmetric"`` here -- the engine is 1x1 only, and it is
    :func:`validate_root_implicit_config` that refuses the combination rather
    than this dispatcher.  Keeping the two apart is deliberate: a dispatcher
    that silently reported ``"cell"`` for a mode the user spelled
    ``symmetric`` would produce an error message about the wrong engine.
    """
    mode = getattr(config.ctm, "ctm_ad_mode", None)
    if mode == "root_implicit_symmetric":
        return "symmetric"
    if mode != "root_implicit":
        raise ValueError(f"not a root-implicit mode: {mode!r}")
    if config.unit_cell != "1x1":
        return "cell"
    return "c4v" if getattr(config, "gs_c4v", False) else "asym"


def validate_root_implicit_config(config: iPEPSConfig) -> None:
    """Reject configurations the root-implicit path cannot honour.

    Every rejection here is a knob that would otherwise be **silently
    ignored**, because the ``*_energy_and_grad`` entry points own their CTM
    convergence and accept no warm-start environment.  Failing loudly at
    config time.

    ``gs_metric_precond`` is deliberately *not* in this list even though it is
    equally unhonourable here (the metric inner product needs a per-step
    environment).  It defaults to ``True``, so rejecting it would make
    ``ctm_ad_mode="root_implicit"`` unusable without an unrelated opt-out.  It
    warns and falls back instead.
    """
    ctm = config.ctm
    unsupported: list[tuple[str, str]] = []

    if ctm.chi_auto_bump:
        unsupported.append(
            ("chi_auto_bump", "the entry points converge their own environment")
        )
    if getattr(ctm, "ctmrg_heuristic_increase_chi", False):
        unsupported.append(
            (
                "ctmrg_heuristic_increase_chi",
                "in-CTM chi growth needs the forward loop this path replaces",
            )
        )
    if getattr(ctm, "chi_ramp", None) is not None:
        unsupported.append(("chi_ramp", "chi is fixed for the lifetime of the solve"))
    if config.gs_checkpoint_path is not None:
        unsupported.append(
            (
                "gs_checkpoint_path",
                "there is no warm-start environment to checkpoint",
            )
        )
    if config.cg_gates is not None:
        unsupported.append(
            ("cg_gates", "coarse-grained gates have no root-implicit objective")
        )
    # #792.  Both are opt-in -- you only get them by asking -- so an
    # unsatisfiable request is an error here.  ``gs_line_search`` is NOT in
    # this list: it is effectively default-on (``gs_optimizer`` defaults to
    # 'lbfgs' and ``gs_line_search=None`` means auto-on), so refusing it would
    # reject the path's own default configuration.  It warns instead, in
    # ``optimize_gs_ad_root_implicit``, the same way ``gs_metric_precond``
    # does.
    if config.gs_optimizer.lower() == "cg":
        unsupported.append(
            (
                "gs_optimizer='cg'",
                "the loop would run plain gradient descent under that name -- "
                "no retained previous gradient, no Polak-Ribiere coefficient, "
                "no conjugate direction. Use 'lbfgs' or 'adam'",
            )
        )
    # gs_c4v selects the C4v engine on a 1x1 cell.  Elsewhere nothing on this
    # path projects into the C4v basis, so the first update could leave the
    # requested symmetry sector.
    if getattr(config, "gs_c4v", False) and root_implicit_variant(config) != "c4v":
        unsupported.append(
            (
                "gs_c4v",
                "only ctm_ad_mode='root_implicit' with unit_cell='1x1' has a "
                "C4v engine; the symmetric and multisite engines do not "
                "project into the C4v basis, so the first update could leave "
                "the requested symmetry sector",
            )
        )
    # ``root_implicit_variant`` dispatches the symmetric mode on
    # ``ctm_ad_mode`` ALONE, so ``root_implicit_symmetric`` + a non-1x1 unit
    # cell returns "symmetric" and sails past the ``variant == "cell"``
    # rejection.  While the symmetric arm was unwired that was harmless -- it
    # hit a NotImplementedError either way -- but wiring it made the
    # combination *run*: the 1-site engine on one A_init, with the configured
    # multisite structure silently dropped and an energy returned for a
    # different physical model.  Exactly the silent-inapplicability shape this
    # validator exists for.
    if config.ctm.ctm_ad_mode == "root_implicit_symmetric" and (
        config.unit_cell != "1x1"
    ):
        unsupported.append(
            (
                f"unit_cell={config.unit_cell!r} with "
                "ctm_ad_mode='root_implicit_symmetric'",
                "the symmetric engine is 1x1 only; it would optimise a single "
                "site tensor and drop the unit cell you asked for. There is no "
                "multisite root-implicit energy yet -- see #894",
            )
        )
    # ``rel_floor``'s own docstring says it is "consulted by
    # ctm_ad_mode='root_implicit' only", and until now nothing enforced the
    # narrower truth: only the *dense 1x1* engine takes it.  Neither
    # sym_root_implicit_energy_and_grad nor cell_root_implicit_energy_and_grad
    # has the parameter, so setting it alongside the symmetric mode was
    # silently dropped -- the #723/#760/#762 shape this validator exists for.
    if (
        getattr(ctm, "rel_floor", None) is not None
        and root_implicit_variant(config) != "asym"
    ):
        unsupported.append(
            (
                "rel_floor",
                "only the dense 1x1 engine takes a rank-clamp override; the "
                "symmetric and multisite engines derive the clamp from the "
                "dtype and would ignore this",
            )
        )
    if unsupported:
        lines = "\n".join(f"  - {k}: {why}" for k, why in unsupported)
        raise NotImplementedError(
            "ctm_ad_mode='root_implicit' does not support the following "
            f"settings, which would otherwise be silently ignored:\n{lines}\n"
            "Unset them, or use the default (fixed-point implicit) AD path."
        )


def _initial_symmetric_tensor(A_init):
    """Resolve the starting state for the symmetric variant.

    There is exactly one source: an ``A_init`` the caller supplies.  Neither
    ``su_init`` nor the random branch of :func:`_initial_tensor` can serve --
    ``ipeps()`` builds dense states throughout, and a random
    ``SymmetricTensor`` on the site indices is not a usable starting point
    anyway, since the charge structure *is* the model here rather than a
    representation detail.  Refusing loudly beats silently optimising a dense
    lift of the state the caller meant.
    """
    from tenax.core.tensor import SymmetricTensor

    if A_init is None:
        raise ValueError(
            "ctm_ad_mode='root_implicit_symmetric' needs an explicit "
            "A_init: it optimises a SymmetricTensor, and nothing in this "
            "library produces one for you -- su_init runs the dense simple "
            "update, and the random fallback builds a dense array. Pass the "
            "SymmetricTensor whose charge structure you want optimised."
        )
    if not isinstance(A_init, SymmetricTensor):
        raise TypeError(
            "ctm_ad_mode='root_implicit_symmetric' optimises a "
            f"SymmetricTensor; got {type(A_init).__name__}. For a dense state "
            "use ctm_ad_mode='root_implicit'."
        )
    return A_init


def _initial_tensor(hamiltonian_gate, A_init, config: iPEPSConfig, gate, d_phys):
    """Resolve the starting site tensor (explicit / simple-update / random)."""
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor
    from tenax.algorithms.ipeps import ipeps

    if A_init is not None:
        return A_init if isinstance(A_init, Tensor) else _wrap_as_dense_tensor(A_init)
    if config.su_init:
        _E, tensors, _envs = ipeps(gate, None, config, compute_energy=False)
        return tensors[0] if isinstance(tensors, (list, tuple)) else tensors
    D = config.max_bond_dim
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    data = jax.random.normal(k1, (D, D, D, D, d_phys)) + 1j * jax.random.normal(
        k2, (D, D, D, D, d_phys)
    )
    return _wrap_as_dense_tensor(data)


def _initial_cell_tensors(hamiltonian_gate, A_init, config: iPEPSConfig, gate, d_phys):
    """Resolve the two starting sublattice tensors for the 2-site cell path.

    Mirrors :func:`_optimize_gs_ad_2site`'s init contract: ``A_init`` is
    ``None`` or a ``(A, B)`` tuple; a simple-update warm start builds both from
    :func:`ipeps`; the random fallback draws two independent complex tensors.
    The ``su_config`` forwards ``su_independent_bond_lambdas`` for the same
    reason the 2-site path does (#851): without it a caller who opted into four
    independent spectra silently gets the shared-spectrum initialisation.
    """
    from tenax.algorithms._ipeps_optimize_shared import _wrap_as_dense_tensor

    if A_init is not None:
        if not isinstance(A_init, tuple) or len(A_init) != 2:
            raise TypeError(
                "ctm_ad_mode='root_implicit' with unit_cell='2site' takes "
                "A_init=None or a (A, B) tuple of the two sublattice tensors; "
                f"got {type(A_init).__name__}."
            )
        return tuple(
            t if isinstance(t, Tensor) else _wrap_as_dense_tensor(t) for t in A_init
        )
    if config.su_init:
        from tenax.algorithms.ipeps import ipeps
        from tenax.algorithms.ipeps_config import _su_warm_start_config

        su_config = _su_warm_start_config(
            max_bond_dim=config.max_bond_dim,
            num_imaginary_steps=config.num_imaginary_steps,
            dt=config.dt,
            ctm=config.ctm,
            su_independent_bond_lambdas=config.su_independent_bond_lambdas,
            su_engine=config.su_engine,
        )
        _E, (A_su, B_su), _envs = ipeps(gate, None, su_config, compute_energy=False)
        return A_su, B_su
    D = config.max_bond_dim
    kA, kB = jax.random.split(jax.random.PRNGKey(0))
    kA1, kA2 = jax.random.split(kA)
    kB1, kB2 = jax.random.split(kB)
    A_data = jax.random.normal(kA1, (D, D, D, D, d_phys)) + 1j * jax.random.normal(
        kA2, (D, D, D, D, d_phys)
    )
    B_data = jax.random.normal(kB1, (D, D, D, D, d_phys)) + 1j * jax.random.normal(
        kB2, (D, D, D, D, d_phys)
    )
    return _wrap_as_dense_tensor(A_data), _wrap_as_dense_tensor(B_data)


def _fan_checkerboard(params, indices_a, indices_b):
    """Place the two variational tensors on a 2x2 bipartite (Neel) cell.

    ``a`` sits on the ``(0, 0)``/``(1, 1)`` sublattice and ``b`` on
    ``(0, 1)``/``(1, 0)``.  Under ``cell_neighbors(2, 2)`` every neighbour of an
    ``a`` site is a ``b`` site and vice-versa, so this is the ordinary
    square-lattice unit cell for antiferromagnetic order.  The two ``a`` entries
    (and the two ``b`` entries) wrap the *same* array, which is what makes the
    tie a tie -- see :func:`_tie_checkerboard_grad`.
    """
    a, b = params
    return {
        (0, 0): DenseTensor(a, indices_a),
        (1, 1): DenseTensor(a, indices_a),
        (0, 1): DenseTensor(b, indices_b),
        (1, 0): DenseTensor(b, indices_b),
    }


def _tie_checkerboard_grad(grad):
    """Fold the four per-cell cotangents onto the two tied parameters.

    The engine differentiates the four cells as independent inputs, so it
    returns four cotangents.  With ``a`` shared by ``(0, 0)`` and ``(1, 1)`` the
    derivative w.r.t. ``a`` is the *sum* of the partials it drives --
    ``dE/da = dE/dA_(0,0) + dE/dA_(1,1)`` by the chain rule -- and likewise for
    ``b`` on ``(0, 1)``/``(1, 0)``.  Returning either partial alone would halve
    the gradient and step off the tied manifold.
    """
    return (
        grad[(0, 0)] + grad[(1, 1)],
        grad[(0, 1)] + grad[(1, 0)],
    )


def _gradient_forward_check(ctm_cfg, step: int, metric: str = "max element change"):
    """The engines' ``on_forward`` hook: #1059 site 1 for this path (#1084).

    Each engine runs its own CTM forward and records ``converged``; this
    sends it to ``check_ctm_converged``.  Under ``on_unconverged="raise"`` the
    ``CTMNotConvergedError`` leaves the optimizer: this path has no rollback
    to send it to.  ``step`` is 1-based, as on the other optimizer loops.
    ``metric`` names what the engine's ``residual`` measures: the C4v engine
    reports the change of the normalised corner singular values, the others
    the largest element-wise change of the environment.
    """
    from tenax.algorithms._ctm_convergence_policy import (
        GradientForwardInfo,
        check_ctm_converged,
    )

    def check(meta: dict) -> None:
        info = GradientForwardInfo(
            converged=bool(meta["converged"]),
            iterations=int(meta["iters"]),
            sv_diff=float(meta["residual"]),
            metric=metric,
        )
        check_ctm_converged(
            info,
            site="gradient",
            policy=ctm_cfg.on_unconverged,
            step=step,
            conv_tol=ctm_cfg.conv_tol,
            chi=ctm_cfg.chi,
        )

    return check


def _final_env_ctm_kwargs(ctm_cfg) -> dict:
    """Forward-CTM kwargs for the 2-site cell's final environment (#1322).

    That forward is the ordinary python loop, not a root-implicit engine, so
    ``forward_gauge="auto"`` resolves here as it does on the default
    implicit-AD path, to ``"bond_phase"`` -- not as the ``ctm_ad_mode`` rule
    of :func:`~tenax.algorithms.ipeps_config.resolve_forward_gauge` reads it
    for the engines, to ``"phase"``.  The loop tests convergence element by
    element, and the D=3 Heisenberg state on the 2-site cell has every
    retained singular value of every cut in an exact pair, a rotation inside
    which the per-column ``"phase"`` gauge cannot fix: measured at chi=16,
    conv_tol=1e-8, ``"phase"`` stopped on the plateau bail at sweep 43 with a
    change of 1.05, ``"bond_phase"`` converged in 57 sweeps.  An explicit
    ``forward_gauge`` is passed through unchanged.
    """
    import dataclasses

    from tenax.algorithms.ipeps_ad_policy import ctm_converge_kwargs

    return ctm_converge_kwargs(dataclasses.replace(ctm_cfg, ctm_ad_mode=None))


def _check_final_ctm(info, ctm_cfg) -> None:
    """#1059 site 4: the CTM behind the returned energy (#1084)."""
    from tenax.algorithms._ctm_convergence_policy import check_ctm_converged

    check_ctm_converged(
        info,
        site="final_energy",
        policy=ctm_cfg.on_unconverged,
        conv_tol=ctm_cfg.conv_tol,
        chi=ctm_cfg.chi,
    )


def optimize_gs_ad_root_implicit(
    hamiltonian_gate,
    A_init,
    config: iPEPSConfig,
):
    """Optimize a ground state using root-implicit gradients.

    Returns ``(A_opt, env, E_gs)``, matching ``optimize_gs_ad``.

    The returned environment is converged *separately* by the standard forward
    CTM after optimization finishes: the root-implicit entry points return
    ``(energy, grad)`` and do not surface the environment they built
    internally.  It is therefore the environment of ``A_opt``, converged with
    the ordinary machinery -- not a by-product of the last gradient step.
    """
    import optax

    from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
    from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
    from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor
    from tenax.algorithms._ipeps_optimize_shared import (
        _build_optimizer,
        _converged_outer,
        _euclidean_grads,
        _grad_l2_norm,
        _log_ad_converged,
        _normalize_params,
        _should_accept_best,
        _use_line_search,
        _warn_implicit_ad_variational_caveat,
    )
    from tenax.algorithms.ipeps_ad_policy import ctm_converge_kwargs

    validate_root_implicit_config(config)
    if getattr(config, "gs_metric_precond", False):
        # Default-on knob, so this warns rather than raising (see
        # validate_root_implicit_config).
        warnings.warn(
            "gs_metric_precond=True is not supported on the root-implicit AD "
            "path (ctm_ad_mode='root_implicit'): the metric inner product "
            "needs a per-step CTM environment, which the *_energy_and_grad "
            "entry points do not expose. Falling back to non-preconditioned "
            "optimization.",
            UserWarning,
            stacklevel=2,
        )
    if _use_line_search(config):
        # #792.  Default-on for lbfgs/cg, so this warns rather than raising --
        # refusing it would reject the path's own default configuration.
        #
        # No line search runs here: ``_build_optimizer`` returns a plain
        # ``optax.chain(scale_by_lbfgs, clip_by_global_norm, scale(-1))`` and
        # ``value_fn=`` is consumed only by ``optax.lbfgs(linesearch=...)``.
        # Passing it to that chain does nothing.
        warnings.warn(
            "gs_line_search is enabled (explicitly, or by default for "
            f"gs_optimizer={config.gs_optimizer!r}) but no line search runs on "
            "the root-implicit AD path (ctm_ad_mode='root_implicit'): the "
            "optimizer chain has no line-search transform, so gs_line_search, "
            "gs_line_search_method, gs_line_search_max_steps and gs_hz_max_iter "
            "are all no-ops. Steps are unconditional quasi-Newton steps and an "
            "energy-increasing one can be accepted. The best-so-far state is "
            "still tracked and returned. Set gs_line_search=False to silence "
            "this.",
            UserWarning,
            stacklevel=2,
        )
    variant = root_implicit_variant(config)
    cell = variant == "cell"
    symmetric = variant == "symmetric"
    c4v = variant == "c4v"

    # #894 closed the gap the old NotImplementedError described: the multisite
    # engine now differentiates the *physical* two-site energy (gate=), whose
    # RDMs span adjacent cells so the inter-cell bond gauge cancels and the
    # number is a smooth function of the sites.  The 2x2 checkerboard tie
    # a=(0,0)=(1,1), b=(0,1)=(1,0) is the bipartite square lattice -- every
    # neighbour of a is b and vice-versa under cell_neighbors(2, 2) -- so it is
    # the natural home for unit_cell='2site'.  A general Lattice (kagome,
    # honeycomb, ...) is not a rectangular periodic grid, which is the only
    # topology the cell engine's cell_neighbors expresses, so it is refused in
    # the cell branch rather than silently optimising the wrong model.
    if cell:
        _warn_implicit_ad_variational_caveat(
            config, path="2-site checkerboard root-implicit"
        )
    else:
        _warn_implicit_ad_variational_caveat(
            config,
            path="1-site symmetric root-implicit"
            if symmetric
            else "1-site C4v root-implicit"
            if c4v
            else "1-site dense root-implicit",
        )

    # Resolved before anything else touches its arguments: on the symmetric
    # variant the caller *must* supply the state, so that is a precondition on
    # the call rather than something to discover after converting a gate.
    # #1059: no root-implicit engine has fermionic signs.  The symmetric one
    # builds a graded double layer, then contracts its quadrants with the
    # sign-free contractor (finding 3); the dense ones make the gate dense.
    # Either way the optimiser would descend the hard-core-boson energy.
    # Checked here, not only in optimize_gs_ad, so direct callers are covered.
    from tenax.algorithms._ctm_graded import is_fermionic, site_tensors_of

    if is_fermionic(hamiltonian_gate) or any(
        is_fermionic(t) for t in site_tensors_of(A_init)
    ):
        raise NotImplementedError(
            f"ctm_ad_mode={config.ctm.ctm_ad_mode!r} is not supported for "
            "fermionic tensors (#1059): no root-implicit engine carries "
            "fermionic signs, so the optimiser would descend the "
            "hard-core-boson energy. Use the default (fixed-point implicit) "
            "AD path."
        )

    A_start = _initial_symmetric_tensor(A_init) if symmetric else None

    gate = (
        hamiltonian_gate.todense()
        if isinstance(hamiltonian_gate, Tensor)
        else jnp.asarray(hamiltonian_gate)
    )
    d_phys = gate.shape[0]

    ctm_cfg = config.ctm

    if cell:
        from tenax.algorithms._ctm_root_implicit_multisite import (
            cell_neighbors,
            cell_root_implicit_energy_and_grad,
        )
        from tenax.algorithms._ctm_tensor_energy import (
            compute_energy_ctm_tensor_multisite,
        )
        from tenax.core.lattice import Lattice

        if isinstance(config.unit_cell, Lattice):
            raise NotImplementedError(
                "ctm_ad_mode='root_implicit' supports the 2-site checkerboard "
                f"cell (unit_cell='2site'), not a general Lattice; got "
                f"{config.unit_cell!r}. The cell engine's neighbour map is a "
                "rectangular periodic grid (cell_neighbors), so lattices whose "
                "topology is not that grid -- kagome, honeycomb, triangular -- "
                "have no root-implicit objective here, and optimize_gs_ad has "
                "none for them either (#1004). For a Lattice that colours the "
                "square lattice, use the default (fixed-point implicit) AD path."
            )

        A0, B0 = _initial_cell_tensors(hamiltonian_gate, A_init, config, gate, d_phys)
        # The multisite engine is dense-only (#715 Phase 3) and its own
        # SymmetricTensor rejection sits behind ``.todense()`` here, so a
        # symmetric ``(A, B)`` would be silently densified to full D^4 d arrays,
        # discarding the block sparsity the caller asked for. Refuse it at the
        # boundary, exactly as the 1x1 dense branch refuses a SymmetricTensor.
        for t in (A0, B0):
            if not isinstance(t, DenseTensor):
                raise TypeError(
                    "ctm_ad_mode='root_implicit' with a multisite unit cell is "
                    "dense-only: there is no block-sparse multisite engine, so a "
                    f"{type(t).__name__} (A, B) pair would be densified to full "
                    "D^4 d arrays and lose its charge structure. Pass dense "
                    "tensors, or use unit_cell='1x1' with "
                    "ctm_ad_mode='root_implicit_symmetric' for a symmetric state."
                )
        A0 = A0 * (1.0 / (A0.norm() + 1e-10))
        B0 = B0 * (1.0 / (B0.norm() + 1e-10))
        indices_A = A0.indices
        indices_B = B0.indices
        _NBRS = cell_neighbors(2, 2)

        def _fan(params):
            return _fan_checkerboard(params, indices_A, indices_B)

        def _energy_and_grad(params, on_forward=None):
            energy, grad = cell_root_implicit_energy_and_grad(
                _fan(params),
                gate=gate,
                chi=ctm_cfg.chi,
                nrows=2,
                ncols=2,
                max_iter=ctm_cfg.max_iter,
                conv_tol=ctm_cfg.conv_tol,
                min_iter=ctm_cfg.min_iter,
                on_forward=on_forward,
            )
            return energy, _tie_checkerboard_grad(grad)

        def _final_env(params):
            A_by_cell = _fan(params)
            envs, info = python_loop_ctm_converge(
                A_by_cell, _NBRS, **_final_env_ctm_kwargs(ctm_cfg)
            )
            _check_final_ctm(info, ctm_cfg)
            E = float(
                jnp.real(
                    compute_energy_ctm_tensor_multisite(A_by_cell, envs, _NBRS, gate)
                )
            )
            # Return the two distinct sublattice tensors and their environments,
            # matching _optimize_gs_ad_2site's ((A, B), (env_A, env_B), E) shape.
            return (
                (A_by_cell[(0, 0)], A_by_cell[(0, 1)]),
                (envs[(0, 0)], envs[(0, 1)]),
                E,
            )

        params = (A0.todense(), B0.todense())
    else:
        if symmetric:
            from tenax.algorithms._ctm_root_implicit_symmetric import (
                sym_root_implicit_energy_and_grad,
            )

            A = A_start
            indices = A.indices

            def _tensor_of(params):
                # The parameter *is* the tensor here.  ``SymmetricTensor`` is a
                # single-leaf pytree whose leaf is the packed block buffer, and
                # its L2 norm is the Frobenius norm, so optax's
                # ``clip_by_global_norm`` and ``_normalize_params`` already mean
                # the right thing on it.  Flattening to a dense array instead --
                # what the dense branch does -- would discard the block
                # structure, which is the entire point of Phase 3.
                return params

            def _energy_and_grad(params, on_forward=None):
                # Three values, always: this engine has no ``return_diagnostics``
                # flag.  ``collect_backward_jaxpr=False`` skips six
                # ``jax.make_jaxpr`` traces of ~40k-equation programs, which are
                # what the tests assert on and pure overhead per optimizer step.
                energy, grad, _diag = sym_root_implicit_energy_and_grad(
                    params,
                    gate,
                    chi=ctm_cfg.chi,
                    max_iter=ctm_cfg.max_iter,
                    conv_tol=ctm_cfg.conv_tol,
                    min_iter=ctm_cfg.min_iter,
                    collect_backward_jaxpr=False,
                    on_forward=on_forward,
                )
                return energy, grad
        elif c4v:
            from tenax.algorithms._ctm_c4v_root_implicit import (
                c4v_root_implicit_energy_and_grad,
            )
            from tenax.algorithms.ipeps import (
                build_c4v_basis,
                c4v_coeffs_from_tensor,
                c4v_tensor_from_coeffs,
            )

            A = _initial_tensor(hamiltonian_gate, A_init, config, gate, d_phys)
            if not isinstance(A, DenseTensor):
                raise TypeError(
                    "ctm_ad_mode='root_implicit' with gs_c4v=True is "
                    "dense-only: the C4v engine has no block-sparse form. "
                    f"Got {type(A).__name__}."
                )
            indices = A.indices
            c4v_shape = tuple(A.todense().shape)
            c4v_basis = jnp.array(build_c4v_basis(c4v_shape[0], c4v_shape[-1]))

            # The parameters are the coefficients in the orthonormal C4v
            # basis, as on the default gs_c4v path, so no update can leave the
            # symmetric subspace.  The basis is orthonormal, so the gradient
            # in the coefficients is the engine's dE/dA projected on it.
            def _tensor_of(params):
                return DenseTensor(
                    c4v_tensor_from_coeffs(params, c4v_basis, c4v_shape), indices
                )

            def _energy_and_grad(params, on_forward=None):
                energy, grad_A = c4v_root_implicit_energy_and_grad(
                    _tensor_of(params),
                    gate,
                    chi=ctm_cfg.chi,
                    max_iter=ctm_cfg.max_iter,
                    conv_tol=ctm_cfg.conv_tol,
                    min_iter=ctm_cfg.min_iter,
                    on_forward=on_forward,
                )
                return energy, c4v_coeffs_from_tensor(grad_A, c4v_basis)
        else:
            from tenax.algorithms._ctm_root_implicit_asym import (
                asym_root_implicit_energy_and_grad,
            )

            A = _initial_tensor(hamiltonian_gate, A_init, config, gate, d_phys)
            if not isinstance(A, DenseTensor):
                raise TypeError(
                    "ctm_ad_mode='root_implicit' is dense-only; for a "
                    "SymmetricTensor state use ctm_ad_mode="
                    f"'root_implicit_symmetric' (#715 Phase 3). Got "
                    f"{type(A).__name__}."
                )
            indices = A.indices

            def _tensor_of(params):
                return DenseTensor(params, indices)

            def _energy_and_grad(params, on_forward=None):
                return asym_root_implicit_energy_and_grad(
                    _tensor_of(params),
                    gate,
                    chi=ctm_cfg.chi,
                    max_iter=ctm_cfg.max_iter,
                    conv_tol=ctm_cfg.conv_tol,
                    min_iter=ctm_cfg.min_iter,
                    rel_floor=ctm_cfg.rel_floor,
                    on_forward=on_forward,
                )

        A = A * (1.0 / (A.norm() + 1e-10))

        def _final_env(params):
            """Converge the reported environment with the ordinary forward CTM.

            On the symmetric variant this is not merely a re-convergence, it is
            a *different truncation*: the engine takes per-sector SVDs and
            orders the renormalised bond by charge, while the forward CTM takes
            one global SVD and orders by singular value.  At finite chi those
            keep different directions, so the energy reported here does not
            equal the last energy the loop descended -- measured 4.7e-04 apart
            at D=2, chi=4.  Both are legitimate variational energies of
            ``A_opt``; this one is the ordinary machinery's, which is what a
            caller comparing against the rest of the library needs.
            """
            A_t = _tensor_of(params)
            envs, info = python_loop_ctm_converge(
                {(0, 0): A_t}, SINGLE_SITE_NEIGHBORS, **ctm_converge_kwargs(ctm_cfg)
            )
            _check_final_ctm(info, ctm_cfg)
            env = envs[(0, 0)]
            E = float(compute_energy_ctm_tensor(A_t, env, gate, d_phys))
            return A_t, env, E

        if c4v:
            params = c4v_coeffs_from_tensor(A.todense(), c4v_basis)
            params = params / (jnp.linalg.norm(params) + 1e-10)
        else:
            params = A if symmetric else A.todense()

    # #792: return_history was accepted and dropped, so callers of the
    # documented 1x1 history API got a 3-tuple and lost the trajectory.  The
    # loop already computes every field; this only records them.  Same dict
    # shape as the 1-site tensor path in ipeps_optimize.
    history_energies: list[float] = []
    history_step_times: list[float] = []
    jit_compile_time = 0.0
    first_step = True

    def _with_history(A_t, env, E, *, converged, stop_reason):
        if not config.return_history:
            return A_t, env, E
        return (
            A_t,
            env,
            E,
            {
                "energies": history_energies,
                "step_times": history_step_times,
                "jit_compile_time": jit_compile_time,
                "num_steps": len(history_energies),
                "converged": converged,
                "stop_reason": stop_reason,
            },
        )

    if config.gs_num_steps == 0:
        A_t, env, E = _final_env(params)
        return _with_history(A_t, env, E, converged=False, stop_reason="max_steps")

    optimizer = _build_optimizer(config)
    use_cg = optimizer is None
    opt_state = None if optimizer is None else optimizer.init(params)
    best_energy = float("inf")
    best_params = params
    prev_energy = float("inf")
    nonfinite_grad_steps = 0
    fully_masked_steps = 0
    steps_run = 0

    converged_flag = False
    stop_reason = "max_steps"  # each exit sets its own (#1220)
    # A simple-update start is never accepted on its first evaluation (#1075);
    # this engine builds its own SU state, so the provenance is decided here.
    # No stall recovery on this path: skip-and-continue.
    from tenax.algorithms._ipeps_optimize_shared import _su_start_guard_armed

    _su_guard = _su_start_guard_armed(A_init is None and config.su_init, 0)
    for step in range(config.gs_num_steps):
        steps_run = step + 1
        _step_t0 = _time.perf_counter()
        energy_val, grads = _energy_and_grad(
            params,
            on_forward=_gradient_forward_check(
                ctm_cfg,
                step + 1,
                metric="corner singular-value change" if c4v else "max element change",
            ),
        )
        # Through the pytree, not through the array.  The dense gradient is a
        # raw ``jax.Array``; the symmetric one is a ``SymmetricTensor``, and
        # ``jnp.isfinite`` on that raises.  Both are single-leaf pytrees, so
        # one traversal covers them and neither needs a special case below.
        grad_leaves = jax.tree.leaves(grads)
        n_nonfinite = sum(int(jnp.sum(~jnp.isfinite(leaf))) for leaf in grad_leaves)
        n_entries = sum(int(leaf.size) for leaf in grad_leaves)
        if n_nonfinite:
            nonfinite_grad_steps += 1
            # Masking every entry really is a no-op; masking *some* of them is
            # not, and must not be reported as one.  The surviving components
            # still drive a full optimizer update -- and they came out of the
            # same solve that produced the non-finite ones, so that step moves
            # the state along a direction already known to be contaminated.
            # That is a worse situation than a stalled step, not a milder one.
            if n_nonfinite == n_entries:
                fully_masked_steps += 1
                detail = (
                    "every entry was non-finite, so the step is a no-op and "
                    "apparent convergence here is not convergence"
                )
            else:
                detail = (
                    f"the remaining {n_entries - n_nonfinite} finite entries "
                    "still drive a full update, so this step is NOT a no-op -- "
                    "it moves the state along a gradient already known to be "
                    "contaminated"
                )
            warnings.warn(
                f"ctm_ad_mode='root_implicit': step {step} produced "
                f"{n_nonfinite} of {n_entries} non-finite gradient entries, "
                f"masked to zero so the best-so-far state survives; {detail}. "
                "Check usable_rank -- this is the #772 failure shape.",
                RuntimeWarning,
                stacklevel=2,
            )
        grads = jax.tree.map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
        # The engine returns a raw JAX cotangent; every consumer below (the
        # plain gradient-descent step, both Optax branches, _grad_l2_norm) is
        # Euclidean, so the same conversion every other optimizer loop applies
        # after value_and_grad is required here too (#957 — this loop was the
        # missed production site).
        grads = _euclidean_grads(grads)
        E = float(jnp.real(energy_val))
        if config.return_history:
            _step_dt = float(_time.perf_counter() - _step_t0)
            if first_step:
                # The first evaluation is compile-dominated even though this
                # path has no top-level ``jax.jit``: the root solve and its
                # adjoint are jitted internally, so step 0 pays their lazy
                # compilation.  Charging it to ``step_times`` would hand the
                # two-point compile/steady-state fit a cold sample as if it
                # were warm.  Diverting it here is also what keeps
                # ``len(step_times) == max(num_steps - 1, 0)`` -- the shape
                # invariant asserted for the other AD paths in
                # ``tests/test_ipeps_ad_history.py``.
                jit_compile_time = _step_dt
                first_step = False
            else:
                history_step_times.append(_step_dt)
            history_energies.append(E)

        if _should_accept_best(
            current_best=best_energy,
            candidate=E,
            floor=getattr(config, "gs_energy_floor", None),
        ):
            best_energy = E
            best_params = params

        if config.gs_verbose:
            print(
                f"[iPEPS-AD:root_implicit] step {step + 1}/{config.gs_num_steps} "
                f"E={E:.12f}",
                flush=True,
            )

        delta_energy = abs(E - prev_energy)
        prev_energy = E
        grad_norm_val = (
            _grad_l2_norm(grads)
            if config.gs_conv_criterion in ("grad_norm", "both")
            else None
        )
        _skip_conv, _su_guard = _su_guard, False
        if n_nonfinite:
            # #812.  Masking a non-finite gradient to zero is what keeps the
            # run alive, and it is also what makes the run look converged --
            # the rescue and the false signal are the same operation.  It
            # deflates *both* criteria:
            #
            #   grad_norm: a fully masked gradient has L2 norm exactly 0.0,
            #              which is below any tolerance.  Fires here.
            #   dE:        a fully masked step is a no-op, so the *next* step
            #              re-evaluates identical params and sees
            #              delta_energy == 0.0.  Fires one step later, on a
            #              step whose own gradient is perfectly finite.
            #
            # So skipping the test on this step is not enough; ``prev_energy``
            # has to be reset as well, or the manufactured zero ends the run
            # anyway.  ``ipeps_optimize`` already does exactly this after a
            # grad-spike rollback, for the same "re-evaluates the same state
            # and sees dE == 0" reason.
            prev_energy = float("inf")
        elif not _skip_conv and _converged_outer(config, delta_energy, grad_norm_val):
            if config.gs_verbose:
                _log_ad_converged(
                    "root_implicit",
                    step,
                    delta_energy,
                    config.gs_conv_tol,
                    grad_norm=grad_norm_val,
                    grad_norm_tol=config.gs_grad_norm_tol,
                    criterion=config.gs_conv_criterion,
                )
            # Run-wide, not just this step (#792): the end-of-run warning below
            # already declares the *whole* run "not ... a converged
            # optimization" once any step was contaminated, so reporting
            # converged=True here would contradict it.
            converged_flag = nonfinite_grad_steps == 0
            stop_reason = "converged"  # even when converged_flag is False (#792)
            break

        if use_cg:
            params = _normalize_params(params - config.gs_learning_rate * grads)
        else:
            assert optimizer is not None
            if config.gs_optimizer.lower() == "lbfgs":
                # optax's L-BFGS line search re-evaluates the objective, which
                # on this path means a full root-implicit solve per probe.
                # Pass only the value function, never value_and_grad.
                updates, opt_state = optimizer.update(
                    grads,
                    opt_state,
                    params,
                    value=energy_val,
                    grad=grads,
                    value_fn=lambda p: _energy_and_grad(p)[0],
                )
            else:
                updates, opt_state = optimizer.update(grads, opt_state, params)
            params = _normalize_params(optax.apply_updates(params, updates))

    if nonfinite_grad_steps:
        partly_masked = nonfinite_grad_steps - fully_masked_steps
        warnings.warn(
            f"ctm_ad_mode='root_implicit': {nonfinite_grad_steps} of "
            f"{steps_run} optimizer steps had a non-finite gradient "
            f"({fully_masked_steps} fully masked, so genuinely no-ops; "
            f"{partly_masked} only partly masked, which still stepped -- on a "
            "gradient known to be contaminated). The reported energy is from "
            "the best state actually reached, not from a converged "
            "optimization.",
            RuntimeWarning,
            stacklevel=2,
        )

    A_opt, env, E = _final_env(best_params)
    return _with_history(
        A_opt, env, E, converged=converged_flag, stop_reason=stop_reason
    )
