"""#1084: ``ctm_ad_mode="root_implicit"`` checks its CTM forwards.

Each root-implicit engine (dense 1x1, dense C4v 1x1, dense 2-site cell,
symmetric 1x1) runs
its own CTM forward and records ``converged``; the optimizer read none of it,
and the final energy's ordinary CTM dropped its ``CTMConvergeInfo`` too.  Now:

* the gradient forward goes to ``check_ctm_converged(site="gradient")``
  through the engines' ``on_forward`` hook, called right after the forward
  and so before the root-residual gate;
* the final CTM goes to ``check_ctm_converged(site="final_energy")``.

``on_unconverged="raise"`` stops the run: this path has no rollback to send
the error to.  The optimizer tests stub the engines (the loop's contract, not
the physics); the engine tests run each real engine on a starved forward.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_convergence_policy import (
    CTMConvergeInfo,
    CTMNotConvergedError,
    CTMNotConvergedWarning,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import ZnSymmetry
from tenax.core.tensor import SymmetricTensor

UNCONVERGED = {"iters": 3, "residual": 2.5e-3, "converged": False}
CONVERGED = {"iters": 7, "residual": 1e-13, "converged": True}


def _gate():
    Sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    Sp = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    Sm = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    h = jnp.kron(Sz, Sz) + 0.5 * (jnp.kron(Sp, Sm) + jnp.kron(Sm, Sp))
    return h.reshape(2, 2, 2, 2)


def _sym_site(seed: int = 2) -> SymmetricTensor:
    sym = ZnSymmetry(2)

    def leg(flow, lbl):
        return TensorIndex(
            symmetry=sym,
            sectors=np.array([0, 1]),
            multiplicities=np.array([1, 1]),
            flow=flow,
            label=lbl,
        )

    A = SymmetricTensor.random_normal_np(
        (
            leg(FlowDirection.IN, "u"),
            leg(FlowDirection.OUT, "d"),
            leg(FlowDirection.IN, "l"),
            leg(FlowDirection.OUT, "r"),
            leg(FlowDirection.OUT, "phys"),
        ),
        np.random.RandomState(seed),
    )
    return A * (1.0 / (A.norm() + 1e-12))


def _dense_site(seed: int = 0):
    return jnp.asarray(np.random.RandomState(seed).standard_normal((2, 2, 2, 2, 2)))


def _cfg(variant, *, steps=2, policy="raise", **ctm_kw):
    mode = "root_implicit_symmetric" if variant == "sym" else "root_implicit"
    base = dict(chi=4, max_iter=30, conv_tol=1e-9, ctm_ad_mode=mode)
    base.update(ctm_kw)
    return iPEPSConfig(
        max_bond_dim=2,
        unit_cell="2site" if variant == "cell" else "1x1",
        gs_c4v=variant == "c4v",
        su_init=False,
        gs_num_steps=steps,
        gs_optimizer="adam",
        gs_learning_rate=1e-2,
        gs_line_search=False,
        gs_metric_precond=False,
        ctm=CTMConfig(on_unconverged=policy, **base),
    )


def _a_init(variant):
    if variant == "sym":
        return _sym_site()
    if variant == "cell":
        return (_dense_site(0), _dense_site(1))
    return _dense_site(0)


class _Engine:
    """A stub engine: reports ``meta`` through ``on_forward``, then returns."""

    def __init__(self, variant, meta):
        self.variant, self.meta, self.hooked = variant, meta, []

    def __call__(self, A, *args, on_forward=None, **kw):
        self.hooked.append(on_forward is not None)
        if on_forward is not None:
            on_forward(dict(self.meta))
        if self.variant == "sym":
            return jnp.asarray(-0.4), A * 0.0, {}
        if self.variant == "cell":
            return jnp.asarray(-0.4), {
                rc: jnp.zeros_like(t.todense()) for rc, t in A.items()
            }
        return jnp.asarray(-0.4), jnp.zeros_like(A.todense())


_ENGINE_ATTR = {
    "asym": ("_ctm_root_implicit_asym", "asym_root_implicit_energy_and_grad"),
    "cell": ("_ctm_root_implicit_multisite", "cell_root_implicit_energy_and_grad"),
    "sym": ("_ctm_root_implicit_symmetric", "sym_root_implicit_energy_and_grad"),
    "c4v": ("_ctm_c4v_root_implicit", "c4v_root_implicit_energy_and_grad"),
}

VARIANTS = ["asym", "cell", "sym", "c4v"]


@pytest.fixture
def run(monkeypatch):
    """Run the optimizer with a stub engine and a stubbed final CTM.

    ``final_info`` is what the stubbed final CTM reports.
    """
    import importlib

    import tenax.algorithms._ctm_python_loop as loop_mod
    import tenax.algorithms._ctm_tensor_energy as energy_mod
    from tenax.algorithms.ipeps_optimize_root_implicit import (
        optimize_gs_ad_root_implicit,
    )

    def _run(variant, meta, *, final_converged=True, **cfg_kw):
        mod_name, attr = _ENGINE_ATTR[variant]
        engine = _Engine(variant, meta)
        monkeypatch.setattr(
            importlib.import_module(f"tenax.algorithms.{mod_name}"), attr, engine
        )
        info = CTMConvergeInfo(
            converged=final_converged, iterations=5, sv_diff=1e-3, best_iteration=5
        )
        cells = [(0, 0), (0, 1), (1, 0), (1, 1)] if variant == "cell" else [(0, 0)]
        monkeypatch.setattr(
            loop_mod,
            "python_loop_ctm_converge",
            lambda sites, nb, **kw: ({rc: None for rc in cells}, info),
        )
        monkeypatch.setattr(
            energy_mod, "compute_energy_ctm_tensor", lambda *a, **k: jnp.asarray(-0.5)
        )
        monkeypatch.setattr(
            energy_mod,
            "compute_energy_ctm_tensor_multisite",
            lambda *a, **k: jnp.asarray(-0.5),
        )
        out = optimize_gs_ad_root_implicit(
            _gate(), _a_init(variant), _cfg(variant, **cfg_kw)
        )
        return out, engine

    return _run


# ------------------------------------------------------------------ #
# Site "gradient": the engine's own forward                            #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("variant", VARIANTS)
def test_an_unconverged_gradient_forward_stops_the_run(run, variant):
    with pytest.raises(CTMNotConvergedError) as exc:
        run(variant, UNCONVERGED)
    err = exc.value
    assert err.site == "gradient"
    assert err.step == 1  # 1-based, as on the other optimizer loops
    msg = str(err)
    # The message names what the engine measured: the largest element-wise
    # change, except the C4v engine, which compares corner singular values.
    metric = (
        "corner singular-value change" if variant == "c4v" else "max element change"
    )
    assert f"{metric} 0.0025" in msg, msg
    assert "sv_diff" not in msg, msg


@pytest.mark.parametrize("variant", VARIANTS)
def test_warn_reports_the_unconverged_forward_and_continues(run, variant):
    with pytest.warns(CTMNotConvergedWarning, match="site=gradient, step 1"):
        out, engine = run(variant, UNCONVERGED, policy="warn")
    assert len(out) == 3
    assert engine.hooked and all(engine.hooked)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_converged_forward_passes_silently(run, variant):
    with warnings.catch_warnings():
        warnings.simplefilter("error", CTMNotConvergedWarning)
        out, engine = run(variant, CONVERGED, steps=3)
    assert len(engine.hooked) >= 1 and all(engine.hooked)


# ------------------------------------------------------------------ #
# Site "final_energy": the ordinary CTM behind the returned energy     #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("steps", [0, 1])
def test_an_unconverged_final_ctm_stops_the_run(run, variant, steps):
    with pytest.raises(CTMNotConvergedError) as exc:
        run(variant, CONVERGED, steps=steps, final_converged=False)
    assert exc.value.site == "final_energy"
    assert "sv_diff" in str(exc.value)  # the ordinary CTM's own metric


@pytest.mark.parametrize("variant", VARIANTS)
def test_warn_reports_an_unconverged_final_ctm(run, variant):
    with pytest.warns(CTMNotConvergedWarning, match="site=final_energy"):
        out, _ = run(variant, CONVERGED, steps=1, policy="warn", final_converged=False)
    assert len(out) == 3


# ------------------------------------------------------------------ #
# The real engines: the hook sees the forward before the root gate     #
# ------------------------------------------------------------------ #


class _Seen(Exception):
    pass


def _record(seen):
    def hook(meta):
        seen.append(meta)
        raise _Seen

    return hook


def _starved(fn, *args, **kw):
    from tenax.algorithms._ad_primitives import RootResidualError

    starve = dict(max_iter=2, min_iter=1, conv_tol=1e-14, root_residual_warn=1e-300)
    # The gate fires on this input: without a hook, RootResidualError.
    with pytest.raises(RootResidualError):
        fn(*args, **starve, **kw)
    # With one, the hook runs first and sees the unconverged forward.
    seen = []
    with pytest.raises(_Seen):
        fn(*args, **starve, on_forward=_record(seen), **kw)
    assert len(seen) == 1
    assert seen[0]["converged"] is False
    assert seen[0]["iters"] == 2
    assert np.isfinite(seen[0]["residual"]) and seen[0]["residual"] > 1e-14


def test_asym_engine_reports_its_forward_first():
    from tenax.algorithms._ctm_root_implicit_asym import (
        asym_root_implicit_energy_and_grad,
    )
    from tenax.algorithms.ipeps_optimize_root_implicit import _initial_tensor

    cfg = _cfg("asym")
    A = _initial_tensor(_gate(), _dense_site(0), cfg, _gate(), 2)
    _starved(asym_root_implicit_energy_and_grad, A, _gate(), chi=4)


def test_cell_engine_reports_its_forward_first():
    from tenax.algorithms._ctm_root_implicit_multisite import (
        cell_root_implicit_energy_and_grad,
    )
    from tenax.algorithms.ipeps_optimize_root_implicit import (
        _fan_checkerboard,
        _initial_cell_tensors,
    )

    cfg = _cfg("cell")
    A0, B0 = _initial_cell_tensors(_gate(), _a_init("cell"), cfg, _gate(), 2)
    cell = _fan_checkerboard((A0.todense(), B0.todense()), A0.indices, B0.indices)
    _starved(
        cell_root_implicit_energy_and_grad, cell, gate=_gate(), chi=4, nrows=2, ncols=2
    )


def test_sym_engine_reports_its_forward_first():
    from tenax.algorithms._ctm_root_implicit_symmetric import (
        sym_root_implicit_energy_and_grad,
    )

    _starved(
        sym_root_implicit_energy_and_grad,
        _sym_site(),
        _gate(),
        chi=4,
        collect_backward_jaxpr=False,
    )


def test_c4v_engine_reports_its_forward_first():
    from tenax.algorithms._ctm_c4v_root_implicit import (
        c4v_root_implicit_energy_and_grad,
    )
    from tenax.algorithms.ipeps import (
        build_c4v_basis,
        c4v_coeffs_from_tensor,
        c4v_tensor_from_coeffs,
    )
    from tenax.algorithms.ipeps_optimize_root_implicit import _initial_tensor

    A = _initial_tensor(_gate(), _dense_site(0), _cfg("c4v"), _gate(), 2)
    basis = jnp.array(build_c4v_basis(2, 2))
    data = c4v_tensor_from_coeffs(
        c4v_coeffs_from_tensor(A.todense(), basis), basis, (2, 2, 2, 2, 2)
    )
    A = type(A)(data / jnp.linalg.norm(data), A.indices)
    _starved(c4v_root_implicit_energy_and_grad, A, _gate(), chi=4)


def test_the_hook_is_optional():
    """Direct callers that pass no hook keep the old behaviour."""
    import inspect

    from tenax.algorithms._ctm_c4v_root_implicit import (
        c4v_root_implicit_energy_and_grad,
    )
    from tenax.algorithms._ctm_root_implicit_asym import (
        asym_root_implicit_energy_and_grad,
    )
    from tenax.algorithms._ctm_root_implicit_multisite import (
        cell_root_implicit_energy_and_grad,
    )
    from tenax.algorithms._ctm_root_implicit_symmetric import (
        sym_root_implicit_energy_and_grad,
    )

    for fn in (
        c4v_root_implicit_energy_and_grad,
        asym_root_implicit_energy_and_grad,
        cell_root_implicit_energy_and_grad,
        sym_root_implicit_energy_and_grad,
    ):
        assert inspect.signature(fn).parameters["on_forward"].default is None
