"""The DMRG JIT sweeps do not drop options without a word (#1297).

The jitted sweeps take only ``max_bond_dim``, ``num_sweeps`` and
``lanczos_max_iter``.  ``svd_trunc_err`` and ``lanczos_tol`` were dropped on
the JIT path, which is the default for dense tensors on CPU and for every
tensor on GPU.  Now ``accelerator="auto"`` uses the Python loop when
``svd_trunc_err`` is set, and an explicit ``"jit"`` / ``"sharded"`` warns.
The dispatch is mocked: these tests check which executor runs, not DMRG
convergence.
"""

from __future__ import annotations

import warnings

import jax
import pytest

import tenax.algorithms.dmrg as dm
from tenax.algorithms.auto_mpo import build_auto_mpo
from tenax.algorithms.dmrg import DMRGConfig, _resolve_jit_dispatch, dmrg
from tenax.core.mps import FiniteMPS

_ON_CPU = pytest.mark.skipif(
    jax.devices()[0].platform != "cpu",
    reason="'auto' picks the JIT sweep for symmetric tensors too off CPU",
)


class _JitRan(Exception):
    pass


def _spy_executors(monkeypatch):
    def _boom(**_kw):
        raise _JitRan

    monkeypatch.setattr(dm, "_run_dense_jit_executor", _boom)
    monkeypatch.setattr(dm, "_run_symmetric_jit_executor", _boom)
    monkeypatch.setattr(dm, "_run_sharded_dense_executor", _boom)


def _run(cfg):
    L = 6
    terms = []
    for i in range(L - 1):
        terms += [
            (1.0, "Sz", i, "Sz", i + 1),
            (0.5, "Sp", i, "Sm", i + 1),
            (0.5, "Sm", i, "Sp", i + 1),
        ]
    mps = FiniteMPS.random(L, d=2, chi=4, key=jax.random.PRNGKey(0))
    return dmrg(build_auto_mpo(terms, L), mps, cfg)


@_ON_CPU
def test_auto_with_svd_trunc_err_uses_the_python_loop(monkeypatch):
    _spy_executors(monkeypatch)
    r = _run(DMRGConfig(max_bond_dim=8, num_sweeps=2, svd_trunc_err=1e-2))
    assert len(r.energies_per_sweep) >= 1


@_ON_CPU
def test_auto_without_options_still_uses_the_jit_sweep(monkeypatch):
    _spy_executors(monkeypatch)
    with pytest.raises(_JitRan):
        _run(DMRGConfig(max_bond_dim=8, num_sweeps=2))


@_ON_CPU
def test_auto_with_lanczos_tol_still_uses_the_jit_sweep(monkeypatch):
    """A fixed lanczos_max_iter is no less accurate than an early stop."""
    _spy_executors(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(_JitRan):
            _run(DMRGConfig(max_bond_dim=8, num_sweeps=2, lanczos_tol=1e-6))


def test_auto_on_gpu_with_svd_trunc_err_uses_the_python_loop(monkeypatch):
    """On GPU, 'auto' jits symmetric tensors too; svd_trunc_err must reroute."""
    gpu = [type("Device", (), {"platform": "gpu"})()]
    monkeypatch.setattr(dm.jax, "devices", lambda *a, **k: gpu)
    assert _resolve_jit_dispatch(DMRGConfig(), use_symmetric=True) is True
    cfg = DMRGConfig(svd_trunc_err=1e-3)
    assert _resolve_jit_dispatch(cfg, use_symmetric=True) is False
    assert _resolve_jit_dispatch(cfg, use_symmetric=False) is False


@pytest.mark.parametrize(
    "kwargs, named",
    [
        ({"svd_trunc_err": 1e-3}, "svd_trunc_err=0.001"),
        ({"lanczos_tol": 1e-6}, "lanczos_tol=1e-06"),
    ],
)
@pytest.mark.parametrize("accelerator", ["jit", "sharded"])
def test_explicit_jit_warns_about_an_ignored_option(accelerator, kwargs, named):
    cfg = DMRGConfig(accelerator=accelerator, **kwargs)
    with pytest.warns(UserWarning, match=f"does not read {named}"):
        _resolve_jit_dispatch(cfg, use_symmetric=False)


def test_explicit_jit_names_both_options():
    cfg = DMRGConfig(accelerator="jit", svd_trunc_err=1e-3, lanczos_tol=1e-6)
    with pytest.warns(UserWarning, match="svd_trunc_err=0.001, lanczos_tol=1e-06"):
        _resolve_jit_dispatch(cfg, use_symmetric=False)


@pytest.mark.parametrize(
    "cfg, use_symmetric",
    [
        (DMRGConfig(accelerator="jit"), False),
        (DMRGConfig(accelerator="sharded", svd_trunc_err=1e-3), True),
        (DMRGConfig(accelerator="jit", two_site=False, svd_trunc_err=1e-3), False),
        (DMRGConfig(accelerator="off", svd_trunc_err=1e-3), False),
    ],
    ids=["jit-defaults", "sharded-symmetric", "jit-1site", "off"],
)
def test_no_warning_where_nothing_is_ignored(cfg, use_symmetric):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _resolve_jit_dispatch(cfg, use_symmetric=use_symmetric)
