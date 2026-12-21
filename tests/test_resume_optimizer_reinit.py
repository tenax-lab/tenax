"""A resume that changes the optimizer rebuilds its state from the restored params.

``optimize_gs_ad`` with ``gs_resume=True`` and a changed ``gs_optimizer`` or
``gs_metric_precond`` drops the saved optimizer history.  The 2-site and 1x1
loops kept the state built before the resume, from the start tensors.  With
``A_init=None`` those are random dense tensors; when the saved params have
another pytree structure, the first ``optimizer.update`` failed.  The
multisite loop has the same fix in #1267.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax import DenseTensor, FlowDirection, TensorIndex
from tenax.algorithms._checkpoint import load_checkpoint
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig
from tenax.algorithms.ipeps_optimize import optimize_gs_ad
from tenax.core.symmetry import U1Symmetry


def _heisenberg_gate():
    sx = 0.5 * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    sy = 0.5 * jnp.array([[0.0, -1j], [1j, 0.0]])
    sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    return (
        jnp.einsum("ij,kl->ikjl", sx, sx)
        + jnp.einsum("ij,kl->ikjl", sy, sy)
        + jnp.einsum("ij,kl->ikjl", sz, sz)
    ).real


def _charged_dense_site(i):
    """A dense site tensor whose legs carry non-trivial U(1) charges.

    The dense contraction ignores the charges, but they are pytree
    metadata, so this tensor's structure differs from the random start
    tensor that ``optimize_gs_ad`` builds when ``A_init`` is ``None``.
    """
    data = jax.random.normal(jax.random.PRNGKey(7 + i), (2, 2, 2, 2, 2))
    spec = (
        ("u", FlowDirection.OUT),
        ("d", FlowDirection.IN),
        ("l", FlowDirection.OUT),
        ("r", FlowDirection.IN),
        ("phys", FlowDirection.IN),
    )
    sym = U1Symmetry()
    idx = tuple(
        TensorIndex.from_charges(sym, np.arange(n, dtype=np.int32), f, label=lab)
        for n, (lab, f) in zip(data.shape, spec)
    )
    return DenseTensor(data, idx)


def _cfg(ckpt, unit_cell, *, steps, resume=False, optimizer):
    return iPEPSConfig(
        unit_cell=unit_cell,
        max_bond_dim=2,
        ctm=CTMConfig(chi=4),
        gs_num_steps=steps,
        gs_checkpoint_path=ckpt,
        gs_checkpoint_every=1,
        gs_resume=resume,
        su_init=False,
        gs_conv_criterion="grad_norm",
        gs_grad_norm_tol=1e-12,
        gs_optimizer=optimizer,
    )


@pytest.mark.parametrize("unit_cell", ["2site", "1x1"])
def test_optimizer_change_on_resume_reinitialises_from_restored_params(
    tmp_path, unit_cell
):
    ckpt = str(tmp_path)
    g = _heisenberg_gate()
    A = (
        _charged_dense_site(0)
        if unit_cell == "1x1"
        else (_charged_dense_site(0), _charged_dense_site(1))
    )
    optimize_gs_ad(g, A, _cfg(ckpt, unit_cell, steps=1, optimizer="lbfgs"))
    with pytest.warns(UserWarning, match="discarding saved optimizer history"):
        out = optimize_gs_ad(
            g, None, _cfg(ckpt, unit_cell, steps=3, resume=True, optimizer="adam")
        )
    assert np.isfinite(out[-1])
    assert load_checkpoint(ckpt)["step"] == 2


@pytest.mark.parametrize("unit_cell", ["2site", "1x1"])
def test_same_optimizer_resume_keeps_the_saved_state(tmp_path, unit_cell):
    """Control: with the same optimizer the saved state is restored as before."""
    ckpt = str(tmp_path)
    g = _heisenberg_gate()
    A = (
        _charged_dense_site(0)
        if unit_cell == "1x1"
        else (_charged_dense_site(0), _charged_dense_site(1))
    )
    optimize_gs_ad(g, A, _cfg(ckpt, unit_cell, steps=1, optimizer="adam"))
    out = optimize_gs_ad(
        g, None, _cfg(ckpt, unit_cell, steps=3, resume=True, optimizer="adam")
    )
    assert np.isfinite(out[-1])
    assert load_checkpoint(ckpt)["step"] == 2
