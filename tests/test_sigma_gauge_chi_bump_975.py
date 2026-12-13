"""The sigma gauge across an in-CTM chi bump (#975).

The sigma gauge aligns each new environment to the previous one,
``sigma = Q_new @ Q_old^H``.  After a bump the previous environment has the
old chi, so there is nothing to align to: the post-bump call raised a
``dot_general`` shape error.  Across a chi change the alignment now resets
(the env is returned unaligned), as ``"bond_phase"`` already falls back on a
chi-inventory change; sweeps at a fixed chi still align.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from tenax.algorithms._ctm_energy_ad import (
    _sigma_gauge_fix_env,
    _sigma_gauged_ctm_converge,
    ctm_energy_implicit,
)
from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
from tenax.algorithms._ctm_tensor_convergence import SINGLE_SITE_NEIGHBORS
from tenax.algorithms.ipeps import _wrap_as_dense_tensor, heisenberg_gate

jax.config.update("jax_enable_x64", True)

_FIELDS = ("C1", "C2", "C3", "C4", "T1", "T2", "T3", "T4")


def _site():
    a = np.random.default_rng(0).normal(size=(2, 2, 2, 2, 2))
    return _wrap_as_dense_tensor(jnp.asarray(a))


# chi 2 -> 4 at the first sweep (threshold 1e-12), then fixed-chi sweeps.
_BUMP = dict(
    ctmrg_heuristic_increase_chi=True,
    ctmrg_heuristic_increase_chi_threshold=1e-12,
    ctmrg_heuristic_increase_chi_step_size=2,
    chi_max=4,
)


def test_sigma_energy_survives_a_chi_bump():
    energy = ctm_energy_implicit(
        {(0, 0): _site()},
        SINGLE_SITE_NEIGHBORS,
        heisenberg_gate(),
        chi=2,
        max_iter=6,
        min_iter=6,
        qr_warmup_steps=0,
        forward_gauge="sigma",
        **_BUMP,
    )
    assert math.isfinite(float(energy))


def test_sigma_forward_keeps_the_grown_chi():
    # Four sweeps: the bump, then fixed-chi sweeps that align at chi=4.
    _envs, final_chi, _converged = _sigma_gauged_ctm_converge(
        {(0, 0): _site()},
        SINGLE_SITE_NEIGHBORS,
        chi=2,
        max_iter=4,
        conv_tol=1e-8,
        projector_method="svd",
        renormalize=True,
        projector_backward="lorentzian",
        qr_warmup_steps=0,
        env_init=None,
        forward_gauge="sigma",
        min_iter=4,
        **_BUMP,
    )
    assert final_chi == 4


def _env(chi, sweeps):
    envs, _info = python_loop_ctm_converge(
        {(0, 0): _site()},
        SINGLE_SITE_NEIGHBORS,
        chi=chi,
        max_iter=sweeps,
        min_iter=sweeps,
        conv_tol=0.0,
        qr_warmup_steps=0,
    )
    return envs[(0, 0)]


def _same(a, b):
    return all(
        np.array_equal(
            np.asarray(getattr(a, f).todense()), np.asarray(getattr(b, f).todense())
        )
        for f in _FIELDS
    )


def test_a_chi_change_returns_the_env_unaligned():
    new, old = _env(4, 3), _env(2, 3)
    assert new.T1.todense().shape != old.T1.todense().shape
    assert _same(_sigma_gauge_fix_env(new, old), new)


def test_a_fixed_chi_still_aligns():
    # Guards the shape check against swallowing every call.
    new, old = _env(4, 3), _env(4, 2)
    assert not _same(_sigma_gauge_fix_env(new, old), new)
