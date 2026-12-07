"""A resume across a ``gs_recipe`` change is refused (#794).

The recipe decides which CTM fixed point the saved parameters were optimized
against.  Resuming a finished ``"1x1"`` run under ``"2x2"`` restored the old
parameters, ran zero steps and returned them as a ``"2x2"`` result, with only a
warning that every first resume also printed (``gs_resume`` always differs).
"""

from __future__ import annotations

import os
import pickle
import warnings

import jax.numpy as jnp
import pytest

from tenax.algorithms._checkpoint import (
    _config_to_dict,
    load_checkpoint,
    validate_config,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig
from tenax.algorithms.ipeps_optimize import optimize_gs_ad


def _cfg(**kw):
    base = dict(
        unit_cell="1x1",
        max_bond_dim=2,
        ctm=CTMConfig(chi=4, on_unconverged="warn"),
        gs_num_steps=2,
        gs_c4v=False,
        su_init=False,
        gs_conv_criterion="grad_norm",
        gs_recipe="2x2",
        return_history=True,
    )
    base.update(kw)
    return iPEPSConfig(**base)


def test_a_recipe_change_is_fatal():
    saved = _config_to_dict(_cfg())
    saved["gs_recipe"] = "1x1"
    with pytest.raises(ValueError, match="gs_recipe"):
        validate_config(saved, _cfg())


def test_a_checkpoint_without_a_recipe_warns():
    # Saved before the field existed: the recipe is unknown, not different.
    saved = _config_to_dict(_cfg())
    del saved["gs_recipe"]
    with pytest.warns(UserWarning, match="gs_recipe"):
        validate_config(saved, _cfg())


def test_gs_resume_alone_does_not_warn():
    # Every first resume flips gs_resume, so it drowned out real changes.
    saved = _config_to_dict(_cfg(gs_checkpoint_path="ckpt", gs_resume=False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_config(saved, _cfg(gs_checkpoint_path="ckpt", gs_resume=True))


def test_resuming_a_1x1_checkpoint_under_2x2_raises(tmp_path):
    # The issue's reproduction: a finished run whose checkpoint says "1x1".
    path = str(tmp_path / "ckpt")
    gate = _heisenberg_gate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimize_gs_ad(gate, None, _cfg(gs_checkpoint_path=path, gs_checkpoint_every=1))
    bundle = load_checkpoint(path)
    bundle["config"]["gs_recipe"] = "1x1"
    with open(os.path.join(path, "ckpt.last.pkl"), "wb") as fh:
        pickle.dump(bundle, fh)
    with pytest.raises(ValueError, match="gs_recipe"):
        optimize_gs_ad(
            gate,
            None,
            _cfg(gs_checkpoint_path=path, gs_checkpoint_every=1, gs_resume=True),
        )


def _heisenberg_gate():
    sx = 0.5 * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    sy = 0.5 * jnp.array([[0.0, -1j], [1j, 0.0]])
    sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    return sum(jnp.einsum("ij,kl->ikjl", s, s) for s in (sx, sy, sz)).real
