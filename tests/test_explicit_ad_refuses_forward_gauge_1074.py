"""Explicit AD under ``optimize_gs_ad`` refuses a ``forward_gauge`` it cannot apply (#1074).

Every explicit-AD route ends in ``ctm_energy_explicit`` (or a split variant),
which takes no ``forward_gauge`` and applies no gauge fix, and its
warm-start / probe / final-evaluation forwards apply none either.  An explicit
``"phase"``, ``"sigma"``, ``"qr"`` or ``"none"`` therefore ran the same
ungauged sweep as the default, while the docs presented the choice as
meaningful.  Only an explicit ``"bond_phase"`` was refused.  Now every value
except the ``"auto"`` default is refused, before any CTM runs.
"""

from __future__ import annotations

import pytest

from tenax.algorithms.ipeps_ad_policy import build_ad_ctm_config, ctm_converge_kwargs
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

_GAUGES = ["phase", "bond_phase", "sigma", "qr", "none"]


@pytest.mark.parametrize("gauge", _GAUGES)
@pytest.mark.parametrize("fuse", [True, False])
def test_explicit_ad_refuses_every_explicit_gauge(gauge, fuse):
    cfg = iPEPSConfig(
        gs_implicit_ad=False,
        ctm=CTMConfig(chi=4, forward_gauge=gauge, fuse_virtual_legs=fuse),
    )
    with pytest.raises(NotImplementedError, match=f"forward_gauge='{gauge}'"):
        build_ad_ctm_config(cfg)


def test_explicit_ad_accepts_the_auto_default():
    resolved = build_ad_ctm_config(iPEPSConfig(gs_implicit_ad=False))
    # Resolved for the downstream consumers, which apply no gauge on this path.
    assert resolved.forward_gauge == "phase"
    assert ctm_converge_kwargs(resolved)["forward_gauge"] is None


@pytest.mark.parametrize("gauge", ["phase", "bond_phase"])
def test_implicit_ad_still_accepts_its_gauges(gauge):
    resolved = build_ad_ctm_config(iPEPSConfig(ctm=CTMConfig(forward_gauge=gauge)))
    assert resolved.forward_gauge == gauge


def test_optimize_gs_ad_refuses():
    """The refusal reaches the public entry point (it used to run the step)."""
    import tenax.algorithms.ipeps_optimize as opt
    from tenax.algorithms.ipeps import heisenberg_gate, sublattice_rotate_gate

    cfg = iPEPSConfig(
        max_bond_dim=2,
        gs_implicit_ad=False,
        gs_num_steps=1,
        su_init=False,
        ctm=CTMConfig(chi=4, forward_gauge="phase"),
    )
    with pytest.raises(NotImplementedError, match="forward_gauge='phase'"):
        opt.optimize_gs_ad(sublattice_rotate_gate(heisenberg_gate()), None, cfg)
