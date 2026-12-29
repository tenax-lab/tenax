"""#1306 defect 2 on its measured state: the t-V pair cycles at chi=8.

In the eager layout, the jitted sweep of the D=2 t-V simple-update pair has
an exact period-2 orbit at chi=8: consecutive outputs differ by 0.42 while
outputs two sweeps apart agree to 1e-12.  Before #1306 the python loop spent
all 300 sweeps on it, reported ``layout_certified=True`` and did not warn.
Now it stops after about 175 sweeps with ``stop_reason="cycle"`` and warns
with the cut margin (measured 5.4e-6 of the largest value).
"""

import re
import warnings

import jax
import jax.numpy as jnp

from tenax.algorithms._ctm_python_loop import python_loop_ctm_converge
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS as NB
from tenax.algorithms._tensor_utils import scale_bond_axis
from tenax.algorithms.fermionic_ipeps import (
    FPEPSConfig,
    _fpeps_simple_update,
    _initialize_fpeps,
    spinless_fermion_gate,
)
from tenax.algorithms.ipeps_simple_update import _to_physical_pair

jax.config.update("jax_enable_x64", True)


def _tv_pair():
    cfg = FPEPSConfig(D=2, t=1.0, V=1.0, mu=2.0, dt=0.05)
    H = spinless_fermion_gate(cfg)
    A0 = _initialize_fpeps(cfg, jax.random.PRNGKey(0))
    a = scale_bond_axis(A0, "phys", jnp.array([4.0, 0.25]))
    b = scale_bond_axis(A0, "phys", jnp.array([0.25, 4.0]))
    A, B, lam = _fpeps_simple_update(a, H, max_D=2, dt=0.05, steps=100, B=b)
    A, B = _to_physical_pair(A, B, lam)
    return {(0, 0): A, (1, 0): B}


def test_the_chi8_tv_cycle_stops_and_warns_with_the_cut_margin():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, info = python_loop_ctm_converge(
            _tv_pair(),
            NB,
            chi=8,
            max_iter=300,
            conv_tol=1e-10,
            conv_method="elementwise",
            forward_gauge="bond_phase",
            plateau_patience=None,
            min_iter=4,
        )
    assert not info.converged
    assert info.stop_reason == "cycle"
    assert info.iterations < 300
    # The regime: a cycle, not a slow contraction.
    assert info.sv_diff > 0.1
    assert info.step_multiplier < -0.999
    (msg,) = [str(x.message) for x in w if "period-2" in str(x.message)]
    m = re.search(r"exceeds the largest dropped one by ([0-9.e+-]+)", msg)
    assert m is not None, msg
    assert 0.0 < float(m.group(1)) < 1e-4


def test_the_implicit_forward_reports_its_stop_reason():
    # A cold start now runs the #1098 layout phase here too (#1306 part 2), so
    # the forward reaches the same eager layout as the python loop, and the
    # same period-2 cycle.  The reason travels through the implicit forward.
    from tenax.algorithms._ctm_energy_ad import _sigma_gauged_ctm_converge

    _, _, info = _sigma_gauged_ctm_converge(
        _tv_pair(),
        NB,
        chi=8,
        max_iter=300,
        conv_tol=1e-10,
        projector_method="svd",
        renormalize=True,
        projector_backward="auto",
        qr_warmup_steps=3,
        env_init=None,
        forward_gauge="bond_phase",
        conv_method="elementwise",
        min_iter=4,
        return_info=True,
    )
    assert info.layout_certified
    assert not info.converged
    assert info.stop_reason == "cycle"
