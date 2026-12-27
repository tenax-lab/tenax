"""#1275 after #1286: an aligned sweep on symmetric envs keeps the plain projector.

#1286 aligns bosonic ``SymmetricTensor`` envs.  The covariant projector of
#1275 (D1/D3) sits in a ``lax.cond`` around the projector call, but a
symmetric plaquette dispatches to the block-sparse projector, which takes no
``covariant_pairs``.  There the cond would only cost a second trace, and the
#1098 layout probe, which records the symmetric cut from inside the
projector, leaked its record out of the cond's trace (UnexpectedTracerError
in ``test_symmetric_2site_ad_gradient``'s fixture).  The leak happens while
the cond is traced, whatever the pair flag, so a fresh D=2 env is enough.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

from tenax.algorithms._ctm_python_loop import (  # noqa: E402
    _make_jit_ctm_step,
    _probe_can_certify,
)
from tenax.algorithms._ctm_tensor_convergence import (  # noqa: E402
    CHECKERBOARD_NEIGHBORS as NB,
)
from tenax.algorithms._ctm_tensor_init import initialize_ctm_tensor_env  # noqa: E402
from tenax.algorithms.ipeps import heisenberg_u1sz_init_pair  # noqa: E402

CHI = 4


def test_an_aligned_probe_sweep_on_symmetric_envs_records_its_cuts():
    A, B = heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))
    sites = {(0, 0): A, (1, 0): B}
    # The regime: the probe records cuts on this state (a charged u2 leg).
    assert _probe_can_certify(sites, "2x2")
    envs = {c: initialize_ctm_tensor_env(t, CHI) for c, t in sites.items()}
    step = _make_jit_ctm_step(NB, "2x2")
    *_, records = step(
        sites, envs, chi=CHI, probe=True, align_projectors=True, pair_gap=1e-9
    )
    assert len(records) > 0
