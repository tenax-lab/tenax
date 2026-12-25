"""build_mpo_heisenberg honours its documented ``dtype``.

It built the terms and called ``build_auto_mpo`` without ``dtype``, so every
request returned float64 tensors.  Found by an independent review of main.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms.dmrg import build_mpo_heisenberg

jax.config.update("jax_enable_x64", True)


def _site_dtypes(mpo, L):
    return {mpo.get_tensor(i).dtype for i in range(L)}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex128])
def test_the_mpo_has_the_requested_dtype(dtype):
    L = 4
    mpo = build_mpo_heisenberg(L, Jz=1.0, Jxy=0.7, hz=0.1, dtype=dtype)
    assert _site_dtypes(mpo, L) == {jnp.dtype(dtype)}


def test_the_values_do_not_change_with_the_dtype():
    L = 4
    a = build_mpo_heisenberg(L, Jz=1.0, Jxy=0.7, hz=0.1)
    b = build_mpo_heisenberg(L, Jz=1.0, Jxy=0.7, hz=0.1, dtype=jnp.complex128)
    for i in range(L):
        np.testing.assert_allclose(
            np.asarray(b.get_tensor(i).todense()),
            np.asarray(a.get_tensor(i).todense()),
            rtol=0,
            atol=1e-15,
        )
