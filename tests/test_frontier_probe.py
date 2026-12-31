import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest
from _frontier_grad_probe import frontier_energy_and_grad


@pytest.mark.parametrize("path", ["dense"])
def test_frontier_probe_finite(path):
    e, g = frontier_energy_and_grad(path=path, D=2, chi=6, max_iter=15)
    assert np.isfinite(e), e
    assert np.all(np.isfinite(g)), path
    assert g.shape == (2, 2, 2, 2, 2), g.shape


def test_frontier_unknown_path():
    with pytest.raises(ValueError):
        frontier_energy_and_grad(path="nope", D=2, chi=6)
