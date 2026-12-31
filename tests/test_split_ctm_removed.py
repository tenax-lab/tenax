"""The split CTM is removed; its two config fields stay for one release.

``CTMConfig.fuse_virtual_legs=False`` selected the split CTM, so it now
raises at construction instead of running something else.  ``CTMConfig.chi_I``
was read only by the split CTM, so a non-default value warns that it has no
effect.  The removed public names no longer resolve.
"""

from __future__ import annotations

import dataclasses
import warnings

import pytest

import tenax
from tenax import CTMConfig

REMOVED_NAMES = (
    "ctm_split",
    "ctm_split_tensor",
    "ctm_split_tensor_2site",
    "SplitCTMEnvironment",
    "SplitCTMTensorEnv",
    "compute_energy_split_ctm",
    "compute_energy_split_ctm_tensor",
    "compute_energy_split_ctm_tensor_2site",
    "compute_energy_split_ctm_tensor_multisite",
    "compute_energy_cg_split",
)


def test_fuse_virtual_legs_false_raises():
    with pytest.raises(ValueError, match="split CTM.*removed"):
        CTMConfig(fuse_virtual_legs=False)


def test_fuse_virtual_legs_false_raises_through_replace():
    with pytest.raises(ValueError, match="fuse_virtual_legs"):
        dataclasses.replace(CTMConfig(), fuse_virtual_legs=False)


def test_fuse_virtual_legs_default_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert CTMConfig().fuse_virtual_legs is True
        assert CTMConfig(fuse_virtual_legs=True).fuse_virtual_legs is True


def test_chi_i_warns_no_effect():
    with pytest.warns(DeprecationWarning, match="chi_I.*has no effect"):
        cfg = CTMConfig(chi_I=4)
    assert cfg.chi_I == 4


def test_chi_i_default_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert CTMConfig().chi_I is None


@pytest.mark.parametrize("name", REMOVED_NAMES)
def test_removed_name_is_gone(name):
    assert not hasattr(tenax, name)
    assert name not in tenax.__all__
    import tenax.algorithms as algorithms

    assert not hasattr(algorithms, name)


@pytest.mark.parametrize(
    "module",
    [
        "tenax.algorithms._split_ctm_tensor",
        "tenax.algorithms._split_ctm_energy_ad",
        "tenax.algorithms.ipeps_ctm_moves",
    ],
)
def test_removed_module_is_gone(module):
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_every_exported_name_resolves():
    missing = [n for n in tenax.__all__ if not hasattr(tenax, n)]
    assert not missing, missing
