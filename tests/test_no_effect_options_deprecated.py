"""Options that no entry point reads are deprecated and warn when set.

``ad_regularize_svd``, ``gmres_precondition`` and ``adjoint_degen_tol`` have
no reader.  ``ad_backward_method``, ``adjoint_arnoldi_precheck`` and
``adjoint_arnoldi_threshold`` are read only by ``ad_utils.ctm_tensor_converge``,
which no entry point calls.  ``iPEPSConfig.gate_order`` has no reader: the
simple update runs one fixed sweep.  Found by an independent review of main.
"""

from __future__ import annotations

import warnings

import pytest

from tenax import CTMConfig, iPEPSConfig
from tenax.algorithms.ipeps_config import _NO_EFFECT_CTM_OPTIONS

NON_DEFAULT = {
    "ad_regularize_svd": False,
    "gmres_precondition": True,
    "adjoint_degen_tol": 1e-6,
    "ad_backward_method": "gmres",
    "adjoint_arnoldi_precheck": False,
    "adjoint_arnoldi_threshold": 2.0,
}


def test_the_table_lists_the_options_with_their_defaults():
    assert set(_NO_EFFECT_CTM_OPTIONS) == set(NON_DEFAULT)
    default = CTMConfig()
    for name, value in _NO_EFFECT_CTM_OPTIONS.items():
        assert getattr(default, name) == value, name


@pytest.mark.filterwarnings("default::DeprecationWarning")
@pytest.mark.parametrize("name", sorted(NON_DEFAULT))
def test_a_non_default_ctm_option_warns(name):
    with pytest.warns(DeprecationWarning, match=rf"CTMConfig\.{name} is deprecated"):
        CTMConfig(**{name: NON_DEFAULT[name]})


@pytest.mark.filterwarnings("default::DeprecationWarning")
def test_a_non_default_gate_order_warns():
    with pytest.warns(
        DeprecationWarning, match=r"iPEPSConfig\.gate_order is deprecated"
    ):
        iPEPSConfig(gate_order="random")


@pytest.mark.filterwarnings("default::DeprecationWarning")
def test_the_defaults_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        CTMConfig()
        CTMConfig(**dict(_NO_EFFECT_CTM_OPTIONS))
        iPEPSConfig(gate_order="sequential")


@pytest.mark.filterwarnings("default::DeprecationWarning")
def test_the_warning_points_at_the_caller():
    with pytest.warns(DeprecationWarning) as rec:
        CTMConfig(ad_regularize_svd=False)
    assert rec[0].filename == __file__
