"""``ExcitationConfig`` says which of its fields are not read (#1297).

``compute_excitations`` takes the CTM environment from the caller, so it reads
only ``num_excitations`` and ``null_space_tol``.  ``chi``, ``ctm_max_iter`` and
``ctm_conv_tol`` were accepted and silently ignored.  They stay for
compatibility (the function is deprecated), and a non-default value now warns.
"""

from __future__ import annotations

import warnings

import pytest

from tenax import ExcitationConfig


def test_defaults_and_the_read_fields_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ExcitationConfig()
        ExcitationConfig(num_excitations=5, null_space_tol=1e-3)


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"chi": 40}, "chi is not read"),
        ({"ctm_max_iter": 10}, "ctm_max_iter is not read"),
        ({"ctm_conv_tol": 1e-6}, "ctm_conv_tol is not read"),
    ],
)
def test_a_non_default_unread_field_warns(kwargs, name):
    with pytest.warns(UserWarning, match=name):
        ExcitationConfig(**kwargs)


def test_two_unread_fields_are_named_together():
    with pytest.warns(UserWarning, match="chi, ctm_max_iter are not read"):
        ExcitationConfig(chi=40, ctm_max_iter=10)


def test_the_warning_points_at_the_caller():
    with pytest.warns(UserWarning) as record:
        ExcitationConfig(chi=40)
    assert record[0].filename == __file__
