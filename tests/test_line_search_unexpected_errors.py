"""A line-search probe that raises an unexpected error warns.

``hager_zhang_line_search`` turned every probe exception into a rejected
point (phi -> inf, dphi -> NaN), so an out-of-memory, shape or type error
looked like a CTM cliff and the real error was lost.  It still rejects the
point, but now warns unless the error is a CTM failure raised on purpose.
Found by an independent review of main.
"""

from __future__ import annotations

import warnings

import pytest

from tenax.algorithms._ad_primitives import AdjointResidualError, CTMRGGradientError
from tenax.algorithms._line_search import (
    _expected_probe_errors,
    hager_zhang_line_search,
)


def _search(exc, where, raised=None):
    """phi = (a - 0.6)^2 with the minimum inside; probes past 1.2 raise."""
    raised = [] if raised is None else raised

    def phi(a):
        if where == "phi" and a > 1.2:
            raised.append(a)
            raise exc
        return (a - 0.6) ** 2

    def dphi(a):
        if where == "dphi" and a > 1.2:
            raised.append(a)
            raise exc
        return 2 * (a - 0.6)

    return hager_zhang_line_search(phi, dphi, 0.36, -1.2, alpha_init=2.0)


@pytest.mark.parametrize("where", ["phi", "dphi"])
@pytest.mark.parametrize("exc", [TypeError("bad shape"), MemoryError("oom")])
def test_an_unexpected_probe_error_warns_and_the_search_goes_on(exc, where):
    with pytest.warns(RuntimeWarning, match=type(exc).__name__) as rec:
        alpha, f, _ = _search(exc, where)
    assert any(str(exc) in str(r.message) for r in rec)
    assert 0.0 < alpha <= 1.2 and f < 0.36  # still a decrease


@pytest.mark.parametrize("where", ["phi", "dphi"])
def test_a_ctm_failure_is_a_silent_rejection(where):
    exc = CTMRGGradientError(spectral_radius=7.0)
    assert isinstance(exc, _expected_probe_errors())
    raised = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha, f, _ = _search(exc, where, raised)
    assert raised  # the regime: a probe did raise
    assert 0.0 < alpha <= 1.2 and f < 0.36


def test_the_expected_set_covers_the_adjoint_refusal():
    assert issubclass(AdjointResidualError, CTMRGGradientError)
    assert FloatingPointError in _expected_probe_errors()
