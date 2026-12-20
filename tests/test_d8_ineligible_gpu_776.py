"""The D=8 driver does not wait out a GPU refusal that waiting cannot fix (#776).

``select_free_a100s`` refuses for two reasons: the right devices are busy
(contention, which clears), or the machine has too few devices of the right
class (a wrong vendor string, or only a display GPU, which never clears).
``_wait_for_free_a100s`` used to poll for the full ``--gpu-wait-s`` (1800 s
by default) in both cases.  The second now raises
``IneligibleHardwareError`` and the wait loop gives up at once.

The example is path-loaded; its helpers import only the standard library.
A fake clock stands in for the real wait.
"""

import importlib.util
import pathlib
import types

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "examples"
    / "heisenberg_d8_chi_scaling.py"
)
_spec = importlib.util.spec_from_file_location("heisenberg_d8_chi_scaling", _PATH)
d8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d8)

# The two idle H100s of the issue, plus a display GPU.
_H100 = (
    "0, NVIDIA H100 80GB HBM3, 12, 0\n"
    "1, NVIDIA H100 80GB HBM3, 40, 0\n"
    "2, NVIDIA DGX Display, 7, 0\n"
)
# Three A100s, all busy, plus a display GPU: contention, not the wrong class.
_BUSY_A100 = (
    "0, NVIDIA A100-SXM4-80GB, 9000, 95\n"
    "1, NVIDIA A100-SXM4-80GB, 9000, 95\n"
    "2, NVIDIA A100-SXM4-80GB, 30, 0\n"
    "3, NVIDIA DGX Display, 7, 0\n"
)


@pytest.fixture(autouse=True)
def _strict_default(monkeypatch):
    monkeypatch.delenv("TENAX_ALLOW_NON_A100", raising=False)


def _rows(smi):
    return d8._parse_nvidia_smi(smi)


def test_wrong_vendor_is_ineligible_and_keeps_the_hint():
    with pytest.raises(d8.IneligibleHardwareError) as ei:
        d8.select_free_a100s(_rows(_H100), 1)
    msg = str(ei.value)
    assert "waiting cannot help" in msg
    assert "--allow-non-a100" in msg
    # Still a RuntimeError, so existing ``except RuntimeError`` handlers hold.
    assert isinstance(ei.value, RuntimeError)


def test_too_few_devices_of_the_class_is_ineligible():
    # Three A100s exist; four can never be idle at once.
    with pytest.raises(d8.IneligibleHardwareError, match="only 3 non-display A100s"):
        d8.select_free_a100s(_rows(_BUSY_A100), 4)
    # With the opt-out the display GPU still does not count.
    with pytest.raises(d8.IneligibleHardwareError, match="only 2 non-display GPUs"):
        d8.select_free_a100s(_rows(_H100), 3, allow_non_a100=True)


def test_display_only_machine_is_ineligible_even_with_the_opt_out():
    rows = _rows("0, NVIDIA DGX Display, 7, 0\n")
    with pytest.raises(d8.IneligibleHardwareError):
        d8.select_free_a100s(rows, 1, allow_non_a100=True)


@pytest.mark.parametrize("n", [2, 3])
def test_busy_devices_are_contention_not_ineligible(n):
    with pytest.raises(RuntimeError) as ei:
        d8.select_free_a100s(_rows(_BUSY_A100), n)
    assert type(ei.value) is RuntimeError
    assert "waiting cannot help" not in str(ei.value)


def test_selection_is_unchanged():
    assert d8.select_free_a100s(_rows(_BUSY_A100), 1) == [2]
    assert d8.select_free_a100s(_rows(_H100), 2, allow_non_a100=True) == [0, 1]


class _Clock:
    """A fake ``time`` module: sleep advances the clock, nothing blocks."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = 0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.sleeps += 1
        self.now += s


def _install(monkeypatch, smi):
    clock = _Clock()
    polls = []

    def fake_query(n, *a, **k):
        polls.append(n)
        return d8.select_free_a100s(_rows(smi), n)

    monkeypatch.setattr(
        d8, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    )
    monkeypatch.setattr(d8, "free_a100_indices", fake_query)
    return clock, polls


def test_wait_gives_up_at_once_on_ineligible_hardware(monkeypatch, capsys):
    clock, polls = _install(monkeypatch, _H100)
    assert d8._wait_for_free_a100s(1, gpu_wait_s=1800) is False
    assert (len(polls), clock.sleeps, clock.now) == (1, 0, 0.0)
    out = capsys.readouterr().out
    assert "not waiting" in out and "--allow-non-a100" in out


def test_wait_still_waits_out_contention(monkeypatch):
    clock, polls = _install(monkeypatch, _BUSY_A100)
    assert d8._wait_for_free_a100s(2, gpu_wait_s=1800, poll_s=30) is False
    assert clock.sleeps == 60 and clock.now == 1800
    assert len(polls) == 61


def test_launch_returns_none_at_once_without_starting_a_worker(monkeypatch):
    clock, _ = _install(monkeypatch, _H100)
    monkeypatch.setattr(
        d8.subprocess, "run", lambda *a, **k: pytest.fail("worker started")
    )
    argv = ["python", "x.py", "--cell", "--phase", "scan"]
    assert d8._launch(argv, 1, timeout_s=10, gpu_wait_s=1800) is None
    assert clock.sleeps == 0
