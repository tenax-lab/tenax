"""One publish rule for the showcase's energies (#793).

``examples/showcase_heisenberg_scaling.py`` writes energies to a Markdown
table, a plot and a CSV, and ``examples/showcase_analyze.py`` prints them.
Each writer had its own copy of the rule, and three gaps let an energy out:

1. ``corner_rank=None`` (``check_ctm_env`` raised, or an old file) was read
   as a healthy rank.
2. The energy plot did not check ``converged`` or ``corner_rank``.
3. A metrics cell, whose 6-step Adam energy is not trusted, was published
   when it reported ``converged=True``.

The rows below are the reproduction rows of the issue.  Both examples are
loaded by path.  Their top levels import only the standard library.
"""

import csv
import importlib.util
import io
import pathlib

import pytest

_EX = pathlib.Path(__file__).resolve().parent.parent / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _EX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


showcase = _load("showcase_heisenberg_scaling")
analyze = _load("showcase_analyze")

_BASE = {
    "n_devices": 1,
    "gs_num_steps": 30,
    "ms_per_step": 10.0,
    "peak_gb": 0.1,
    "oom": False,
    "error": None,
    "recipe": showcase.SHOWCASE_RECIPE,
}
GOOD = {
    **_BASE,
    "D": 2,
    "chi": 16,
    "is_anchor": True,
    "converged": True,
    "corner_rank": 16,
    "E_site": -0.644444,
}
# Gap 1: an anchor whose boundary was never checked.
NO_RANK = {**GOOD, "chi": 24, "corner_rank": None, "E_site": -0.611111}
# Gap 3: a metrics cell that reports converged and a healthy rank.
METRICS = {**GOOD, "chi": 32, "is_anchor": False, "E_site": -0.522222}
# Gap 2: a collapsed, unconverged anchor (the table hid it, the plot did not).
COLLAPSED = {
    **GOOD,
    "chi": 48,
    "converged": False,
    "corner_rank": 1,
    "E_site": -0.533333,
}
BAD = [NO_RANK, METRICS, COLLAPSED]
ENERGY_TEXT = {r["chi"]: f"{r['E_site']:.6f}" for r in [GOOD, *BAD]}


def test_rule_accepts_only_a_checked_converged_anchor():
    assert showcase.is_publishable(GOOD)
    assert showcase.publishable_energy(GOOD) == GOOD["E_site"]
    for r in BAD:
        assert not showcase.is_publishable(r), r["chi"]
        assert showcase.publishable_energy(r) is None


@pytest.mark.parametrize(
    "change",
    [
        {"corner_rank": 1},
        {"corner_rank": 0},
        {"corner_rank": True},  # a bool is not a rank
        {"corner_rank": "16"},
        {"converged": False},
        {"converged": None},
        {"error": "Timeout"},
        {"oom": True},
        {"is_anchor": None},
        {"E_site": None},
    ],
)
def test_rule_refuses_each_failed_condition(change):
    assert not showcase.is_publishable({**GOOD, **change})


def test_rule_tolerates_rows_without_the_newer_fields():
    """Old result files lack keys; the rule refuses them, it does not raise."""
    assert not showcase.is_publishable({"D": 2, "chi": 16, "E_site": -0.6})


def test_table_shows_only_the_publishable_energy():
    md = showcase.results_to_markdown([GOOD, *BAD])
    assert ENERGY_TEXT[GOOD["chi"]] in md
    for r in BAD:
        assert ENERGY_TEXT[r["chi"]] not in md, r["chi"]


def test_csv_carries_only_the_publishable_energy():
    rows = showcase.results_to_csv_rows([GOOD, *BAD])
    by_chi = {r["chi"]: r["E_site"] for r in rows}
    assert by_chi == {16: GOOD["E_site"], 24: None, 32: None, 48: None}
    # The rows still serialise with the same columns.
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    assert ENERGY_TEXT[48] not in buf.getvalue()


def test_energy_plot_draws_only_publishable_rows(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.axes

    drawn = []
    real_plot = matplotlib.axes.Axes.plot

    def spy(self, *args, **kwargs):
        drawn.append((self.get_title(), args))
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)

    names = [pathlib.Path(p).name for p in showcase.make_plots(BAD, str(tmp_path))]
    assert "energy_vs_chi.png" not in names

    drawn.clear()
    names = [
        pathlib.Path(p).name
        for p in showcase.make_plots([GOOD, *BAD], str(tmp_path / "b"))
    ]
    assert "energy_vs_chi.png" in names
    energy_y = [
        y
        for (_t, args) in drawn
        if len(args) >= 2
        for y in args[1]
        if isinstance(y, float) and y < 0
    ]
    assert energy_y == [GOOD["E_site"]]


def test_rerun_removes_an_old_energy_plot(tmp_path):
    """Regenerating an outdir (resume, or ``--write-outputs``) where no row is
    publishable any more must not leave the old plot behind (Codex on #1263)."""
    pytest.importorskip("matplotlib")
    old = tmp_path / "energy_vs_chi.png"
    old.write_bytes(b"an energy plot from an earlier run")
    names = [pathlib.Path(p).name for p in showcase.make_plots(BAD, str(tmp_path))]
    assert "energy_vs_chi.png" not in names
    assert not old.exists()
    # The timing plots are still written.
    assert "ms_per_step_vs_chi.png" in names


def test_analyzer_prints_only_the_publishable_energy(monkeypatch, capsys):
    monkeypatch.setattr(analyze, "load_cells", lambda: [GOOD, *BAD])
    monkeypatch.setattr(analyze.sys, "argv", ["showcase_analyze.py"])
    analyze.main()
    out = capsys.readouterr().out
    anchors = out.split("## Anchors")[1]
    assert ENERGY_TEXT[GOOD["chi"]] in anchors
    for r in BAD:
        assert ENERGY_TEXT[r["chi"]] not in out, r["chi"]
