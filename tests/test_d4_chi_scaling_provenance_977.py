"""Provenance gate of examples/heisenberg_d4_chi_scaling.py (#977).

A resumed D=4 run reuses ``A_opt.pkl``, the optimizer checkpoint
``ckpt_opt`` and the cached χ-scan cells ``D*_chi*_n*.json`` as they are.
Before #747 the script ran ``gs_recipe="1x1"``, and nothing in an outdir
records the recipe.  ``check_provenance`` must stamp a new outdir, accept
its own stamp, and refuse an unstamped outdir with artifacts or a stamp of
another recipe.  It is the pattern #972 gave the D=3 driver.

The example is loaded by path.  Its top level imports only the standard
library, so this file does not import jax.
"""

import importlib.util
import json
import pathlib

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "examples"
    / "heisenberg_d4_chi_scaling.py"
)
_spec = importlib.util.spec_from_file_location("heisenberg_d4_chi_scaling", _PATH)
d4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d4)

_CELL = "D4_chi64_n1.json"


def _make(tmp_path, artifact):
    target = tmp_path / artifact
    if artifact == "ckpt_opt":
        target.mkdir()
    else:
        target.write_bytes(b"stale")


def test_new_outdir_is_stamped_and_accepted(tmp_path):
    d4.check_provenance(str(tmp_path), "2x2")
    prov = json.loads((tmp_path / "provenance.json").read_text())
    assert prov == {"gs_recipe": "2x2"}
    # A resume finds its own stamp, and now also its own artifacts.
    _make(tmp_path, "A_opt.pkl")
    _make(tmp_path, _CELL)
    d4.check_provenance(str(tmp_path), "2x2")


@pytest.mark.parametrize("artifact", ["A_opt.pkl", "ckpt_opt", _CELL])
def test_unstamped_artifact_is_refused(tmp_path, artifact):
    """Each artifact alone is enough to put old numbers into a new scan."""
    _make(tmp_path, artifact)
    with pytest.raises(SystemExit, match="recipe that made them is unknown"):
        d4.check_provenance(str(tmp_path), "2x2")
    assert not (tmp_path / "provenance.json").exists()


def test_files_that_feed_no_number_do_not_block(tmp_path):
    """The status file and the reports are rewritten each run."""
    for name in ("optimize_status.json", "convergence.md", "results.csv"):
        (tmp_path / name).write_text("x")
    d4.check_provenance(str(tmp_path), "2x2")
    assert (tmp_path / "provenance.json").exists()


@pytest.mark.parametrize("stamp", ['{"gs_recipe": "1x1"}', "{}", "not json", "[]"])
def test_other_or_unreadable_stamp_is_refused(tmp_path, stamp):
    (tmp_path / "provenance.json").write_text(stamp)
    _make(tmp_path, "A_opt.pkl")
    with pytest.raises(SystemExit, match="would mix the two"):
        d4.check_provenance(str(tmp_path), "2x2")


def _legacy_outdir(tmp_path):
    """An outdir as the issue reproduces it: a tensor and one cached cell
    with the contaminated energy, and no stamp."""
    _make(tmp_path, "A_opt.pkl")
    (tmp_path / _CELL).write_text(json.dumps({"D": 4, "chi": 64, "E": -0.6633981}))


def test_main_refuses_a_legacy_outdir_before_any_reuse(tmp_path, monkeypatch):
    _legacy_outdir(tmp_path)
    for name in ("_optimize_phase", "_load_or_run_scan", "_aggregate"):
        monkeypatch.setattr(d4, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran"))
    args = d4._build_argparser().parse_args(["--outdir", str(tmp_path)])
    with pytest.raises(SystemExit, match="recipe that made them is unknown"):
        d4.main(args)
    assert not (tmp_path / "convergence.md").exists()


def test_worker_refuses_a_legacy_outdir_before_any_reuse(tmp_path, monkeypatch):
    _legacy_outdir(tmp_path)
    for name in ("optimize_once", "scan_cell"):
        monkeypatch.setattr(d4, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran"))
    out = tmp_path / "out" / "cell.json"
    for phase in ("optimize", "scan"):
        args = d4._build_argparser().parse_args(
            [
                "--cell",
                "--phase",
                phase,
                "--chi",
                "64",
                "--outdir",
                str(tmp_path),
                "--out",
                str(out),
            ]
        )
        with pytest.raises(SystemExit, match="recipe that made them is unknown"):
            d4._run_worker(args)
    assert not out.exists()


def test_main_stamps_a_new_outdir_and_runs(tmp_path, monkeypatch):
    calls = []

    def fake_opt(outdir, *a, **k):
        calls.append("opt")
        (pathlib.Path(outdir) / "A_opt.pkl").write_bytes(b"new")

    monkeypatch.setattr(d4, "_optimize_phase", fake_opt)
    monkeypatch.setattr(
        d4, "_load_or_run_scan", lambda *a, **k: calls.append("scan") or {"E": -0.66}
    )
    monkeypatch.setattr(d4, "_aggregate", lambda *a, **k: calls.append("agg"))
    args = d4._build_argparser().parse_args(
        ["--outdir", str(tmp_path), "--chi-ladder", "8", "--device-counts", "1"]
    )
    d4.main(args)
    assert calls == ["opt", "scan", "agg"]
    prov = json.loads((tmp_path / "provenance.json").read_text())
    assert prov == {"gs_recipe": "2x2"}
