"""Checkpoint and resume on a multisite ``Lattice`` unit cell (#1245).

``optimize_gs_ad`` refused ``gs_checkpoint_path`` on a ``Lattice``.  The
multisite loop now has the 2-site lifecycle: it saves per-site params and
envs, resumes from them, refuses a resume on a changed gate, recipe or
lattice geometry, and writes ``ckpt.last.pkl`` before a CTM re-raise.
"""

from __future__ import annotations

import pickle
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._checkpoint import (
    _config_to_dict,
    load_checkpoint,
    validate_config,
)
from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig
from tenax.algorithms.ipeps_optimize import optimize_gs_ad
from tenax.core.lattice import Bond, Lattice, checkerboard


def _heisenberg_gate(jz=1.0):
    sx = 0.5 * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    sy = 0.5 * jnp.array([[0.0, -1j], [1j, 0.0]])
    sz = 0.5 * jnp.array([[1.0, 0.0], [0.0, -1.0]])
    return (
        jnp.einsum("ij,kl->ikjl", sx, sx)
        + jnp.einsum("ij,kl->ikjl", sy, sy)
        + jz * jnp.einsum("ij,kl->ikjl", sz, sz)
    ).real


def _swapped_checkerboard():
    """The checkerboard with its two sites listed in the other order."""
    lat = checkerboard()
    return Lattice(
        sites=tuple(reversed(lat.sites)),
        bonds=lat.bonds,
        neighbor_map={k: dict(v) for k, v in lat.neighbor_map.items()},
    )


def _square_2x2():
    """A 4-site 2x2 square cell: a different geometry from the checkerboard."""
    nm = {
        "a": {"left": "b", "right": "b", "top": "c", "bottom": "c"},
        "b": {"left": "a", "right": "a", "top": "d", "bottom": "d"},
        "c": {"left": "d", "right": "d", "top": "a", "bottom": "a"},
        "d": {"left": "c", "right": "c", "top": "b", "bottom": "b"},
    }
    bonds = (
        Bond("a", "b", "horizontal"),
        Bond("c", "d", "horizontal"),
        Bond("a", "c", "vertical"),
        Bond("b", "d", "vertical"),
    )
    return Lattice(sites=("a", "b", "c", "d"), bonds=bonds, neighbor_map=nm)


def _cfg(ckpt, *, steps, resume=False, lattice=None, **kw):
    kw.setdefault("gs_grad_norm_tol", 1e-12)
    return iPEPSConfig(
        unit_cell=checkerboard() if lattice is None else lattice,
        max_bond_dim=2,
        ctm=CTMConfig(chi=4),
        gs_num_steps=steps,
        gs_checkpoint_path=ckpt,
        gs_checkpoint_every=1,
        gs_resume=resume,
        su_init=False,
        gs_conv_criterion="grad_norm",
        **kw,
    )


def _run(cfg, gate=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optimize_gs_ad(_heisenberg_gate() if gate is None else gate, None, cfg)


# ---------------------------------------------------------------------------
# Config snapshot of a Lattice (fast, no optimizer)
# ---------------------------------------------------------------------------


@pytest.mark.core
def test_lattice_config_snapshot_pickles_and_compares():
    d1 = _config_to_dict(_cfg("/x", steps=1))
    d2 = _config_to_dict(_cfg("/x", steps=1))
    pickle.dumps(d1)  # raised on the raw mappingproxy before #1245
    assert d1["unit_cell"] == d2["unit_cell"]
    assert d1["unit_cell"][0] == "__lattice__"
    validate_config(d1, _cfg("/x", steps=1))  # same lattice: accepted


@pytest.mark.core
@pytest.mark.parametrize("other", [_swapped_checkerboard, _square_2x2])
def test_validate_config_refuses_a_changed_lattice(other):
    saved = _config_to_dict(_cfg("/x", steps=1))
    with pytest.raises(ValueError, match="unit_cell"):
        validate_config(saved, _cfg("/x", steps=1, lattice=other()))


@pytest.mark.core
def test_snapshot_sees_a_changed_neighbour():
    """Same sites and bonds, one different neighbour: still a different cell."""
    lat = _square_2x2()
    nm = {k: dict(v) for k, v in lat.neighbor_map.items()}
    nm["a"]["top"], nm["a"]["bottom"] = "b", "b"
    changed = Lattice(sites=lat.sites, bonds=lat.bonds, neighbor_map=nm)
    a = _config_to_dict(_cfg("/x", steps=1, lattice=lat))["unit_cell"]
    b = _config_to_dict(_cfg("/x", steps=1, lattice=changed))["unit_cell"]
    assert a != b


# ---------------------------------------------------------------------------
# Optimizer: save, resume and refusals
# ---------------------------------------------------------------------------


@pytest.mark.core
def test_multisite_writes_and_resumes(tmp_path):
    ck = str(tmp_path / "ck")
    _, _, E_a = _run(_cfg(ck, steps=2))
    bundle = load_checkpoint(ck)
    assert bundle is not None and bundle["step"] == 1
    assert len(bundle["params"]) == 2  # one tensor per lattice site
    assert set(bundle["env_cache"]["envs"]) == {(0, 0), (1, 0)}
    assert (tmp_path / "ck" / "ckpt.best.pkl").exists()

    _, _, E_b = _run(_cfg(ck, steps=4, resume=True))
    assert load_checkpoint(ck)["step"] == 3  # continued, not restarted
    assert E_b <= E_a + 1e-6, (E_a, E_b)


@pytest.mark.core
def test_resumed_run_matches_an_uninterrupted_one(tmp_path):
    """2 steps + resume to 4 lands where 4 straight steps land.

    Not bit-exact: the resumed step recomputes the gradient that the straight
    run reuses from its accepted line-search probe, from a different warm
    start.  2-site, wired since #497, differs by 4e-9 in energy here and
    multisite by 1e-8 (tensors 9e-9 and 1.5e-7), so the tolerances sit 10x
    above that.
    """
    straight = str(tmp_path / "straight")
    split = str(tmp_path / "split")
    _run(_cfg(straight, steps=4))
    _run(_cfg(split, steps=2))
    _run(_cfg(split, steps=4, resume=True))
    a, b = load_checkpoint(straight), load_checkpoint(split)
    assert a["step"] == b["step"] == 3
    assert abs(a["best_energy"] - b["best_energy"]) < 1e-7, (
        a["best_energy"],
        b["best_energy"],
    )
    for pa, pb in zip(a["params"], b["params"], strict=True):
        np.testing.assert_allclose(
            np.asarray(pa.todense()), np.asarray(pb.todense()), atol=2e-6
        )


@pytest.mark.core
def test_resume_refuses_a_different_gate(tmp_path):
    ck = str(tmp_path / "ck")
    _run(_cfg(ck, steps=1))
    with pytest.raises(ValueError, match="hamiltonian gate has changed"):
        _run(_cfg(ck, steps=2, resume=True), gate=_heisenberg_gate(jz=0.5))


@pytest.mark.core
def test_resume_refuses_a_different_lattice(tmp_path):
    ck = str(tmp_path / "ck")
    _run(_cfg(ck, steps=1))
    with pytest.raises(ValueError, match="unit_cell"):
        _run(_cfg(ck, steps=2, resume=True, lattice=_swapped_checkerboard()))


@pytest.mark.core
def test_resume_refuses_a_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint found"):
        _run(_cfg(str(tmp_path / "none"), steps=1, resume=True))


# ---------------------------------------------------------------------------
# When the multisite loop writes, and what a resume warm-starts from
# ---------------------------------------------------------------------------


def _record_saves(monkeypatch):
    """Record (step, is_best) for every ``save_checkpoint`` call."""
    import tenax.algorithms._checkpoint as _ckpt_mod

    calls: list[tuple[int, bool]] = []
    real = _ckpt_mod.save_checkpoint

    def recording(state, path, *args, **kwargs):
        calls.append((state["step"], bool(kwargs.get("is_best", False))))
        return real(state, path, *args, **kwargs)

    monkeypatch.setattr(_ckpt_mod, "save_checkpoint", recording)
    return calls


@pytest.mark.core
def test_every_step_writes_last_once(tmp_path, monkeypatch):
    """gs_checkpoint_every=1 writes ckpt.last at each step, and only once."""
    calls = _record_saves(monkeypatch)
    _run(_cfg(str(tmp_path / "ck"), steps=3))
    lasts = [s for s, best in calls if not best]
    assert lasts == [0, 1, 2], calls
    assert len(calls) == len(set(calls)), calls


@pytest.mark.core
def test_first_evaluation_convergence_writes_a_checkpoint(tmp_path):
    """The convergence break skips the end-of-step save; the post-loop flush
    must still leave a resumable run (#958)."""
    ck = str(tmp_path / "ck")
    out = _run(_cfg(ck, steps=3, gs_grad_norm_tol=1e9, return_history=True))
    assert out[3]["converged"] and out[3]["num_steps"] == 1, "regime drifted"
    assert load_checkpoint(ck)["step"] == 0
    assert load_checkpoint(ck, prefer_best=True) is not None


@pytest.mark.core
def test_resume_warm_starts_from_the_saved_env(tmp_path, monkeypatch):
    """The resumed run's first CTM starts from the checkpoint's env, not cold."""
    import tenax.algorithms.ipeps_ad_policy as _policy

    ck = str(tmp_path / "ck")
    seeds: list = []
    real = _policy.ctm_converge_kwargs

    def recording(cfg, *args, env_init=None, **kwargs):
        seeds.append(env_init)
        return real(cfg, *args, env_init=env_init, **kwargs)

    monkeypatch.setattr(_policy, "ctm_converge_kwargs", recording)
    _run(_cfg(ck, steps=1))
    assert seeds and seeds[0] is None, "premise: a fresh run starts cold"
    saved = load_checkpoint(ck)["env_cache"]["envs"]

    seeds.clear()
    _run(_cfg(ck, steps=2, resume=True))
    assert seeds and seeds[0] is not None, "the resumed run started cold"
    assert set(seeds[0]) == set(saved)


def _charged_dense_site(i):
    """A dense site tensor whose legs carry non-trivial U(1) charges.

    The dense contraction ignores the charges, but they are pytree
    metadata, so this tensor's structure differs from the random start
    tensor that ``optimize_gs_ad`` builds when ``A_init`` is ``None``.
    """
    import jax

    from tenax import DenseTensor, FlowDirection, TensorIndex
    from tenax.core.symmetry import U1Symmetry

    data = jax.random.normal(jax.random.PRNGKey(7 + i), (2, 2, 2, 2, 2))
    spec = (
        ("u", FlowDirection.OUT),
        ("d", FlowDirection.IN),
        ("l", FlowDirection.OUT),
        ("r", FlowDirection.IN),
        ("phys", FlowDirection.IN),
    )
    sym = U1Symmetry()
    idx = tuple(
        TensorIndex.from_charges(sym, np.arange(n, dtype=np.int32), f, label=lab)
        for n, (lab, f) in zip(data.shape, spec)
    )
    return DenseTensor(data, idx)


@pytest.mark.core
def test_optimizer_change_on_resume_reinitialises_from_restored_params(tmp_path):
    """A resume that discards the optimizer history starts a new state.

    That state must come from the restored params.  The state built
    before the resume matches the ``A_init=None`` random tensors, whose
    pytree structure differs from the saved ones here, and the first
    ``optimizer.update`` then fails on the mismatch.
    """
    ckpt = str(tmp_path)
    g = _heisenberg_gate()
    A = {s: _charged_dense_site(i) for i, s in enumerate(checkerboard().sites)}
    optimize_gs_ad(g, A, _cfg(ckpt, steps=1, gs_optimizer="lbfgs"))
    with pytest.warns(UserWarning, match="discarding saved optimizer history"):
        _, _, E = optimize_gs_ad(
            g, None, _cfg(ckpt, steps=3, resume=True, gs_optimizer="adam")
        )
    assert np.isfinite(E)
    last = load_checkpoint(ckpt)
    assert last["step"] == 2


@pytest.mark.slow  # ~4 min: a symmetric multisite CTM at chi 6
def test_symmetric_resume_pads_chi_with_the_saved_charges(tmp_path, monkeypatch):
    """A chi bump after a resume pads with the restored tensors' charges.

    The padding charges came from the start tensors only.  With
    ``A_init=None`` those are dense, so a resume of a ``SymmetricTensor``
    run padded with ``base_charges=None`` (the legacy layout), unlike the
    run it continues (Codex P2 on #1267).
    """
    from test_root_implicit_symmetric_wiring import _sym_site

    import tenax.algorithms.ipeps_optimize as _opt

    pads = []
    real_pad = _opt.pad_dense_env_chi

    def spy(env, chi, base_charges=None):
        pads.append(None if base_charges is None else tuple(base_charges))
        return real_pad(env, chi, base_charges=base_charges)

    monkeypatch.setattr(_opt, "pad_dense_env_chi", spy)
    g = _heisenberg_gate()
    A = {s: _sym_site(2 + i) for i, s in enumerate(checkerboard().sites)}
    sched = [(4, 2), (6, 5)]  # chi 4 for 2 steps, then chi 6

    from tenax.algorithms._ctm_tensor_convergence import _get_base_charges
    from tenax.algorithms._ctm_tensor_init import _build_double_layer_tensor

    # What an uninterrupted run pads with: the charges of the first site.
    expected = tuple(_get_base_charges(_build_double_layer_tensor(A["a"])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ck = str(tmp_path)
        optimize_gs_ad(g, A, _cfg(ck, steps=1, gs_chi_schedule_steps=sched))
        assert pads == []  # premise: the bump comes after the resume
        optimize_gs_ad(
            g, None, _cfg(ck, steps=3, resume=True, gs_chi_schedule_steps=sched)
        )
    assert pads and all(c == expected for c in pads), (pads, expected)
