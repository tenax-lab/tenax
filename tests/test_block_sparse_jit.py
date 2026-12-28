"""Block-sparse CPU programs compile without XLA's fusion pass.

On a SymmetricTensor CTM-AD backward program the CPU fusion pass is
superlinear: the D=3 U(1) ``dE/denv`` program compiled in 8569 s with it and
905 s without, and ran faster without it (see ``_block_sparse_jit``).  The
forward sweep is the other way round, so it keeps the fused pipeline.  These
tests pin the dispatch.  ``test_block_sparse_jit_numerics.py`` checks that
the two pipelines compute the same numbers; it compiles a real program
twice, so it is not in the ``core`` gate.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms import _block_sparse_jit
from tenax.algorithms._block_sparse_jit import block_sparse_jit
from tenax.algorithms._ctm_python_loop import _make_jit_ctm_step
from tenax.algorithms._ctm_tensor_convergence import CHECKERBOARD_NEIGHBORS
from tenax.algorithms.fermionic_ipeps import FPEPSConfig, _build_initial_fpeps_tensor
from tenax.algorithms.ipeps import heisenberg_u1sz_init_pair
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import FermionParity
from tenax.core.tensor import DenseTensor, SymmetricTensor

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    jax.default_backend() != "cpu", reason="the no-fusion variant is CPU-only"
)

# Below JAX 0.4.36 jax.jit has no compiler_options, so the two variants are
# one jit object and there is no dispatch to test.  Only the tests named here
# still run there.
_ANY_JAX = {"test_a_large_symmetric_call_compiles_on_this_jax"}


@pytest.fixture(autouse=True)
def _needs_compiler_options(request):
    if (
        not _block_sparse_jit.JIT_TAKES_COMPILER_OPTIONS
        and request.function.__name__ not in _ANY_JAX
    ):
        pytest.skip("jax.jit takes compiler_options from JAX 0.4.36")


# Tests that check the unfused variant was used need a JAX whose XLA accepts
# the option (0.6.0 on).  The fallback tests below run on every JAX.
needs_no_fusion = pytest.mark.skipif(
    not _block_sparse_jit.no_fusion_compiles(),
    reason="XLA here rejects xla_disable_hlo_passes (JAX 0.4.36-0.5.3)",
)


@pytest.fixture(scope="module")
def u1_pair():
    return heisenberg_u1sz_init_pair(D=2, key=jax.random.PRNGKey(0))


def _norm2(t):
    return sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(t))


@pytest.fixture
def any_size(monkeypatch):
    """Drop the size threshold, so the D=2 fixture dispatches as a large state."""
    monkeypatch.setattr(_block_sparse_jit, "NO_FUSION_MIN_SITE_BLOCKS", 1)


def _spy(f):
    """Record, in order, which variant of ``f`` each call runs.

    Not ``_cache_size()``: JAX's C++ jit cache is one LRU of 8192 entries for
    the whole process.  Eager ``jnp`` calls at many shapes fill it
    (``test_ad_utils.py`` does), and then a new jit's ``_cache_size()`` reads
    0 although the call ran: 11 tests here failed after that file (#1307).
    """
    calls = []
    for name in ("dense", "block_sparse"):
        real = getattr(f, name)

        def wrapper(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        setattr(f, name, wrapper)
    return calls


@needs_no_fusion
def test_a_symmetric_call_takes_the_no_fusion_variant(u1_pair, any_size):
    f = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(f)
    A, _ = u1_pair
    f(A)
    assert calls == ["block_sparse"]


def test_a_small_symmetric_state_keeps_the_default_pipeline(u1_pair):
    """A D=2 U(1) 2-site state (10 blocks): fusion still wins there."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    A, B = u1_pair
    assert (
        max(len(A.blocks), len(B.blocks)) < _block_sparse_jit.NO_FUSION_MIN_SITE_BLOCKS
    )
    f(A, B)
    assert calls == ["dense"]


@needs_no_fusion
def test_a_d3_graded_state_takes_the_no_fusion_variant():
    """A D=3 fermionic site has 16 blocks, under the block threshold, but its
    ``dE/denv`` runs 2.4x faster unfused (26.3 ms against 10.9 ms)."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    cfg = FPEPSConfig(D=3)
    A = _build_initial_fpeps_tensor(cfg, jax.random.PRNGKey(0))
    B = _build_initial_fpeps_tensor(cfg, jax.random.PRNGKey(1))
    assert (
        max(len(A.blocks), len(B.blocks)) < _block_sparse_jit.NO_FUSION_MIN_SITE_BLOCKS
    )
    f(A, B)
    assert calls == ["block_sparse"]


@pytest.fixture(scope="module")
def d3_fermion_pair():
    cfg = FPEPSConfig(D=3)
    return (
        _build_initial_fpeps_tensor(cfg, jax.random.PRNGKey(0)),
        _build_initial_fpeps_tensor(cfg, jax.random.PRNGKey(1)),
    )


@pytest.fixture
def gpu_default(monkeypatch):
    """Report a GPU default backend, as in a process with CPU and GPU."""
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")


@needs_no_fusion
def test_a_call_pinned_to_cpu_by_default_device_goes_unfused(
    d3_fermion_pair, gpu_default
):
    """The decision follows where the call runs, not the process default."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    with jax.default_device(jax.devices("cpu")[0]):
        f(*d3_fermion_pair)
    assert calls == ["block_sparse"]


@needs_no_fusion
def test_a_call_on_committed_cpu_arrays_goes_unfused(d3_fermion_pair, gpu_default):
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    A, B = jax.device_put(d3_fermion_pair, jax.devices("cpu")[0])
    f(A, B)
    assert calls == ["block_sparse"]


@needs_no_fusion
@pytest.mark.filterwarnings("ignore:backend and device argument on jit is deprecated")
@pytest.mark.parametrize("pin", ["device", "backend"])
def test_a_jit_pinned_to_cpu_goes_unfused(d3_fermion_pair, gpu_default, pin):
    value = jax.devices("cpu")[0] if pin == "device" else "cpu"
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b), **{pin: value})
    calls = _spy(f)
    f(*d3_fermion_pair)
    assert calls == ["block_sparse"]


def test_an_unpinned_call_follows_the_default_backend(d3_fermion_pair, gpu_default):
    """With nothing pinned, a GPU default keeps the default pipeline."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    f(*d3_fermion_pair)
    assert calls == ["dense"]


def test_a_d2_cell_of_any_size_keeps_the_default_pipeline():
    """Blocks are counted per site: three D=2 parity sites (48 blocks in all)
    stay fused, as every D=2 measurement favours fusion."""
    cfg = FPEPSConfig(D=2)
    sites = [_build_initial_fpeps_tensor(cfg, jax.random.PRNGKey(k)) for k in range(3)]
    assert sum(len(t.blocks) for t in sites) >= 40
    f = block_sparse_jit(lambda *ts: sum(_norm2(t) for t in ts))
    calls = _spy(f)
    f(*sites)
    assert calls == ["dense"]


def test_without_the_bond_dim_test_a_d3_graded_state_keeps_fusion(d3_fermion_pair):
    """``by_bond_dim=False`` is for programs that are only the sweep VJP,
    which compiles faster fused for graded states at every D measured."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b), by_bond_dim=False)
    calls = _spy(f)
    f(*d3_fermion_pair)
    assert calls == ["dense"]


@needs_no_fusion
def test_without_the_bond_dim_test_a_many_sector_u1_state_goes_unfused():
    """A D=3 U(1) site has 35 blocks; its sweep VJP is faster unfused."""
    A, B = heisenberg_u1sz_init_pair(D=3, key=jax.random.PRNGKey(0))
    assert len(A.blocks) >= _block_sparse_jit.NO_FUSION_MIN_SITE_BLOCKS
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b), by_bond_dim=False)
    calls = _spy(f)
    f(A, B)
    assert calls == ["block_sparse"]


def test_a_large_physical_leg_alone_keeps_the_default_pipeline():
    """Only the virtual legs count: D=2 with a 3-dim physical leg stays fused."""
    sym = FermionParity()
    virt = np.array([0, 1], dtype=np.int32)
    indices = tuple(
        TensorIndex.from_charges(sym, virt, flow, label=label)
        for label, flow in (
            ("u", FlowDirection.OUT),
            ("d", FlowDirection.IN),
            ("l", FlowDirection.OUT),
            ("r", FlowDirection.IN),
        )
    ) + (
        TensorIndex.from_charges(
            sym, np.array([0, 1, 1], dtype=np.int32), FlowDirection.IN, label="phys"
        ),
    )
    A = SymmetricTensor.random_normal(indices, jax.random.PRNGKey(0))
    f = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(f)
    f(A)
    assert calls == ["dense"]


def test_a_dense_call_keeps_the_default_pipeline(u1_pair, any_size):
    f = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(f)
    A, _ = u1_pair
    f(DenseTensor(A.todense(), A.indices))
    f(jnp.ones(3))
    assert calls == ["dense", "dense"]


def test_a_call_inside_another_trace_takes_the_default_variant(u1_pair, any_size):
    """JAX refuses ``compiler_options`` on a nested jit, so under an outer
    ``jax.jit`` or ``jax.grad`` the inner call must not ask for them."""
    f = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(f)
    A, _ = u1_pair
    outer = float(jax.jit(f)(A))
    g = jax.grad(lambda t: f(t))(A)
    assert np.isclose(outer, float(_norm2(A)))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(g))
    assert calls and "block_sparse" not in calls


def test_a_closure_inside_an_outer_jit_takes_the_default_variant(u1_pair, any_size):
    """An outer ``jax.jit`` that closes over a concrete tensor passes no
    tracer in, so the check reads the trace state, not the arguments."""
    f = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(f)
    A, _ = u1_pair
    out = jax.jit(lambda x: f(A) + x)(1.0)
    assert np.isclose(float(out), float(_norm2(A)) + 1.0)
    assert calls and "block_sparse" not in calls


@needs_no_fusion
def test_a_custom_vjp_backward_takes_the_no_fusion_variant(u1_pair, any_size):
    """The implicit-AD backward programs run inside a ``custom_vjp`` backward.
    ``jax.grad`` calls it outside any trace, so it gets the unfused variant."""
    inner = block_sparse_jit(lambda t: _norm2(t))
    calls = _spy(inner)

    @jax.custom_vjp
    def energy(t):
        return _norm2(t)

    def fwd(t):
        return _norm2(t), t

    def bwd(t, g):
        inner(t)
        return (jax.tree.map(lambda x: 2 * g * x, t),)

    energy.defvjp(fwd, bwd)
    A, _ = u1_pair
    jax.grad(energy)(A)
    assert calls == ["block_sparse"]


def test_without_compiler_options_every_call_keeps_the_default(
    u1_pair, any_size, monkeypatch
):
    """JAX 0.4.30-0.4.35 have no ``compiler_options`` on ``jax.jit``."""
    monkeypatch.setattr(_block_sparse_jit, "JIT_TAKES_COMPILER_OPTIONS", False)
    f = block_sparse_jit(lambda t: _norm2(t))
    assert f.block_sparse is f.dense
    calls = _spy(f)
    A, _ = u1_pair
    f(A)
    assert calls == ["dense"]


def test_static_argnames_pass_through(u1_pair):
    @block_sparse_jit(static_argnames=("k",))
    def f(t, *, k):
        return k * _norm2(t)

    A, _ = u1_pair
    np.testing.assert_allclose(float(f(A, k=3)), 3 * float(_norm2(A)), rtol=1e-14)


def test_the_forward_sweep_keeps_the_fused_pipeline():
    """Fusion helps the forward sweep at every size measured: the D=3 U(1)
    chi=9 sweep (225k StableHLO ops) compiled in 145 s fused and 517 s
    unfused, and ran 15.9 ms against 19.8 ms."""
    step = _make_jit_ctm_step(CHECKERBOARD_NEIGHBORS, "2x2")
    assert not hasattr(step, "block_sparse")


@pytest.fixture
def fresh_probe(monkeypatch):
    """Forget the cached probe result, so the next large call probes again."""
    monkeypatch.setattr(_block_sparse_jit, "_NO_FUSION_COMPILES", None)


def test_a_large_symmetric_call_compiles_on_this_jax(d3_fermion_pair):
    """On every JAX, whichever variant it picks: on 0.4.36-0.5.3 the unfused
    one used to raise a protobuf RuntimeError."""
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    out = f(*d3_fermion_pair)
    assert np.isfinite(float(out))


def test_a_rejected_fusion_option_falls_back_to_the_default(
    d3_fermion_pair, fresh_probe, monkeypatch
):
    """An option XLA rejects at compile time, as 0.4.36-0.5.3 reject the
    real one, must leave every call on the default pipeline."""
    monkeypatch.setattr(
        _block_sparse_jit, "BLOCK_SPARSE_COMPILER_OPTIONS", {"xla_not_an_option": "x"}
    )
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    calls = _spy(f)
    out = f(*d3_fermion_pair)
    assert np.isfinite(float(out))
    assert calls == ["dense"]
    assert _block_sparse_jit.no_fusion_compiles() is False


def test_the_probe_runs_once(d3_fermion_pair, fresh_probe, monkeypatch):
    calls = []
    real = _block_sparse_jit._probe_no_fusion
    monkeypatch.setattr(
        _block_sparse_jit, "_probe_no_fusion", lambda: calls.append(1) or real()
    )
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    f(*d3_fermion_pair)
    f(*d3_fermion_pair)
    assert len(calls) == 1


def test_a_small_call_does_not_probe(u1_pair, fresh_probe, monkeypatch):
    """The probe compiles a program; D=2 calls, which keep fusion anyway, must
    not pay for it."""
    monkeypatch.setattr(
        _block_sparse_jit, "_probe_no_fusion", lambda: pytest.fail("probed")
    )
    f = block_sparse_jit(lambda a, b: _norm2(a) + _norm2(b))
    f(*u1_pair)
