"""C4v root-implicit AD against the c4v_reference backward, per gradient.

The C4v engine of arXiv:2607.15030 §III (``_ctm_c4v_root_implicit``) has no
``ctm_ad_mode``, so this script calls its entry point directly and times it
against ``jax.value_and_grad`` of the loss that
``optimize_gs_ad(ctm_ad_mode="c4v_reference")`` differentiates (Francuz et
al., a fixed-point backward through the truncated eigh).  Both run on the
same C4v-symmetric state, the sublattice-rotated Heisenberg gate, the same
chi and the same forward tolerance.

Two steps, one process each:

    # 1. the state: random C4v start, a few c4v_reference L-BFGS steps
    JAX_PLATFORMS=cpu .venv/bin/python benchmarks/bench_c4v_root_implicit.py \\
      state --D 3 --out A_D3.npy
    # 2. one mode on that state
    JAX_PLATFORMS=cpu /usr/bin/time -v .venv/bin/python \\
      benchmarks/bench_c4v_root_implicit.py time --state A_D3.npy \\
      --mode root --chi 16 --out OUT.json

``time`` evaluates the energy and gradient ``1 + repeats`` times: the first
call includes compilation (``cold_s``), the median of the rest is the steady
cost (``grad_s``).  It also writes the gradient, so the two modes can be
compared entry by entry (``compare``).  The paper times only the gradient's
linear solve; this times the whole gradient, forward CTM included, which is
what an optimizer step pays.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tenax import CTMConfig, iPEPSConfig, optimize_gs_ad  # noqa: E402
from tenax.algorithms._ctm_c4v_root_implicit import (  # noqa: E402
    c4v_root_implicit_energy_and_grad,
)
from tenax.algorithms._ctm_tensor_c4v import _c4v_to_full_env  # noqa: E402
from tenax.algorithms._ctm_tensor_c4v_reference_ad import (  # noqa: E402
    ctm_tensor_c4v_reference_converge_reduced,
)
from tenax.algorithms._ctm_tensor_energy import (  # noqa: E402
    compute_energy_ctm_tensor,
)
from tenax.algorithms.ipeps import (  # noqa: E402
    _wrap_as_dense_tensor,
    heisenberg_gate,
    sublattice_rotate_gate,
)

CONV_TOL = 1e-10
MAX_ITER = 200


def _gate():
    return sublattice_rotate_gate(heisenberg_gate())


def _reference_ctm(chi: int) -> CTMConfig:
    # As benchmarks/bench_ipeps_ad.py runs c4v_reference.
    return CTMConfig(
        chi=chi,
        max_iter=MAX_ITER,
        conv_tol=CONV_TOL,
        ctm_ad_mode="c4v_reference",
        adjoint_solver="bicgstab",
        adjoint_maxiter=200,
        adjoint_tol=1e-5,
        adjoint_tikhonov=1e-3,
    )


def _peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**3) if sys.platform == "darwin" else rss / (1024**2)


def make_state(D: int, steps: int, chi: int, seed: int) -> np.ndarray:
    """A moderately optimised C4v state, as the paper benchmarks on."""
    config = iPEPSConfig(
        max_bond_dim=D,
        ctm=_reference_ctm(chi),
        gs_optimizer="lbfgs",
        gs_num_steps=steps,
        gs_implicit_ad=True,
        gs_c4v=True,
        su_init=False,
    )
    # optimize_gs_ad projects A_init onto the C4v basis before the first step.
    A0 = np.random.default_rng(seed).standard_normal((D, D, D, D, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        A, _env, _E = optimize_gs_ad(_gate(), _wrap_as_dense_tensor(A0), config)
    data = np.asarray(A.todense())
    return data / np.linalg.norm(data)


def _grad_fn(mode: str, chi: int, A_tmpl):
    gate = _gate()
    if mode == "root":

        def f(data):
            A = _wrap_as_dense_tensor(data)
            return c4v_root_implicit_energy_and_grad(
                A, gate, chi=chi, max_iter=MAX_ITER, conv_tol=CONV_TOL
            )

        return f
    cfg = _reference_ctm(chi)

    def loss(data):
        A = _wrap_as_dense_tensor(data)
        C, T = ctm_tensor_c4v_reference_converge_reduced(A, cfg)
        return compute_energy_ctm_tensor(A, _c4v_to_full_env(C, T), gate)

    vg = jax.value_and_grad(loss)
    return vg


def time_mode(state: np.ndarray, mode: str, chi: int, repeats: int):
    data = jnp.asarray(state)
    f = _grad_fn(mode, chi, data)
    times = []
    out = None
    for _ in range(1 + repeats):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e, g = f(data)
        g = np.asarray(jax.block_until_ready(g))
        times.append(time.perf_counter() - t0)
        out = (float(np.real(e)), g)
    return {
        "mode": mode,
        "D": int(state.shape[0]),
        "chi": chi,
        "cold_s": times[0],
        "grad_s": statistics.median(times[1:]),
        "grad_s_all": times[1:],
        "energy": out[0],
        "grad_norm": float(np.linalg.norm(out[1])),
        "peak_rss_gb": _peak_rss_gb(),
    }, out[1]


def fd_check(state: np.ndarray, chi: int, h: float, grad_jsons: list[str]) -> dict:
    """Central FD of the energy along one fixed random C4v direction.

    The direction is C4v-projected: a gradient's components that break C4v
    are not defined by a C4v environment, and the optimizer projects them
    away.  The energy is ``c4v_root_implicit_energy``'s forward; the
    reference forward gives the same FD (measured at D=2, chi=8: both
    0.0246170).
    """
    from tenax.algorithms._ctm_c4v_root_implicit import c4v_root_implicit_energy
    from tenax.algorithms.ipeps import (
        build_c4v_basis,
        c4v_coeffs_from_tensor,
        c4v_tensor_from_coeffs,
    )

    D = state.shape[0]
    basis = jnp.array(build_c4v_basis(D, state.shape[-1]))

    def proj(X):
        coeffs = c4v_coeffs_from_tensor(jnp.asarray(X), basis)
        return np.asarray(c4v_tensor_from_coeffs(coeffs, basis, state.shape))

    v = np.array(proj(np.random.default_rng(1).standard_normal(state.shape)))
    v = v / np.linalg.norm(v)
    gate = _gate()

    def energy(X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = c4v_root_implicit_energy(
                _wrap_as_dense_tensor(jnp.asarray(X)),
                gate,
                chi=chi,
                max_iter=MAX_ITER,
                conv_tol=CONV_TOL,
            )
        return float(np.real(e))

    fd = (energy(state + h * v) - energy(state - h * v)) / (2 * h)
    out = {"D": D, "chi": chi, "h": h, "fd": fd}
    for path in grad_jsons:
        g = np.load(path.removesuffix(".json") + "_grad.npy")
        gv = float(np.sum(g * v))
        mode = json.load(open(path))["mode"]
        out[f"{mode}_gv"] = gv
        out[f"{mode}_rel_err"] = abs(gv - fd) / abs(fd)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("state")
    s.add_argument("--D", type=int, required=True)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--chi", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    t = sub.add_parser("time")
    t.add_argument("--state", required=True)
    t.add_argument("--mode", choices=("root", "reference"), required=True)
    t.add_argument("--chi", type=int, required=True)
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    fd = sub.add_parser("fd")
    fd.add_argument("--state", required=True)
    fd.add_argument("--chi", type=int, required=True)
    fd.add_argument("--h", type=float, default=1e-4)
    fd.add_argument("grads", nargs="+")
    args = ap.parse_args(argv)

    if args.cmd == "state":
        np.save(args.out, make_state(args.D, args.steps, args.chi, args.seed))
        return 0
    if args.cmd == "time":
        res, g = time_mode(np.load(args.state), args.mode, args.chi, args.repeats)
        np.save(args.out.removesuffix(".json") + "_grad.npy", g)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res))
        return 0
    if args.cmd == "fd":
        print(json.dumps(fd_check(np.load(args.state), args.chi, args.h, args.grads)))
        return 0
    ga = np.load(args.a.removesuffix(".json") + "_grad.npy")
    gb = np.load(args.b.removesuffix(".json") + "_grad.npy")
    print(
        json.dumps(
            {"rel_grad_diff": float(np.linalg.norm(ga - gb) / np.linalg.norm(gb))}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
