"""Root-implicit AD against the default implicit AD, per L-BFGS step.

``ctm_ad_mode="root_implicit"`` (arXiv:2607.15030) and the default backward
on the same Heisenberg problem, the same simple-update start and the same
optimizer: L-BFGS with no line search and no metric preconditioner, since
the root-implicit path runs neither.  One case per process, so the peak RSS
is that case's own:

    JAX_PLATFORMS=cpu /usr/bin/time -v taskset -c 0-11 .venv/bin/python \\
      benchmarks/bench_root_implicit_ad.py --mode root_implicit \\
      --unit-cell 1x1 --size small --steps 10 --out OUT.json

The script times three calls of ``optimize_gs_ad`` in one process:

- ``cold_1step_s``: one step from a fresh process (compile + SU + CTM).
- ``warm_1step_s``: the same again, with the programs compiled.
- ``warm_Nstep_s``: ``1 + steps`` steps, compiled.

``per_step_s = (warm_Nstep_s - warm_1step_s) / steps`` is the steady cost of
one optimizer step (a forward CTM and a backward), with the SU start and the
first CTM taken out.  The same formula serves both unit cells, because
``return_history`` is 1x1-only on the default path.  ``gs_grad_norm_tol`` is
1e-300 (it must be positive), so no run stops early.

The cases are also registered in ``bench_ipeps_ad.py`` for
``python -m benchmarks.run --algorithm ipeps_ad``, which times a whole run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import resource
import sys
import time
import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from tenax import CTMConfig, iPEPSConfig, optimize_gs_ad  # noqa: E402
from tenax.algorithms.ipeps import (  # noqa: E402
    heisenberg_gate,
    sublattice_rotate_gate,
)

SIZES = {
    "small": {"D": 2, "chi": 8},
    "medium": {"D": 2, "chi": 16},
    "large": {"D": 3, "chi": 16},
}
MODES = ("default", "root_implicit")
UNIT_CELLS = ("1x1", "2site")


def make_case(mode: str, unit_cell: str, size: str, steps: int, dtype=jnp.float64):
    """The gate and config of one case; the A/B differs only in ``ctm_ad_mode``.

    ``dtype`` is the gate's dtype, so the benchmark registry's float32 cases
    (Metal) run the precision they report.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if unit_cell not in UNIT_CELLS:
        raise ValueError(f"unit_cell must be one of {UNIT_CELLS}, got {unit_cell!r}")
    p = SIZES[size]
    # SU 200 x 0.05 and conv_tol=1e-8: from SU 100 x 0.05 at conv_tol=1e-10
    # the default path's D=2 chi=16 CTM plateaued at sv_diff 3.4e-10 and
    # raised CTMNotConvergedError at step 1.
    # The 1x1 cell needs the sublattice-rotated gate to hold the Neel state;
    # the 2-site checkerboard takes the plain gate.
    gate = heisenberg_gate(dtype=dtype)
    if unit_cell == "1x1":
        gate = sublattice_rotate_gate(gate)
    ctm = CTMConfig(
        chi=p["chi"],
        max_iter=200,
        conv_tol=1e-8,
        ctm_ad_mode=None if mode == "default" else "root_implicit",
    )
    config = iPEPSConfig(
        max_bond_dim=p["D"],
        unit_cell=unit_cell,
        num_imaginary_steps=200,
        dt=0.05,
        su_init=True,
        gs_optimizer="lbfgs",
        gs_line_search=False,
        gs_metric_precond=False,
        gs_num_steps=steps,
        gs_grad_norm_tol=1e-300,
        ctm=ctm,
    )
    return gate, config


def _peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**3) if sys.platform == "darwin" else rss / (1024**2)


def _timed(gate, config):
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = optimize_gs_ad(gate, None, config)
    energy = float(out[2])
    return time.perf_counter() - t0, energy


def run_case(mode: str, unit_cell: str, size: str, steps: int) -> dict:
    gate, config = make_case(mode, unit_cell, size, steps)
    one = dataclasses.replace(config, gs_num_steps=1)
    many = dataclasses.replace(config, gs_num_steps=1 + steps)
    cold, e_one = _timed(gate, one)
    warm, _ = _timed(gate, one)
    warm_n, e_n = _timed(gate, many)
    return {
        "mode": mode,
        "unit_cell": unit_cell,
        "size": size,
        **SIZES[size],
        "steps": steps,
        "cold_1step_s": cold,
        "warm_1step_s": warm,
        "warm_Nstep_s": warm_n,
        "per_step_s": (warm_n - warm) / steps,
        "energy_after_1": e_one,
        "energy_after_N": e_n,
        "peak_rss_gb": _peak_rss_gb(),
        "jax_backend": jax.default_backend(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--unit-cell", choices=UNIT_CELLS, required=True)
    ap.add_argument("--size", choices=tuple(SIZES), required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = run_case(args.mode, args.unit_cell, args.size, args.steps)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
