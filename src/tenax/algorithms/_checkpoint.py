"""Checkpoint primitives for iPEPS AD long runs.

Serializes optimizer state to disk so a run can be resumed from a
mid-point after a crash, OOM, or manual interrupt.  The schema is a
flat dict (no dataclass) so adding new state fields is a forward-
compatible change: older checkpoints loaded by newer code simply
return ``None`` for missing keys, and the caller falls back to its
fresh-init default.

Two files are written per checkpoint path:

* ``ckpt.last.pkl`` — overwritten every K steps and at every
  chi-schedule stage boundary; this is what ``gs_resume=True``
  reloads.
* ``ckpt.best.pkl`` — overwritten only when the current energy beats
  the prior best-seen value; this is the snapshot the user typically
  wants to publish.

Writes are atomic: pickle goes to ``<path>.tmp`` first, then
``os.replace()`` swaps it into place.  A crash mid-write leaves the
previous good file intact.

Format: pickle (cloudpickle if available, otherwise stdlib pickle).
Pickle was chosen over HDF5 because the bundle contains dataclasses
(iPEPSConfig, CTMConfig), variable-length L-BFGS history, and
Tensor objects with nested structure that HDF5 cannot self-describe
without a brittle flatten/unflatten layer.  Recovery checkpoints are
Python-only and ephemeral, so the standard HDF5 selling points
(cross-language, partial loads, archival) do not apply.

Config-compatibility on resume is enforced by ``validate_config``:
fields that would silently corrupt the run (``max_bond_dim``,
``unit_cell``, ``gs_c4v``, hamiltonian shape) raise; everything else
is allowed to differ with a warning.
"""

from __future__ import annotations

import copy
import hashlib
import os
import pickle
import subprocess
import warnings
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

CHECKPOINT_SCHEMA_VERSION = 1


def gate_fingerprint(gate: Any) -> tuple[tuple[int, ...], str, str]:
    """Stable identifier for a Hamiltonian gate.

    Returns ``(shape, dtype_str, sha256_hex)``.  Used to detect a
    silent gate swap on resume: the checkpoint records the
    fingerprint of the gate it was optimized against, and
    ``_optimize_gs_ad_tensor_2site`` refuses to resume if the live
    gate hashes to a different value.

    Same shape + same bytes is treated as "same gate" even across
    JAX-vs-NumPy conversions: both go through ``np.asarray`` first.
    """
    arr = np.asarray(gate)
    return (
        tuple(arr.shape),
        str(arr.dtype),
        hashlib.sha256(arr.tobytes()).hexdigest(),
    )


def cg_gates_fingerprint(cg_gates: Any) -> tuple:
    """Stable identifier for a coarse-grained ``CGGates`` Hamiltonian.

    Hashes the array content + structure + parameterization MODE:
    ``(n_sites, map_fn is None, fp(h_intra),
    ((label, fp(arr)) for label, arr in sorted h_inter))`` where ``fp`` is
    :func:`gate_fingerprint`.

    The ``map_fn``/``init_fn`` callables themselves are intentionally NOT hashed
    (re-supplied by the live ``config`` on resume; two equivalent closures should
    still resume), but the ``map_fn is None`` *mode* IS included: it determines
    the optimizer parameter tree (``map_fn=None`` → a direct supersite tensor;
    ``map_fn`` set → a raw tuple of site tensors), so resuming a checkpoint whose
    saved params don't match the live parameterization would crash. Refuses a
    silent coarse-grained-gate OR parameterization-mode swap on resume.
    """
    inter = tuple(
        (label, gate_fingerprint(arr))
        for label, arr in sorted(cg_gates.h_inter.items())
    )
    return (
        int(cg_gates.n_sites),
        cg_gates.map_fn is None,
        gate_fingerprint(cg_gates.h_intra),
        inter,
    )


def _tenax_git_sha() -> str | None:
    """Return the tenax git SHA if discoverable, else ``None``.

    Best-effort identifier so a checkpoint file records which code
    version produced it.  Failure is non-fatal — the SHA is metadata,
    not load-bearing.
    """
    try:
        # Run from the tenax package directory so we resolve the
        # tenax repo's HEAD, not the caller's CWD.
        import tenax

        pkg_dir = os.path.dirname(os.path.abspath(tenax.__file__))
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=pkg_dir,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _config_to_dict(config: Any) -> dict:
    """Serialise an iPEPSConfig (dataclass tree) to a plain dict.

    Uses ``dataclasses.asdict`` which recurses into nested dataclasses
    (e.g. ``CTMConfig``) and returns a JSON-pickleable structure.

    A ``cg_gates=CGGates(...)`` field (1-site coarse-grained path) is
    replaced by a hashable array fingerprint before ``asdict`` recurses:
    ``CGGates`` holds ``jnp.ndarray`` fields plus ``map_fn`` / ``init_fn``
    callables, so a raw ``asdict`` produces an unpicklable dict and
    ``validate_config``'s dict-eq comparison would raise
    ``ValueError: truth value of an array...``.  The fingerprint keeps the
    snapshot picklable and comparable; the live ``cg_gates`` is re-supplied
    from ``config`` on resume.

    A ``unit_cell=Lattice(...)`` (multisite path, #1245) is replaced by
    ``_lattice_snapshot``: ``Lattice.neighbor_map`` is a
    ``MappingProxyType``, which ``asdict`` cannot deepcopy or pickle.  The
    snapshot keeps the site order, the bonds and the neighbour map, so
    ``validate_config`` refuses a resume on a different geometry
    (``unit_cell`` is a fatal field).
    """
    if is_dataclass(config):
        from dataclasses import replace as _dc_replace

        from tenax.core.lattice import Lattice

        snap = config
        cg = getattr(config, "cg_gates", None)
        if cg is not None:
            # cg_gates holds jnp.ndarray fields + callables (map_fn/init_fn):
            # asdict can't recurse it and validate_config's dict-eq would hit
            # "truth value of an array".  Replace it with a hashable array
            # fingerprint so the snapshot is picklable and comparable; the
            # live cg_gates is re-supplied from `config` on resume.
            snap = _dc_replace(
                snap, cg_gates=("__cg_gates_fp__", cg_gates_fingerprint(cg))
            )
        unit_cell = getattr(config, "unit_cell", None)
        if isinstance(unit_cell, Lattice):
            # Not ``replace``: that re-runs ``__post_init__``, which refuses a
            # unit_cell that is neither a name nor a Lattice.
            snap = copy.copy(snap)
            object.__setattr__(snap, "unit_cell", _lattice_snapshot(unit_cell))
        return asdict(snap)
    return dict(config)


def _lattice_snapshot(lattice: Any) -> tuple:
    """Return a picklable, comparable copy of a ``Lattice``'s geometry.

    The site order is kept: it fixes each site's coordinate and its slot in
    the optimizer's parameter tuple.  Each site's neighbour map is sorted by
    direction so that two equal maps always give equal snapshots.
    """
    return (
        "__lattice__",
        tuple(lattice.sites),
        tuple((b.site_i, b.site_j, b.direction) for b in lattice.bonds),
        tuple(
            (site, tuple(sorted(lattice.neighbor_map[site].items())))
            for site in lattice.sites
        ),
    )


def save_checkpoint(
    state: dict,
    path: str,
    *,
    is_best: bool = False,
) -> str:
    """Atomically write ``state`` to ``path`` as a pickle.

    Adds metadata (schema version, tenax SHA, timestamp) under the
    keys ``"schema_version"``, ``"tenax_sha"``, ``"timestamp"`` if
    they are not already present in ``state``.

    Args:
        state: Plain dict of state to serialise.  Values must be
            pickleable; JAX arrays are auto-handled by pickle.
        path: Directory that holds the checkpoint files.  Created if
            it does not exist.
        is_best: When ``True``, writes to ``ckpt.best.pkl``; otherwise
            writes to ``ckpt.last.pkl``.

    Returns:
        The absolute path of the file that was written.
    """
    os.makedirs(path, exist_ok=True)
    fname = "ckpt.best.pkl" if is_best else "ckpt.last.pkl"
    final_path = os.path.join(path, fname)
    tmp_path = final_path + ".tmp"

    bundle = dict(state)
    bundle.setdefault("schema_version", CHECKPOINT_SCHEMA_VERSION)
    bundle.setdefault("tenax_sha", _tenax_git_sha())
    bundle.setdefault(
        "timestamp",
        datetime.now(UTC).isoformat(timespec="seconds"),
    )

    with open(tmp_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, final_path)
    return final_path


def load_checkpoint(path: str, *, prefer_best: bool = False) -> dict | None:
    """Load a checkpoint from ``path``.

    Args:
        path: Directory that holds the checkpoint files.
        prefer_best: When ``True``, loads ``ckpt.best.pkl``; otherwise
            loads ``ckpt.last.pkl``.

    Returns:
        The bundled state dict, or ``None`` if no checkpoint file
        exists at ``path``.

    Raises:
        ValueError: If the file's ``schema_version`` is newer than
            ``CHECKPOINT_SCHEMA_VERSION`` (would be loaded under an
            unknown schema).
    """
    fname = "ckpt.best.pkl" if prefer_best else "ckpt.last.pkl"
    final_path = os.path.join(path, fname)
    if not os.path.isfile(final_path):
        return None

    with open(final_path, "rb") as f:
        bundle = pickle.load(f)

    version = bundle.get("schema_version", 0)
    if version > CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint at {final_path!r} has schema_version={version}, "
            f"but this tenax build supports up to "
            f"{CHECKPOINT_SCHEMA_VERSION}. Update tenax to load this "
            f"checkpoint."
        )
    return bundle


_FATAL_CONFIG_FIELDS = (
    "max_bond_dim",
    "unit_cell",
    "gs_c4v",
    "gs_implicit_ad",
    # The recipe decides which CTM fixed point the saved parameters were
    # optimized against (#794).
    "gs_recipe",
)

# Not compared: every first resume of a run flips it (#794).
_UNCOMPARED_CONFIG_FIELDS = ("gs_resume",)


def validate_config(saved_config: dict, current_config: Any) -> None:
    """Verify a fresh ``iPEPSConfig`` is compatible with a saved one.

    Fields whose change would silently corrupt the run
    (``max_bond_dim``, ``unit_cell``, ``gs_c4v``, ``gs_implicit_ad``,
    ``gs_recipe``) raise ``ValueError`` on mismatch.  A load-bearing field
    missing from the saved config (a checkpoint written before the field
    existed) cannot be compared, so it warns.  All other differences warn
    but proceed — this lets a user resume with a longer
    ``gs_num_steps`` or a different log interval without re-running
    from scratch.  ``gs_resume`` is not compared.

    Args:
        saved_config: The ``config`` dict that was pickled into the
            checkpoint (as produced by ``_config_to_dict``).
        current_config: The fresh ``iPEPSConfig`` instance the caller
            wants to resume with.
    """
    current_dict = _config_to_dict(current_config)
    fatal_diffs = []
    soft_diffs = []
    for k in saved_config.keys() | current_dict.keys():
        if k in _UNCOMPARED_CONFIG_FIELDS:
            continue
        if saved_config.get(k) != current_dict.get(k):
            if k in _FATAL_CONFIG_FIELDS and k in saved_config:
                fatal_diffs.append(
                    f"{k}: saved={saved_config.get(k)!r} -> "
                    f"current={current_dict.get(k)!r}"
                )
            else:
                soft_diffs.append(k)

    if fatal_diffs:
        raise ValueError(
            "Cannot resume: checkpoint config differs from current "
            "config on load-bearing fields:\n  - " + "\n  - ".join(fatal_diffs)
        )

    if soft_diffs:
        warnings.warn(
            "Resuming with config changes on non-fatal fields: "
            + ", ".join(sorted(soft_diffs))
            + ". The checkpoint will be loaded; current-config values "
            "take effect from the next step onward.",
            stacklevel=2,
        )


def checkpoint_exists(path: str | None, *, prefer_best: bool = False) -> bool:
    """Return ``True`` iff a checkpoint file exists at ``path``.

    Convenience for the resume guard in ``_optimize_gs_ad_*``.  A
    ``None`` path returns ``False`` (no checkpoint configured).
    """
    if path is None:
        return False
    fname = "ckpt.best.pkl" if prefer_best else "ckpt.last.pkl"
    return os.path.isfile(os.path.join(path, fname))
