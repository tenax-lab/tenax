"""Tensor network algorithms: DMRG, iDMRG, TRG, HOTRG, iPEPS.

Algorithm modules are loaded lazily on first access.

``tenax.algorithms.dmrg``, ``hotrg``, ``idmrg``, ``ipeps`` and ``trg`` are
the submodules, not their functions (#1202).  Get the functions from the top
level, for example ``tenax.dmrg``, or from the submodule, for example
``tenax.algorithms.dmrg.dmrg``.
"""

# Mapping from public name to (module, attribute)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "ctm_multisite": ("tenax.algorithms._ctm_tensor_convergence", "ctm_multisite"),
    "AutoMPO": ("tenax.algorithms.auto_mpo", "AutoMPO"),
    "HamiltonianTerm": ("tenax.algorithms.auto_mpo", "HamiltonianTerm"),
    "build_auto_mpo": ("tenax.algorithms.auto_mpo", "build_auto_mpo"),
    "spin_half_ops": ("tenax.algorithms.auto_mpo", "spin_half_ops"),
    "spin_one_ops": ("tenax.algorithms.auto_mpo", "spin_one_ops"),
    "DMRGConfig": ("tenax.algorithms.dmrg", "DMRGConfig"),
    "DMRGResult": ("tenax.algorithms.dmrg", "DMRGResult"),
    "build_mpo_heisenberg": ("tenax.algorithms.dmrg", "build_mpo_heisenberg"),
    "build_random_mps": ("tenax.algorithms.dmrg", "build_random_mps"),
    "FPEPSConfig": ("tenax.algorithms.fermionic_ipeps", "FPEPSConfig"),
    "fpeps": ("tenax.algorithms.fermionic_ipeps", "fpeps"),
    "spinless_fermion_gate": (
        "tenax.algorithms.fermionic_ipeps",
        "spinless_fermion_gate",
    ),
    "sublattice_gap": ("tenax.algorithms.fermionic_ipeps", "sublattice_gap"),
    "HOTRGConfig": ("tenax.algorithms.hotrg", "HOTRGConfig"),
    "build_bulk_mpo_heisenberg": (
        "tenax.algorithms.idmrg",
        "build_bulk_mpo_heisenberg",
    ),
    "build_bulk_mpo_heisenberg_cylinder": (
        "tenax.algorithms.idmrg",
        "build_bulk_mpo_heisenberg_cylinder",
    ),
    "iDMRGConfig": ("tenax.algorithms.idmrg", "iDMRGConfig"),
    "iDMRGResult": ("tenax.algorithms.idmrg", "iDMRGResult"),
    "itebd_groundstate": ("tenax.algorithms.itebd", "itebd_groundstate"),
    "heisenberg_2site_h": ("tenax.algorithms.itebd", "heisenberg_2site_h"),
    "itebd_groundstate_hastings": (
        "tenax.algorithms.itebd",
        "itebd_groundstate_hastings",
    ),
    "ITEBDStateLeft": ("tenax.algorithms.itebd", "ITEBDStateLeft"),
    "heisenberg_gate": ("tenax.algorithms.ipeps", "heisenberg_gate"),
    "xxz_gate": ("tenax.algorithms.ipeps", "xxz_gate"),
    "BPGaugeInfo": ("tenax.algorithms.ipeps_bp_gauge", "BPGaugeInfo"),
    "BondWeights": ("tenax.algorithms.ipeps_bp_gauge", "BondWeights"),
    "bp_gauge_checkerboard": (
        "tenax.algorithms.ipeps_bp_gauge",
        "bp_gauge_checkerboard",
    ),
    "iPEPSConfig": ("tenax.algorithms.ipeps_config", "iPEPSConfig"),
    "CTMConfig": ("tenax.algorithms.ipeps_config", "CTMConfig"),
    "CTMEnvironment": ("tenax.algorithms.ipeps_config", "CTMEnvironment"),
    "SplitCTMEnvironment": ("tenax.algorithms.ipeps_config", "SplitCTMEnvironment"),
    "ctm": ("tenax.algorithms.ipeps_ctm", "ctm"),
    "ctm_2site": ("tenax.algorithms.ipeps_ctm", "ctm_2site"),
    "ctm_split": ("tenax.algorithms.ipeps_ctm", "ctm_split"),
    # Honeycomb CTM (native rank-4, 6-corner, 3-direction, 2-sublattice)
    "honeycomb_ctm_energy_implicit": (
        "tenax.algorithms.honeycomb_ctm",
        "honeycomb_ctm_energy_implicit",
    ),
    "honeycomb_ctm_run": (
        "tenax.algorithms.honeycomb_ctm",
        "honeycomb_ctm_run",
    ),
    "HoneycombCTMEnv": (
        "tenax.algorithms.honeycomb_ctm",
        "HoneycombCTMEnv",
    ),
    "HoneycombConvergeInfo": (
        "tenax.algorithms.honeycomb_ctm",
        "HoneycombConvergeInfo",
    ),
    "initialize_honeycomb_env": (
        "tenax.algorithms.honeycomb_ctm",
        "initialize_honeycomb_env",
    ),
    "compute_honeycomb_energy": (
        "tenax.algorithms.honeycomb_ctm",
        "compute_honeycomb_energy",
    ),
    "compute_honeycomb_triangle_energy": (
        "tenax.algorithms.honeycomb_ctm",
        "compute_honeycomb_triangle_energy",
    ),
    "HONEYCOMB_NEIGHBORS": (
        "tenax.algorithms.honeycomb_ctm",
        "HONEYCOMB_NEIGHBORS",
    ),
    "HONEYCOMB_DIRECTIONS": (
        "tenax.algorithms.honeycomb_ctm",
        "HONEYCOMB_DIRECTIONS",
    ),
    "ExcitationConfig": ("tenax.algorithms.ipeps_excitations", "ExcitationConfig"),
    "SpectrumConfig": ("tenax.algorithms.ipeps_excitations", "SpectrumConfig"),
    "SpectrumResult": ("tenax.algorithms.ipeps_excitations", "SpectrumResult"),
    "compute_spectrum": ("tenax.algorithms.ipeps_excitations", "compute_spectrum"),
    "spectral_function": ("tenax.algorithms.ipeps_excitations", "spectral_function"),
    "ExcitationResult": ("tenax.algorithms.ipeps_excitations", "ExcitationResult"),
    "compute_excitations": (
        "tenax.algorithms.ipeps_excitations",
        "compute_excitations",
    ),
    "make_momentum_path": ("tenax.algorithms.ipeps_excitations", "make_momentum_path"),
    "optimize_gs_ad": ("tenax.algorithms.ipeps_optimize", "optimize_gs_ad"),
    "compute_energy_ctm_2site": (
        "tenax.algorithms.ipeps_rdm",
        "compute_energy_ctm_2site",
    ),
    "compute_energy_split_ctm": (
        "tenax.algorithms.ipeps_rdm",
        "compute_energy_split_ctm",
    ),
    "TRGConfig": ("tenax.algorithms.trg", "TRGConfig"),
    "compute_ising_tensor": ("tenax.algorithms.trg", "compute_ising_tensor"),
    "compute_potts_tensor": ("tenax.algorithms.trg", "compute_potts_tensor"),
    "ising_free_energy_exact": ("tenax.algorithms.trg", "ising_free_energy_exact"),
    "potts_critical_beta": ("tenax.algorithms.trg", "potts_critical_beta"),
    # pess (kagome iPESS)
    "IPESSState": ("tenax.algorithms.pess", "IPESSState"),
    "kagome_triangle_xxz_hamiltonian": (
        "tenax.algorithms.pess",
        "kagome_triangle_xxz_hamiltonian",
    ),
    "kagome_xxz_pess_cg_gates": (
        "tenax.algorithms.pess",
        "kagome_xxz_pess_cg_gates",
    ),
    "pess_simple_update": ("tenax.algorithms.pess", "pess_simple_update"),
    "pess_to_kagome_supersite": (
        "tenax.algorithms.pess",
        "pess_to_kagome_supersite",
    ),
    "pess_to_kagome_supersite_exact": (
        "tenax.algorithms.pess",
        "pess_to_kagome_supersite_exact",
    ),
    "kagome_xxz_pess_cg_gates_exact": (
        "tenax.algorithms.pess",
        "kagome_xxz_pess_cg_gates_exact",
    ),
    "pess_to_kagome_3site_multisite": (
        "tenax.algorithms.pess",
        "pess_to_kagome_3site_multisite",
    ),
    "build_pess_loss": ("tenax.algorithms.pess_optimize", "build_pess_loss"),
    "build_pess_loss_exact": (
        "tenax.algorithms.pess_optimize",
        "build_pess_loss_exact",
    ),
    "build_pess_loss_3site_multisite": (
        "tenax.algorithms.pess_optimize",
        "build_pess_loss_3site_multisite",
    ),
    "optimize_pess_ad": ("tenax.algorithms.pess_optimize", "optimize_pess_ad"),
    "optimize_pess_3site_multisite_ad": (
        "tenax.algorithms.pess_optimize",
        "optimize_pess_3site_multisite_ad",
    ),
}


# Submodules whose name is also the name of their main function.  They are
# not in ``_LAZY_IMPORTS`` or ``__all__``: ``tenax.algorithms.<name>`` is
# always the submodule, whatever the import order (#1202).  Get the function
# from ``tenax.<name>`` or ``tenax.algorithms.<name>.<name>``.
_SAME_NAME_SUBMODULES = frozenset({"dmrg", "hotrg", "idmrg", "ipeps", "trg"})


def __getattr__(name: str):
    if name in _SAME_NAME_SUBMODULES:
        import importlib

        return importlib.import_module(f"tenax.algorithms.{name}")
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        import importlib

        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'tenax.algorithms' has no attribute {name!r}")


def __dir__():
    return list(__all__)


__all__ = [
    # AutoMPO
    "AutoMPO",
    "HamiltonianTerm",
    "build_auto_mpo",
    "spin_half_ops",
    "spin_one_ops",
    # DMRG
    "DMRGConfig",
    "DMRGResult",
    "build_mpo_heisenberg",
    "build_random_mps",
    # iDMRG
    "iDMRGConfig",
    "iDMRGResult",
    "build_bulk_mpo_heisenberg",
    "build_bulk_mpo_heisenberg_cylinder",
    # iTEBD
    "itebd_groundstate",
    "heisenberg_2site_h",
    "itebd_groundstate_hastings",
    "ITEBDStateLeft",
    # TRG
    "TRGConfig",
    "compute_ising_tensor",
    "compute_potts_tensor",
    "ising_free_energy_exact",
    "potts_critical_beta",
    # HOTRG
    "HOTRGConfig",
    # iPEPS
    "iPEPSConfig",
    "CTMConfig",
    "CTMEnvironment",
    "heisenberg_gate",
    "xxz_gate",
    "bp_gauge_checkerboard",
    "BondWeights",
    "BPGaugeInfo",
    "ctm",
    "ctm_2site",
    "SplitCTMEnvironment",
    "compute_energy_ctm_2site",
    "compute_energy_split_ctm",
    "ctm_split",
    "optimize_gs_ad",
    # CTM multisite
    "ctm_multisite",
    # Honeycomb CTM
    "honeycomb_ctm_energy_implicit",
    "honeycomb_ctm_run",
    "HoneycombCTMEnv",
    "HoneycombConvergeInfo",
    "initialize_honeycomb_env",
    "compute_honeycomb_energy",
    "compute_honeycomb_triangle_energy",
    "HONEYCOMB_NEIGHBORS",
    "HONEYCOMB_DIRECTIONS",
    # fPEPS (fermionic iPEPS)
    "FPEPSConfig",
    "fpeps",
    "spinless_fermion_gate",
    "sublattice_gap",
    # iPEPS Excitations
    "ExcitationConfig",
    "ExcitationResult",
    "compute_excitations",
    "SpectrumConfig",
    "SpectrumResult",
    "compute_spectrum",
    "spectral_function",
    "make_momentum_path",
    # pess (kagome iPESS)
    "IPESSState",
    "kagome_triangle_xxz_hamiltonian",
    "kagome_xxz_pess_cg_gates",
    "pess_simple_update",
    "pess_to_kagome_supersite",
    "pess_to_kagome_supersite_exact",
    "kagome_xxz_pess_cg_gates_exact",
    "build_pess_loss",
    "build_pess_loss_exact",
    "optimize_pess_ad",
]
