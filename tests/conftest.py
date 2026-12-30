"""Shared fixtures for the Tenax test suite."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry, ZnSymmetry
from tenax.core.tensor import DenseTensor, SymmetricTensor

# ------------------------------------------------------------------ #
# Auto-apply markers based on test file name                           #
# ------------------------------------------------------------------ #

_FILE_MARKERS = {
    "test_eps_t_blindness_727.py": "core",
    "test_gs_recipe_explicit_rejection_755.py": "core",
    # #1059 finding 27: metric preconditioning dropped for fermions; spies.
    "test_metric_precond_fermions_1059.py": "core",
    # #1059 finding 1: optimize_fpeps_ad dispatch; spies on the branch
    # targets, so no tensor work.
    "test_fpeps_ad_dispatch_1059.py": "core",
    # #1059 findings 2 and 3 + fermionic gate on non-fermionic sites: the
    # refusals fire before any tensor work, and the branch targets are spies.
    "test_fermionic_refusals_1059.py": "core",
    # dense_rdm refuses a fermionic bra leg that flows IN (#1297).  Tiny
    # rank-2 and rank-4 tensors, well under a second.
    "test_dense_rdm_flow.py": "core",
    # Eager-CTM jit helper: pure mechanism (jit only for concrete inputs), no CTM.
    "test_ctm_eager_jit.py": "core",
    "test_ctm_eager_sweep_jit.py": "algorithm",
    # compute_spectrum: raw-array contractions and second derivatives at D=2,
    # chi=10, on a few columns (about 5 min for both files on 12 cores).
    "test_ipeps_spectrum_contractions.py": "core",
    "test_ipeps_spectrum.py": "core",
    # Full D=2 spectra; each test carries an explicit ``slow``.
    "test_ipeps_spectrum_full.py": "algorithm",
    # gate_nnn in compute_spectrum: the mixed diagonal RDM at D=2, chi=10.
    "test_ipeps_spectrum_nnn.py": "core",
    # The benchmark's state parser and U(1) scan: no CTM.
    "test_ipeps_spectrum_benchmark.py": "core",
    "test_tensor.py": "core",
    "test_inner_by_label.py": "core",
    "test_dense_svd_gpu_algorithm.py": "core",
    # CPU gesdd -> gesvd fallback: faked failures + one 54x54 matrix.
    "test_cpu_svd_gesdd_fallback.py": "core",
    "test_ctm_normalize_maxabs_kink.py": "core",
    # PR #986 Phase 1: the swap-gate primitive.  Pure block-metadata sign
    # tests, no CTM, ~1s; the graded-transpose cross-check is the mutation
    # anchor for the fermionic CTM-AD reform's build-time statistics.
    "test_swap_gate.py": "core",
    "test_index.py": "core",
    "test_symmetry.py": "core",
    "test_contraction.py": "core",
    "test_network.py": "core",
    "test_netfile.py": "core",
    "test_fermionic.py": "core",
    # The exact fermionic reference (#1037).  2x2 cases only (~6 s); the 2x3
    # cases carry an explicit ``slow`` and so withhold this marker.
    "test_fermionic_fock_oracle.py": "core",
    "test_graded_contract.py": "core",
    "test_graded_contract_oracle.py": "core",
    "test_graded_double_layer.py": "core",
    "test_graded_ctm.py": "core",
    "test_graded_simple_update.py": "core",
    "test_dmrg.py": "algorithm",
    "test_layout_helpers.py": "core",  # ~6 s
    "test_symmetric_layout_seed.py": "algorithm",  # ~1100 s CPU cold cache (1500 before the 2026-10-26 trim)
    "test_symmetric_ad_validation_guards.py": "core",  # 2 tests ~28 s CPU
    # FD tests are @slow (~16 min GPU, both cases); the regime guard is fast.
    "test_symmetric_2site_ad_gradient.py": "algorithm",
    "test_idmrg.py": "algorithm",
    "test_itebd.py": "algorithm",
    "test_trg.py": "algorithm",
    "test_gilt.py": "algorithm",
    "test_gilt_hotrg.py": "algorithm",
    "test_hotrg.py": "algorithm",
    "test_ipeps.py": "algorithm",
    # ~1 s: every case stops at the multisite hand-off, before any tensor work.
    "test_multisite_lattice_refusal.py": "core",
    "test_ipeps_bp_gauge.py": "algorithm",
    "test_bp_gauge_rank_collapse.py": "core",
    # The ``symmetric D=3`` BP-solve cells and the fermionic planar witness
    # carry ``slow`` + ``diagnostic``: ``gauge_fix``'s only caller is the
    # unshipped ``ipeps_su`` engine (#882), so they run only on demand.
    "test_ipeps_gauge.py": "algorithm",
    # #882 Tasks 7 and 7b: the dense ``gauge_fix`` is one traced call -- a
    # ``lax.while_loop`` solve with ``absorb_weights`` compiled around it --
    # which is what makes re-gauging every simple-update step affordable.
    # Guards traced-vs-eager parity at both boundaries, flow preservation, the
    # compile-cache key (a second compilation costs more than the whole
    # re-gauging budget and is invisible to wall-clock), and the budget itself.
    # The two wall-clock assertions carry ``@pytest.mark.timing``; one is a
    # machine-independent ratio and the other withdraws under coverage or on a
    # slow box rather than reporting a number it cannot measure.
    "test_ipeps_gauge_perf.py": "algorithm",
    # #882 Phase 2: the simple-update engine with no stored bond spectrum.
    # Every test runs at least one BP gauge solve (and the split guard runs
    # three), which puts it well past the `core` budget.  The engine is not
    # shipped yet (private until #882 Phase 4), so its acceptance sweep -- every
    # cell that carries ``slow`` -- also carries ``diagnostic`` and runs only
    # with TENAX_RUN_DIAGNOSTIC=1.
    "test_ipeps_su.py": "algorithm",
    # #964: the SU rewrite keeps the pair at unit scale; seed 2 collapsed to 0.
    "test_su_rewrite_scale_964.py": "core",
    # #869: ipeps() runs the rewrite by default from a Neel start; the start,
    # the resize rules and the legacy deprecation.  21 tests, 25 s (#1314).
    "test_ipeps_su_engine_869.py": "core",
    # #882 Task 13: every guard in test_ipeps_su.py killed by a faithful
    # re-introduction of the defect it is named for.  Each cell runs its
    # guard twice -- unmutated (which must pass) and mutated (which must
    # fail, on the named assertion, at a number in range) -- so it costs
    # about twice the guard.  Measured on CPU with --no-cov, box load 4-7:
    # -m "not slow" is 45.6 s over seven cells (the two dearest being the D=2
    # imaginary-time run at 17.7 s and the symmetric chain anchor at 22.6 s).
    # The one former `slow` cell (a 234 s second kill of #865 on the symmetric
    # D=3 truncation guard) was deleted in the slow-bucket prune; #865 keeps
    # its 23 s kill via the Vidal-metric chain anchor.
    #
    # **Three of its rows carry an explicit `core` mark** (851, 869, 6.2a --
    # 2.35 s, 0.46 s and 0.03 s both sides), so the file contributes to the
    # required gate.  It has to: this is the file that certifies the guards in
    # `test_ipeps_su.py` can fail, and with the whole file in `algorithm` it
    # collected zero tests under `-m core` -- every mutation cell ran only in
    # `fast-other`, which is not required and is chronically red on `main`.
    # That is the state the `test_arnoldi.py` note below calls "a guard that
    # runs in no required job is not one", and it was the state of the one
    # file whose subject is exactly that.  See `_MUTANTS` for the measurement.
    "test_ipeps_su_mutations.py": "algorithm",
    "test_ipeps_core.py": "core",
    "test_auto_mpo.py": "algorithm",
    "test_ad_utils.py": "algorithm",
    "test_fermionic_ipeps.py": "algorithm",
    "test_ipeps_fermionic_energy_refused.py": "core",
    "test_fpeps_ad.py": "algorithm",
    # #1035 follow-up: unpinned 2-site SU + bond_layout; runs the checkerboard
    # sweep to convergence twice (pinned and unpinned), each 160 phases (40
    # cycles). The envs_init seed/refusal tests use ``light_AB``/
    # ``_fake_envs`` (no SU, no CTM) rather than the module-scope
    # ``seeded_d2`` fixture (a real 28 s SU growth plus a ~126 s eager CTM),
    # which only this file's ``slow``-marked tests build.  Since the
    # slow-bucket prune (#1149) that is true of the scripted layout-recheck
    # tests too: they stub the CTM (``_stub_ctm``) and run on ``light_AB`` or
    # the bosonic ``seeded_xxz_d2``, leaving one real re-check run; the
    # non-slow half went from ~2700 s (CI) to ~550 s locally, and the D=3
    # ``frozen_state``/``eager_envs`` fixtures of the slow half are gone.
    "test_frozen_layout_ad.py": "algorithm",
    "test_fermionic_ed_reference.py": "algorithm",
    "test_ipeps_excitations.py": "algorithm",
    "test_code_review_regressions.py": "core",
    "test_tensor_utils.py": "core",
    "test_add_charge_order.py": "core",
    "test_split_ctm_tensor.py": "algorithm",
    "test_split_ctm_2site.py": "algorithm",
    # 2-site split-CTM SymmetricTensor (#463 Phase 3): forward/energy-parity
    # tests run in the algorithm bucket. The former AD parity test (implicit
    # vs explicit gradient direction/magnitude) is gone: #1048 refuses a
    # traced multisite SymmetricTensor split sweep outright, so that gradient
    # comparison is moot and its replacement (asserting the refusal) is cheap
    # -- no @pytest.mark.slow is carried in this file anymore.
    # 2-site split-CTM fermionic (#463 Phase 4): block-sparse forward parity vs
    # the fused sweep; algorithm bucket like its symmetric/split siblings.
    "test_split_ctm_2site_fermionic.py": "algorithm",
    # Dense 2-site split-CTM AD (#463 Phase 2): each parity test converges a
    # coupled fixed point + a full AD gradient (~5 min); slow-only so they stay
    # out of the -m core CI gate and the -m "not slow" bucket.
    "test_split_ctm_2site_ad.py": "slow",
    # ctm_tensor_c4v vs ctm_tensor on six D=3 seeds, chi=12 to conv_tol=1e-14
    # (#833): about 20-30 s per seed on the general side.
    "test_ctm_c4v_d3_seeds_833.py": "slow",
    # #833: ctm_tensor_c4v flags a C4-breaking general fixed point.
    "test_ctm_c4v_fixed_point_check_833.py": "core",
    # The rank-1 environment-collapse guards (#723 fused / #746 split).  These
    # gate a defect that silently produced chi-independent mean-field energies
    # on the default path for every result predating #747, so they belong in
    # the *required* check rather than the unwatched full suite -- both files
    # were previously absent from this table entirely, which meant `-m core`
    # deselected them and they never ran in a required job.  Cheap: D=2,
    # chi<=16 dense, ~50s each.
    "test_ctm_723_single_site_collapse.py": "core",
    "test_split_ctm_746_single_site_collapse.py": "core",
    # #907: a confined symmetric CTM environment made the split 2x2 projector
    # raise a bare ``StopIteration`` (empty SVD, ``next(iter)``) then an
    # ``IndexError`` (``S[0]`` on a size-0 spectrum), four frames from the
    # cause -- the same silent/opaque-failure class as the collapse guards
    # above.  The three unit anchors are cheap (empty-SVD passthrough + guard
    # raise/no-op, ~2s); the end-to-end confined-state repro carries its own
    # ``@pytest.mark.slow`` (SU evolution + two CTM builds, ~20s), which the
    # rule below honours by withholding ``core`` from it.
    # #890: ``ipeps()`` accepted an ``initial_peps`` whose bond dim disagreed
    # with ``config.max_bond_dim`` and failed several frames into the SU sweep
    # with an opaque reshape ``TypeError``.  Warm-starting a larger-D run from a
    # smaller-D state is the natural way to hit it, so the clear-error guard on
    # the default public path belongs in the required gate.  Cheap (~11s): the
    # mismatch case raises before SU; the match and independent-re-dimension
    # cases run SU only (``compute_energy=False``).
    "test_ipeps_initial_peps_validation_890.py": "core",
    # #925/#976: the legacy ``ctm`` / ``ctm_2site`` / ``ctm_split`` ignored
    # ``CTMConfig.min_iter`` (could certify convergence at 2 sweeps against a
    # ``min_iter=30``) and ``ctm`` excluded QR warm-up sweeps from ``n_iter``.
    # These are the mechanism guards for the stopping rule -- a silent contract
    # violation on public entry points, so they belong in the required gate.
    # Cheap (~8s): a 1x1 product state, no real convergence run.
    "test_ctm_min_iter_contract_925_976.py": "core",
    # ``ctm()`` runs ``ctm_tensor(recipe="2x2")`` since 0.9.3.  Onsager's C(1,0)
    # pins the environment of the helper behind it only on lattice-symmetric
    # states, whose corners are symmetric matrices and so hide a transposed
    # corner; ``test_corner_orientation_without_lattice_symmetry`` is the
    # orientation pin.  Both sit next to the input checks and the warnings: a
    # silent wrong environment on a public entry point, so they belong in the
    # required gate.  The 8 Onsager cases set its run time.
    "test_ctm_delegates_to_2x2.py": "core",
    # ``ctm_2site()`` and ``ipeps()`` run the 2x2 recipe of ``ctm_tensor_2site``
    # since 0.9.3.  The orientation pin compares the raw four-bond energy with
    # the Tensor energy on a pair without lattice symmetry, where a transposed
    # corner or swapped environments move it by 4.5e-4 or more.  A silent wrong
    # environment on a public entry point, so it belongs in the required gate.
    "test_ctm_2site_delegates_to_2x2.py": "core",
    # The #747 collapse detectors themselves. Cheap (D=2, chi=8) and they guard
    # the guard: if these rot, nothing else notices a collapsed environment.
    "test_ctm_collapse_detector.py": "core",
    # ``ctm_tensor(return_meta=True)``: the only way a caller can find out
    # whether the environment it is about to read an energy from is a fixed
    # point.  Same defect class as the two files above -- a silent wrong answer
    # on the default path -- so it belongs in the required gate for the same
    # reason.  Shares one D=2 chi=8 module fixture across every case (~9s).
    "test_ctm_tensor_return_info.py": "core",
    # #926: AST scan of src/tenax for duplicate class/def names (~1 s).
    "test_no_duplicate_definitions.py": "core",
    # #1202: tenax.algorithms.<name> is the submodule in every import order
    # (16 short subprocesses, ~1 min).
    "test_algorithms_submodule_names_1202.py": "core",
    # #1035 hold test: mechanism tests on maps of known stability (~3 s) plus
    # one real dense D=2 CTM (~25 s).  Core because the hold is on by default
    # in ctm_tensor_2site / ctm_multisite: a regression that certifies a
    # saddle again, or rejects an attractor, changes every eager seed.
    "test_ctm_hold.py": "core",
    "test_ctm_unconverged_policy.py": "core",
    # The #911 ``recipe="1x1"`` deprecation contract.  ``core`` rather than the
    # ``_UNBUCKETED_LEGACY`` set the older deprecation files sit in: a warning
    # that silently stops firing is indistinguishable from one nobody hit, and
    # the suite-wide ``ignore:`` filter in pyproject means nothing else would
    # notice.  No CTM convergence anywhere -- ``max_iter=2`` on a random D=2
    # site, since the warning does not depend on physics (~4.5s).
    "test_recipe_1x1_deprecation.py": "core",
    # The #911 coverage rule: every public function taking ``recipe`` warns or
    # is explicitly exempt.  Pure AST over ``src/tenax``, no JAX, ~1s -- and it
    # is the guard that three review rounds of hand-maintained lists could not
    # replace, so it belongs in the required gate.
    "test_recipe_1x1_coverage.py": "core",
    # #933: these seven carried a module-level ``pytestmark = pytest.mark.core``
    # and no registry entry, so they entered the required gate without the
    # justification every line in this table has to carry.  Three of them were
    # 29% of its runtime.  Registered here so the cost is visible; the
    # expensive cases inside them now carry explicit ``@pytest.mark.slow``,
    # which this table's "core" mapping deliberately withholds ``core`` from.
    "test_chi_ramp_chi_auto_bump_deprecation.py": "core",
    "test_ctm_explicit_tbptt.py": "core",
    "test_ctm_implicit_warm_start_adjoint.py": "core",
    "test_ctm_in_loop_bump_ad_paths.py": "core",
    # Explicit AD refuses every forward_gauge but "auto" (#1074).  ``core``:
    # config checks and one refused optimize_gs_ad call, no CTM.
    "test_explicit_ad_refuses_forward_gauge_1074.py": "core",
    # ctm_energy_implicit's projector_backward default resolves like the
    # optimizer's (#841).  ``core``: D=2 chi=4, a few gradients.
    "test_implicit_projector_backward_auto_841.py": "core",
    # A resume across a gs_recipe change is refused (#794).  ``core``: config
    # checks plus one 2-step D=2 chi=4 run.
    "test_checkpoint_recipe_794.py": "core",
    # Sigma gauge across an in-CTM chi bump (#975).  ``core``: D=2, chi<=4,
    # a few sweeps.
    "test_sigma_gauge_chi_bump_975.py": "core",
    "test_line_search_auto.py": "core",
    "test_split_ctm_doublelayer_projector.py": "core",
    "test_split_ctm_fuse_flag.py": "core",
    # #726: the split-CTM corner gradient.  Moved out of _UNBUCKETED_LEGACY,
    # where it ran in no required job -- which is how a comment asserting the
    # rank-1 corner was physics survived, and how the corner contribution to
    # the explicit-AD gradient went untested.  D=2 chi=4, 3 sweeps (~21s).
    "test_regularized_svd.py": "core",
    # #785: the only thing that says whether a root-implicit gradient is
    # accurate.  The contract tests run on a closed-form quartic with no CTM
    # anywhere (~0.2s), so the measurement semantics -- a wrong gradient
    # reported wrong by the right amount, an unresolvable scan reported as
    # unresolvable -- are cheap enough for the required gate.  The rank-matched
    # pair that pins the residual's anti-correlation (a #785 research finding,
    # ~6 min) is ``slow`` + ``diagnostic``: run with TENAX_RUN_DIAGNOSTIC=1.
    "test_root_implicit_gradient_check.py": "core",
    # #667: simple update converged to the product state, and survived because
    # *no test asserted a simple-update energy* -- one test even documented the
    # bug ("small dt causes the bond lambdas to converge to a product-like fixed
    # point") as intended behaviour.  A guard against a silent-wrong-answer
    # defect of that shape belongs in the gate that blocks a merge.  The D=2 run
    # is shared across the cases via a module fixture.  The D=3/D=4 survival
    # rows were dropped in the slow-bucket prune (#1149); the slow half is the
    # D=3 spectrum-vs-dense check.
    "test_su_865_symmetric_collapse.py": "core",
    "test_su_667_product_state.py": "core",
    # #851: the four-phase checkerboard sweep stored two Schmidt spectra for
    # its four bonds, so ``num_imaginary_steps % 4`` selected which bond's
    # gauge was stamped onto the lattice -- a silent-wrong-answer defect
    # steered by an ordinary convergence knob, and one that only shows up away
    # from the symmetric fixed point, i.e. exactly where nobody is looking.
    # Cheap: D=2/3 simple update, no CTM anywhere (~30s total).
    "test_su_851_four_bond_lambdas.py": "core",
    # The four-phase sweep had seven byte-identical copies, and #667 had to be
    # applied to each by hand.  These are exact-equality checks on a handful of
    # short sweeps (~18s, no CTM), and they are the only thing standing between
    # the consolidation and a silent behaviour change, so they belong in the
    # gate rather than in a bucket nothing runs on a PR.  They now also pin the
    # #851 default: with shared spectra the sweep must still reproduce the
    # pre-#851 loop element for element.
    "test_su_sweep_consolidation.py": "core",
    # #889: Trotter gate flows vs the site phys leg; D=3 U(1), 8 SU phases.
    "test_su_gate_flow_889.py": "core",
    # #969: iTEBD applies exp(-dt H), not its transpose; complex Hermitian H.
    "test_itebd_gate_convention_969.py": "core",
    # #1256: a complex gate on a real fermionic state, against the Fock oracle.
    "test_fpeps_complex_gate_1256.py": "core",
    # #878's collapse guards (fpeps() returned exactly 0.0 by step 10).  These
    # assert on the bond SPECTRUM, never the norm -- `_normalize_tensor` runs
    # last in the update, so |A| reads a healthy 1.0 right up to the step where
    # it is exactly 0, and `isfinite` passes on the corpse.  They belong in
    # `algorithm` rather than the merge gate purely on cost: a fermionic 4-bond
    # cycle is ~1.2 s at D=2 (block-sparse eager dispatch, #566/#618), so the
    # 10/20/40-step sweeps here run 280 s locally -- two orders of magnitude
    # above anything else in `core`.
    "test_fpeps_878_su_collapse.py": "algorithm",
    # The fPEPS sublattice diagnostic (#881 review).  ``fpeps()`` returns two
    # tensors only because the t-V ground state is a checkerboard CDW, and this
    # is the probe that says whether a given run produced one -- a wrong answer
    # from it is a wrong answer about the whole reason the return type changed.
    # The first version compared leg Gram spectra, which are not gauge
    # invariant, so it reported a difference between representations; these pin
    # the replacement against an explicit non-unitary bond gauge.  Same cost
    # bracket as its `algorithm` neighbours (short D=2 sweeps + chi=8 CTM).
    "test_fpeps_881_sublattice_gap.py": "algorithm",
    # #879 RDM-validity gate on the fermionic energy: a module-scoped D=2 chi=4
    # CDW fixture (SU sweep + CTM) plus one extra minimal fpeps() for the wiring
    # spy -- the same short-D=2-sweep + CTM cost bracket as its fpeps neighbours,
    # well above `core`.
    "test_fpeps_psd_gate_879.py": "algorithm",
    # Root-implicit AD wiring (#715): dispatch + guard surface only, no
    # CTM convergence, so it is milliseconds.  The production-run case it
    # also carries is explicitly @slow (#772).
    "test_root_implicit_wiring.py": "core",
    "test_root_implicit_forward_check_1084.py": "core",
    # #858: the adjoint solver was seeded above ``||b||``, so it could return a
    # ``lambda`` that solves ``(I - J^T)lambda = dE/denv`` *worse than
    # ``lambda = 0``* -- measured relative residuals 1.581 and 2.103.  A wrong
    # gradient that still optimizes is the least visible failure this library
    # has, so it belongs in the gate that blocks a merge.  Mostly synthetic
    # (milliseconds); the two D=2 chi<=8 backward cases that cover the call
    # sites are ~25s each.
    "test_adjoint_seed_858.py": "core",
    # #1087: a second eager-GMRES backward must compile nothing (~14s).
    "test_gmres_adjoint_no_recompile_1087.py": "core",
    "test_gmres_single_matvec.py": "core",
    "test_neumann_then_gmres.py": "core",
    "test_gmres_single_matvec_wiring.py": "core",
    # #1049: the implicit-AD compile cache is keyed by value and bounded (~45s).
    "test_vjp_cache_key_1049.py": "algorithm",
    "test_blocks_cache_tracer_1103.py": "core",
    "test_block_sparse_jit.py": "core",
    "test_fuse_indices_concat.py": "core",
    "test_block_sparse_jit_numerics.py": "algorithm",
    # The implicit-AD forward jits its energy and replays the RDM checks (~60s).
    "test_jit_forward_energy.py": "algorithm",
    "test_metric_precond_no_recompile.py": "core",
    # The fused backward and its GMRES fallback share one compiled chain rule
    # (~75s: a fused and a gmres backward at D=2 chi=4).
    "test_shared_chain_rule_bwd.py": "algorithm",
    "test_joint_chain_rule.py": "algorithm",
    "test_linearize_once_adjoint.py": "algorithm",
    # MPS/MPO physical-basis agreement (#816).  A mismatched charge ORDER
    # still converges and reports the correct energy while returning a
    # permuted state, so the energy check that normally catches everything
    # passes.  Small L=6 DMRG runs, a few seconds.
    "test_dmrg_phys_basis.py": "core",
    # 1-site DMRG reaches the ground state (the R->L sweep starts at L-1).
    # L <= 8 Heisenberg runs against exact diagonalization, a few seconds.
    "test_dmrg_one_site_sweep.py": "core",
    "test_mpo_heisenberg_dtype.py": "core",
    # Knobs the root-implicit path accepted and then ignored (#792).  Mostly
    # config validation and one warning: milliseconds, no CTM.  The masked-
    # gradient convergence-flag test does converge one final D=2/chi=4 env
    # (~1s) and is intentionally left in ``core`` -- it guards a flag a
    # benchmark consumer reads (#812).  Only the end-to-end return_history
    # shape test is expensive; it carries its own ``@pytest.mark.slow``, which
    # the rule below honours by *withholding* this ``core``.
    "test_root_implicit_ignored_knobs.py": "core",
    # A masked gradient must not end the optimization (#812).  Scripted
    # (energy, grad) pairs, so the only real work is one final D=2/chi=4 env
    # per test (~1s).  Guards control flow a benchmark consumer cannot see.
    "test_root_implicit_masked_convergence.py": "core",
    # The outer-loop default is "grad_norm" (#448, v0.9.0).  Scripted energy
    # (value and gradient set independently), D=2/chi=4, ~10s for the file.
    "test_ipeps_grad_norm_default.py": "core",
    # Environment-phase (gauge) invariance of the RDM builders (#748, follow-up
    # to #725/#742).  Cheap -- one module-scoped D=2 simple-update state per
    # file, then pure phase reruns of the contraction (~5s each).  These guard
    # a defect that silently rescaled the physical part of every RDM under a
    # CTM gauge the sweep does not fix, so they belong in the *required* gate
    # rather than the unwatched full suite; unregistered, all 80 of them were
    # deselected by ``-m core`` and ran only on push to main.
    "test_ipeps_rdm_gauge.py": "core",
    "test_ipeps_excitations_gauge.py": "core",
    "test_ctm_honeycomb_energy_gauge.py": "core",
    # The honeycomb CTM refuses a forward_gauge it does not implement
    # (#1297).  D=1, chi=2, two sweeps: a few seconds.
    "test_ctm_honeycomb_forward_gauge.py": "core",
    # Multi-operand mixed-dtype einsum must not emit a real-by-real GEMM with
    # a complex output (#813).  Jaxpr inspection + an AST scan, so it is
    # microseconds and -- critically -- backend-independent: the crash it
    # guards only reproduces on CUDA, and the required gate is CPU-only.  The
    # two gauge files above are what it actually protects: they are already
    # ``core``, CI ran them green, and they still died on GPU.
    "test_einsum_mixed_dtype.py": "core",
    # ``_normalise_rdm``'s zero-matrix branch must stay differentiable: the
    # excitation H_eff/N are built by differentiating the norm at ``B = 0``, so
    # a NaN cotangent there is as fatal as a NaN value.  Milliseconds for the
    # unit half; the reachability test converges one D=2 chi=8 CTM.
    "test_normalise_rdm_zero_grad.py": "core",
    # Complex-Hermitian gate expectations across every energy path (#966):
    # Tr(rho H) vs Tr(rho H^T) separate only there, and the whole rest of the
    # suite is real-symmetric, so nothing else can catch a regression.  Exact
    # D=1 product fixtures, seconds.
    "test_rdm_gate_transpose_966.py": "core",
    # The chi-convergence example's provenance gate (#938 round 2): pre-#938
    # outdirs must be refused, not resumed. File ops + one path-load, seconds.
    "test_chi_convergence_provenance.py": "core",
    "test_multisite_checkpoint_1245.py": "core",
    "test_stationarity_gate_1080.py": "core",
    # #776: the D=8 driver does not wait out a wrong device class; no jax (~1 s).
    "test_d8_ineligible_gpu_776.py": "core",
    # #793: one publish rule for the showcase energies; no jax (~2 s).
    "test_showcase_publishable_793.py": "core",
    # #977: the same gate for the D=4 driver; stdlib only, no jax (~1 s).
    "test_d4_chi_scaling_provenance_977.py": "core",
    # The bucket guard itself (#805). Pure filesystem inspection, microseconds,
    # and it must run in the gate it protects or it protects nothing.
    "test_bucket_registry.py": "core",
    # The dense CTM entry points must report whether they converged (#839).
    # D=2, chi=6, starved budgets -- a few seconds. It belongs in the required
    # gate because the defect it guards is *silence*: nothing fails when the
    # flag goes missing again, which is exactly how it went unnoticed until a
    # scan showed conv_tol having no effect on the answer.
    "test_ctm_complex_site_tensors.py": "core",
    "test_rdm_validity_guard.py": "core",
    # The raw RDM builders hold no array past their network's bound: the old
    # vertical order held chi^2 D^4 d^4 entries, 2.2e9 for the kagome spin-1
    # state at chi = 16, and XLA on CPU returns zeros when it transposes an
    # array above about 2**31 entries.  Jaxpr inspection on tiny shapes, about
    # a second.
    "test_raw_rdm_peak_array.py": "core",
    # On CPU, einsum_promoted refuses a contraction that holds an array of
    # 2**31 entries or more, and every einsum of the raw RDM builders goes
    # through it (#1193).  jax.eval_shape and small operands only, seconds.
    "test_einsum_cpu_size_check.py": "core",
    # The 2-site energy of ipeps() is a function of the state: the same
    # physical state in another bond gauge, or with A and B swapped, must give
    # the same energy, and a dimer state its exact -0.375. D=2, chi<=6, ~25 s
    # on 12 CPU cores.
    # ``core`` because the old path failed silently -- a plausible energy
    # 0.02 off, or one bond's RDM dead -- and passed every smoke test.
    "test_ipeps_2site_energy.py": "core",
    # #799: the symmetry core disagreeing with itself about charges. ``core``
    # because both defects are silent and fail *open* -- one admits a
    # nonconserving block, the other drops a block's data on ``todense()``
    # -- so nothing else in the suite would notice a regression. Runs in <1s.
    "test_symmetry_charge_arithmetic_799.py": "core",
    # #789: the phase-fix VJP guard. ``core`` because the defect is a NaN
    # gradient that only appears in the zero column -- everything else in a
    # cotangent looks healthy, so nothing else in the suite would notice a
    # regression, and the production default phase gauge is one of the four
    # sites. The whole file runs in ~6s.
    "test_phase_fix_nan_vjp_789.py": "core",
    # The Fishman floor of the 2x2 projector is relative to the global max,
    # not S[0] (sector-concatenated on the symmetric path).  Pure unit test.
    "test_fishman_truncate_global_max.py": "core",
    # #841: the 2x2 projector SVD gauge must survive the exact ket<->bra swap
    # ties of M1/M2.  Small matrices, a few seconds; ``core`` because a
    # regression silently breaks the CTM fixed point and the implicit adjoint.
    "test_projector_svd_sign_ties_841.py": "core",
    # #841: the opt-in per-bond gauge (forward_gauge="bond_phase").  Needs a
    # few real CTM sweeps and eager fermionic RDMs (~1-2 min), and the gauge
    # is not the default, so ``algorithm`` rather than the required gate.
    "test_ctm_bond_gauge_841.py": "algorithm",
    # #834: block-sparse contract() silently disagreeing with the densified
    # contraction on legs whose charges do not line up. ``core`` because the
    # defect is representation-dependent arithmetic in the contraction engine
    # -- every algorithm above it inherits the wrong answer, and nothing warns.
    # It also pins the two facts that shaped the design: that the default CTM
    # path must keep contracting, and that one site on it is still 8.3e-01
    # wrong. ~90s, dominated by densifying both operands across the grid so that
    # dense, not the checks' own predicate, is the reference.
    "test_contract_leg_pairing_834.py": "core",
    "test_ctm_convergence_meta.py": "core",
    # Scope of the implicit-AD CTM guard (#802 rows for #349/#350/#343). The
    # dispatch half is mocked at the engine boundary (microseconds); the one
    # numeric test converges three D=2 chi=8 C4v CTMs, ~4.5s of a ~5s file. It
    # gates a merge because the failure it prevents -- the guard regrowing to
    # cover paths it does not describe -- is a silent config-time refusal.
    "test_implicit_ad_guard_scope.py": "core",
    # Arnoldi spectral-radius estimator: the divergence precheck for the
    # explicit-AD CTM backward (``if rho >= threshold: raise``).  Pure linear
    # algebra on 3x3 matrices, ~1s for the file.  Bucketed out of
    # _UNBUCKETED_LEGACY because #828 was a live defect here -- a stale
    # duplicate under-reported rho on complex input, so the guard passed a
    # divergent adjoint -- and a guard that runs in no required job is not one.
    "test_arnoldi.py": "core",
    # #898: the CTM convergence criterion reads identically zero on a rank-1
    # corner, so a collapsed environment was certified as converged at ANY
    # max_iter, conv_tol and chi.  The unit half is pure array algebra --
    # milliseconds -- and belongs in the required gate because the defect is
    # *silence*: nothing failed, the loop just exited early and returned a
    # mean-field number.  The three end-to-end cases converge 2-site CTMs and
    # carry their own explicit ``@pytest.mark.slow``, which the rule below
    # honours by *withholding* this ``core``.
    "test_ctm_criterion_rank_blind_898.py": "core",
    # The eager-loop GMRES every root-implicit adjoint runs through (#731).
    # ~20s on dense matrices, no CTM.  ``core`` because the property it guards
    # is *structural* and invisible to every numerical test: put the loop back
    # under ``jit`` and the operator is compiled into a ``while_loop`` body
    # again, which took the symmetric adjoint to 8.63 GB against ~7 GB runners.
    # Every tolerance assertion in the suite stays green through that.
    "test_gmres_eager.py": "core",
    # The iPEPS AD guide against the code it documents (#808).  Pure markdown
    # parsing plus config validation, microseconds.  ``core`` because both
    # defects it pins were *silent*: the guide specified a Path 2 config that
    # raises ValueError before the first CTM sweep, and recommended against the
    # path the code runs by default.  Nothing else in the suite reads the docs.
    "test_docs_ad_paths_808.py": "core",
    # The macOS CI gate skips no-runner cancels; pure Python, no JAX work.
    "test_ci_macos_gate.py": "core",
    # #800 item 2: the root-implicit quadrants against the production enlarged
    # corner.  Milliseconds, no CTM convergence.  ``core`` because every
    # endpoint here has dimension chi, so an endpoint swap is invisible to
    # shape and to a fixed-point test -- the #700/#702 shape -- and because the
    # file also pins that its own fixture is asymmetric enough to see one.
    "test_quadrant_endpoint_pairing_800.py": "core",
    # The adjoint-convergence gate on the DEFAULT iPEPS AD gradient path
    # (#801, first raised on #341).  An unconverged adjoint yields a gradient
    # that is wrong, finite, and indistinguishable downstream -- the exact
    # class of defect the required gate exists for.  Cheap: D=2, chi=4, and
    # the starved-budget cases converge in one iteration by construction.
    "test_adjoint_convergence_gate.py": "core",
    # The root-implicit gates' fail-closed comparison (#796 / #787).  Pure
    # unit tests on the shared predicate and the gauge_consistency reduction:
    # no CTM, milliseconds.  They guard a defect class that has now recurred
    # on four engines, so they belong in the required gate.
    "test_root_implicit_nan_gates.py": "core",
    # Wiring for ctm_ad_mode="root_implicit_symmetric" (#715 Phase 3).  Every
    # gap it pins is a *type* gap -- a SymmetricTensor parameter, a
    # SymmetricTensor gradient, a three-value return -- so the checks run
    # against a stub engine in milliseconds.  ``core`` because the failure
    # shape is a silent densification: the run would still converge to
    # something, just not to the symmetric problem the caller posed.  The one
    # end-to-end descent test carries its own ``slow``.
    "test_root_implicit_symmetric_wiring.py": "core",
    # The multisite clamped-residual gate (#784).  The rank-report half is one
    # SVD per coordinate and runs in the gate; the two end-to-end cases each
    # converge a 300-sweep CTM plus an adjoint solve and carry their own
    # explicit ``@pytest.mark.slow``, which the rule below honours by
    # *withholding* this ``core``; see ``pytest_collection_modifyitems``.
    "test_multisite_clamped_gate.py": "core",
    "test_ctm_tensor.py": "algorithm",
    # The invariant that keeps the 2x2 enlarged corner contraction-correct
    # (#834/#762/#905).  Since #905 it is a property of the flow convention
    # rather than of the sweep, but still nothing in the type system enforces
    # it -- required gate.  (The slow D=3 sweep spy was deleted in the
    # slow-bucket prune: D=3 is covered by the full-support test here and, at
    # the energy level, by test_ctm_chi_truncation_policy_922.py.)
    "test_enlarged_corner_flow_invariant_834.py": "core",
    # #905: the charged environment sectors themselves.  Two D=2 2-site CTM
    # runs (one symmetric, one dense) at chi=D**2=4, 2 sweeps -- the defect is
    # structural, and still caught there (2026-10-26 trim: ~9 min -> ~1 min
    # locally, cold cache) -- plus one RDM, and the 1-site
    # ``ctm_tensor`` sym==dense + RDM-positivity anchor that replaced #853's
    # D=3 control (~95 s, compile-bound).  (The slow chi-flatness scan was
    # deleted in the slow-bucket prune: parity is the guard, and
    # test_ctm_chi_truncation_policy_922.py pins D=3 chi=16 parity to 1e-9.)
    "test_ctm_charged_sectors_905.py": "core",
    # #957: complex cotangents fed unconjugated to Optax — the optimizer
    # ASCENDED on complex tensors and the result depended on the initial
    # tensor's global phase.  Silent-wrong-answer class, so it belongs in the
    # gate; the fixture is an exact D=chi=1 product state, ~15s for all nine
    # cases with in-process compile sharing.
    "test_ipeps_optimize_complex_grads_957.py": "core",
    # (test_ctm_symmetric_rdm_positive_853.py, the #853 control -- one D=3
    # chi=12 1-site symmetric CTM at ~96 min in the slow bucket -- was deleted
    # in the slow-bucket prune.  Its claim is carried by sym==dense energy
    # parity: test_ctm_charged_sectors_905.py (core, 2-site D=2, plus a 1-site
    # ``ctm_tensor`` D=2 chi=8 parity + RDM-positivity anchor) and
    # test_ctm_chi_truncation_policy_922.py (slow, D=3 chi=16, 1e-9).)
    "test_ctm_chi_truncation_policy_922.py": "core",
    "test_ctm_traced_chi_inventory_929.py": "core",
    "test_integration_regression.py": "algorithm",
    "test_krylov.py": "core",
    "test_tdvp.py": "algorithm",
    "test_ctm_tensor_c4v.py": "algorithm",
    # Charged C4v (#762, #763): mechanism tests of the 2-sublattice sweep --
    # the charge helpers, the block projector, the invariants I1-I3, the env
    # joins, the energy routing and the input validation.  No converged CTM;
    # the CTM and energy tests are in test_ctm_tensor_c4v.py.
    "test_c4v_staggered.py": "core",
    # Charged C4v AD (spec 2): mechanism tests of the AD path at chi <= 6 --
    # the alignment, the element-wise phase, the custom_vjp gates, the
    # one-sweep VJP, the config refusals, the loop mocks and the dispatch.
    "test_c4v_charged_ad.py": "core",
    # Charged C4v AD (spec 2), physics: the converged FD with an h scan (each
    # check re-converges the CTM element-wise at 18 sample points), the D=2
    # optimum and the dense parity.
    "test_c4v_charged_ad_physics.py": "algorithm",
    # Root implicit AD for C4v CTMRG (#715 Phase 0): each parity test runs a
    # full CTM convergence plus finite-difference reruns.
    "test_ctm_c4v_root_implicit.py": "algorithm",
    "test_ctm_root_implicit_asym.py": "algorithm",
    # Multisite root-implicit AD (#715 Phase 2): the Appendix-F cell-shift
    # index tables are the whole risk of this phase -- a wrong shift still
    # yields a well-conditioned Jacobian and a plausible root, then a silently
    # wrong gradient (#700 / #702 failure shape).  Pinning them costs 0.14s for
    # 13 tests, so they belong in the required gate.  The root/gradient tests
    # in the same file each converge a 2x2 CTM plus finite-difference reruns
    # and carry their own explicit ``@pytest.mark.slow``, which the rule below
    # honours by *withholding* this ``core``; see ``pytest_collection_modifyitems``.
    # Previously absent from this table entirely, so all 33 tests were
    # deselected by ``-m core`` and never ran in a required check (#730).
    "test_ctm_root_implicit_multisite.py": "core",
    "test_ctm_root_implicit_sym_sectors.py": "core",
    # Symmetric root-implicit AD (#715 Phase 3): the structural half of this
    # file is cheap and belongs in the required gate, but the gradient tests
    # peak at 4.78 GB RSS and take ~180 s for the fixture alone.  That used to
    # be 8.63 GB -- XLA compiling the ~15k-equation block-sparse VJP inside
    # GMRES's ``lax.while_loop`` -- until #731 moved the loop out of the jit;
    # it now fits a ~7 GB runner, but it is still the largest single fixture in
    # the suite and the wall time alone keeps it out of a required gate.  They
    # carry their own explicit ``@pytest.mark.slow``, which the rule below
    # honours by *withholding* this ``core``; see ``pytest_collection_modifyitems``.
    "test_ctm_root_implicit_symmetric.py": "core",
    # #909: the symmetric root polish pins a cycling charge layout (mocked loop).
    "test_root_sym_layout_cycle_909.py": "core",
    "test_ctm_truncation_error.py": "core",
    "test_ctm_paired.py": "algorithm",
    "test_ctm_python_loop.py": "algorithm",
    # #1098: symmetric python_loop_ctm_converge adapts the chi layout.  Two
    # 200-step SU fixtures plus eager + jitted CTM runs: well over 20 s on CPU.
    "test_ctm_symmetric_layout_adapts_1098.py": "algorithm",
    # #1098: hand-built envs for the eager phase's _chi_layout criterion, ~1 s.
    "test_ctm_chi_layout_1098.py": "core",
    "test_ctm_layout_cycle_tie_1101.py": "core",
    # Layout re-check between optimizer steps: probe tie margin, config, gates.
    "test_layout_recheck_core.py": "core",
    "test_rsvd.py": "core",
    "test_cbe.py": "algorithm",
    "test_lattice.py": "algorithm",
    "test_linalg.py": "core",
    "test_eigh_bond_order.py": "core",
    "test_svd_bond_order.py": "core",
    "test_linalg_np.py": "core",
    "test_observables.py": "algorithm",
    "test_cbe_validation.py": "algorithm",
    "test_mps.py": "core",
    # FiniteMPS.norm() vs an explicit contraction (#819).  Neither backend had
    # such a test, which is how an exactly-zero symmetric norm survived.
    "test_mps_norm.py": "core",
    "test_blas_plan.py": "core",
    "test_padded_block_array.py": "core",
    "test_jit_sweep.py": "core",
    # target_charge is checked on the JIT executors too (#1297).  Two L=6
    # symmetric runs with accelerator="jit", a few seconds.
    "test_dmrg_jit_sector_check.py": "core",
    "test_padded_linalg.py": "core",
    "test_lanczos_np.py": "algorithm",
    "test_block_array.py": "core",
    # Cython/Python parity for the Lanczos block-array ops (#829).  dmrg.py
    # picks between the two at import time, so a semantic gap makes the same
    # input converge differently depending on whether the extension loaded --
    # and the extension is the default.  Pure numpy on 2-element blocks,
    # microseconds, so it belongs in the required gate.
    "test_cython_lanczos_block_keys.py": "core",
    "test_dmrg3s.py": "algorithm",
    # DMRG3S post-expansion and the block-sparse symmetric path (#1297):
    # L=8 1-site sweeps against exact diagonalization, about a minute.
    "test_dmrg3s_post_expansion.py": "algorithm",
    # The DMRG JIT sweeps do not drop svd_trunc_err / lanczos_tol without a
    # word (#1297).  Mocked dispatch plus two L=6 dense sweeps, seconds.
    "test_dmrg_jit_dropped_options.py": "core",
    "test_dmrg_cython.py": "algorithm",
    "test_ipeps_config.py": "core",
    "test_no_effect_options_deprecated.py": "core",
    "test_pess.py": "algorithm",
    "test_pess_ad.py": "algorithm",
    # #1002: optimize_pess_ad warns on the Convention-C loss; loss stubbed.
    "test_pess_convc_warning_1002.py": "core",
    # #957 complex-gradient guard for BOTH PESS optimizers: two full
    # phase-gauge optimizations per case (supersite + multisite), ~90s CPU.
    # Not core -- it runs full CTM optimizations -- but the euclidean-grads
    # convention it guards is a live #957-class defect, so it must be a
    # reviewed bucket rather than accidentally unmarked.
    "test_pess_optimize_complex_grads_957.py": "algorithm",
    "test_pess_validation.py": "slow",
    "test_chi_auto_bump.py": "core",
    "test_ctm_env_pad.py": "core",
    "test_ipeps_chi_bump_integration.py": "algorithm",
    "test_ipeps_best_energy_remeasure_1095.py": "algorithm",
    "test_ctm_convergence_random_iPEPS.py": "algorithm",
    "test_ipeps_grad_spike_guard.py": "slow",
    # #973 cross-run warm-start leak: wiring tests are ms-scale (planted
    # cache entry + junk args); the end-to-end determinism repro runs five
    # short implicit-AD optimizations and sits with the other multi-run
    # optimizer integrations in slow.
    "test_warm_start_entry_invalidation_973.py": "core",
    "test_warm_start_dtype_1113.py": "core",
    "test_optimizer_run_independence_973.py": "slow",
    # Block-sparse stacked-contraction backend seam (#200 / #566): fast,
    # mechanism-level (small even-D fermionic tensors, no CTM convergence).
    "test_harness.py": "core",
    "test_stacked_view.py": "core",
    "test_stacked_contract.py": "core",
    "test_stacked_decomp.py": "core",
    "test_backend_dispatch.py": "core",
    "test_vjp_seam.py": "core",
    "test_vjp_seam_cutensor.py": "core",
    "test_stacked_tensor_dtype.py": "core",
    # GSPMD-sharded dense CTM (large-D rung 1): fast mechanism unit tests
    # (mesh specs, commit helpers, config default) gate every PR; the heavy
    # subprocess parity sweep (N=2,4 fake CPU devices) is slow-only.
    "test_ctm_sharding.py": "core",
    # These three test the orchestration helpers of driver scripts under
    # examples/, not the library: they path-load the example and exercise its
    # argument/schedule plumbing, and are jax-free by design.  The required
    # gate is for library behaviour, so a broken example should not block a
    # merge -- they still run in the full suite and on push to main.
    "test_showcase_scaling.py": "algorithm",
    "test_heisenberg_d4_chi_scaling.py": "algorithm",
    "test_heisenberg_d8_chi_scaling.py": "algorithm",
    # The CTM certificate of the kagome PESS examples (#1183 follow-up 3).
    # Also examples/, not the library, so it stays out of the gate for the
    # same reason.  Real CTM runs (D<=2, chi=4, at most 40 sweeps): ~40 s.
    "test_kagome_examples_ctm_certificate.py": "algorithm",
    # The Heisenberg excitations example reaches its spectrum (#1187).  Also
    # examples/, not the library.  A real D=2 ground state (chi 8 then 16) and a
    # recorder in place of compute_spectrum: ~30 s.
    "test_heisenberg_excitations_example.py": "algorithm",
    # ExcitationConfig warns on a field it does not read (#1297).  No
    # computation, well under a second.
    "test_excitation_config_unread.py": "core",
    # Multi-GPU dense CTM parity on fake CPU devices.  Dense multi-GPU CTM is
    # deferred post-1.0 (#632), so the file is ``diagnostic`` (module-level
    # ``pytestmark``): ``slow`` here, skipped unless TENAX_RUN_DIAGNOSTIC=1.
    "test_ctm_sharding_parity.py": "slow",
    # Chunked dense-CTM edge absorption (chunk x shard #632 Increment 1): fast
    # mechanism unit tests; collected as core so CI required checks run them.
    "test_ctm_chunked_absorb.py": "core",
    # gs_recipe="2x2" (the iPEPSConfig default) production guard (#676 / #702).
    # Only the forward-only cell-size consistency half is core; the end-to-end
    # physical anchor lives in test_ctm_recipe_2x2_production_correctness.py so
    # it does not inherit this marker and run in required CI (it is @slow).
    "test_ctm_recipe_2x2_consistency.py": "core",
    # #632 Increment 2 gate byproduct: forward-chunk grads through the (monolith)
    # implicit-AD backward stay exact. Tiny D=2 CPU value_and_grad parity.
    "test_ctm_chunk_backward_grad.py": "core",
    # #632 frontier benchmark (phase 1): tiny D=2 CPU value_and_grad finite +
    # path-guard checks. Fast; core so CI required checks run them.
    "test_frontier_probe.py": "core",
    # Stays out of the gate for the same reason as the scaling drivers above:
    # it only checks the `skip_reason` arithmetic of an examples/ benchmark
    # script.  (test_frontier_probe.py above is NOT in this group -- it runs a
    # real D=2 chi=6 CTM energy+gradient, so it is library behaviour.)
    "test_frontier_bench_guard.py": "algorithm",
    # Same group, same reason: bookkeeping helpers of the #672 re-derivation
    # driver under scripts/ (gate classification, cache identity, wall set,
    # device labelling), path-loaded and jax-free.  Not library behaviour, so
    # it does not gate a merge -- but it is what keeps a crashed gate cell from
    # being recorded as a confirmed rank-1 collapse (#747).
    "test_bench_672_driver_guard.py": "algorithm",
    # ------------------------------------------------------------------ #
    # #805 drain, tiers A and B.  Bucketed from a per-file measurement of   #
    # all 87 legacy entries (see #805 for the full table): one file per     #
    # process, ``-m "not slow"``, CPU, against a shared initially-cold JAX  #
    # compile cache, so the cost model is one CI job rather than 87 cold    #
    # starts.  Costs quoted below are *marginal* -- measured wall-clock     #
    # minus the 4.9 s per-process floor (interpreter + ``import jax`` +     #
    # conftest), which one gate run pays once, not once per file.           #
    # ------------------------------------------------------------------ #
    #
    # Tier A, part 1: these 12 were **already in the required gate** --
    # every one of their 62 tests carries an explicit ``@pytest.mark.core``.
    # That is the third route in, the one #933 did not close: the registry
    # guard treats a file as accounted for when it sits in
    # ``_UNBUCKETED_LEGACY``, so per-test marks enter the gate unreviewed the
    # same way module-level ``pytestmark`` used to.  Registering them changes
    # no behaviour and costs no runtime; it makes the table describe what is
    # already true, which is the only way the gate's contents stay reviewable.
    "test_apply_chi_bump.py": "core",
    "test_ctm_env_pad_chi_schedule.py": "core",
    "test_ipeps_chi_adaptive_bump_unit.py": "core",
    "test_ipeps_chi_bump_rollback_desync.py": "core",
    "test_ipeps_chi_schedule_wiring.py": "core",
    "test_ipeps_ctm_stall_recovery_cap.py": "core",
    "test_ipeps_stall_recovery_cap.py": "core",
    "test_optimize_gs_ad_chi_schedule_shim.py": "core",
    "test_pess_3site_multisite_encoding.py": "core",
    "test_pess_3site_multisite_wavefunction.py": "core",
    "test_pess_supersite_exact.py": "core",
    "test_regularized_qr.py": "core",
    "test_varipeps_compare_payload.py": "core",
    # #1238: the payload builder replaces a stale payload; runners stubbed.
    "test_varipeps_compare_stale_payload_1238.py": "core",
    # #1002: the spin-1 anisotropy sweep pairs its gates with its loss; stubbed.
    "test_kagome_spin1_sweep_gates_1002.py": "core",
    #
    # Tier A, part 2: every test in these already carries an explicit
    # ``@pytest.mark.slow``, and ``pytest_collection_modifyitems`` deliberately
    # withholds ``core`` from a slow-marked test -- so no bucket here can add
    # anything to the gate.  ``slow`` is simply the honest label: they run in
    # the ``slow`` CI bucket today and continue to.  (Four former members were
    # deleted in the slow-bucket prune: the two kagome/honeycomb files that
    # could not fail -- always skipped -- the permanently skipped PESS
    # honeycomb placeholder, and the deprecated-``1x1`` split production run.)
    "test_ctm_recipe_2x2_production_correctness.py": "slow",
    "test_optimize_gs_ad_chi_schedule_unified.py": "slow",
    # ``slow`` keeps it out of the gate and fast-other; its module-level
    # ``pytestmark = pytest.mark.diagnostic`` skips it unless
    # TENAX_RUN_DIAGNOSTIC=1 -- a tracemalloc budget is a measurement.
    "test_split_ctm_large_d_memory.py": "slow",
    #
    # Tier B, part 1 -- decomposition adjoints, linear solvers, line search
    # (9 files, +66 gate tests, +38 s marginal).  This is the class
    # #805's criterion is actually about: a wrong number here is not confined
    # to one algorithm, it corrupts every gradient that flows through it.  The
    # QR backward that #912/#917 fixed (real-only, assumed m>=n) shipped
    # exactly this way.  All are kernel-level -- no CTM convergence, no
    # optimisation -- which is why the whole group costs under half a minute.
    "test_ad_primitives_rank_aware.py": "core",
    "test_gmres_lax.py": "core",
    "test_ipeps_tree_dot.py": "core",
    "test_line_search.py": "core",
    "test_line_search_unexpected_errors.py": "core",
    "test_lorentzian_eigh_kernel.py": "core",
    "test_projector_backward_dispatch.py": "core",
    "test_svd_adjoint_fd_750.py": "core",
    "test_symmetric_custom_vjp.py": "core",
    "test_symmetric_spin_models.py": "core",  # 7 tests ~6.15s
    "test_truncated_lowrank_svd.py": "core",
    #
    # Tier B, part 2 -- CTM structural invariants (7 files, +47 gate tests,
    # +18 s marginal).  Charge tiling (#667/#700), flow flips (#422),
    # rank-1 padded init, the 2x2 projector, and the compiled raw-array moves.
    # Each guards a defect class that has already shipped once; the expensive
    # members of the same family (the symmetric/U(1)-Sz ones, 90-180 s apiece
    # on block-sparse compile, #566) are deliberately NOT here -- they go to
    # ``algorithm`` in tier D.
    "test_complex128_ad.py": "core",
    "test_ctm_compiled.py": "core",
    "test_ctm_energy_implicit.py": "core",
    "test_ctm_tensor_flow_flip.py": "core",
    "test_ctm_tensor_init_rank1.py": "core",
    "test_ctm_tensor_projector_2x2.py": "core",
    "test_ctm_tensor_tiling.py": "core",
    #
    # Tier B, part 3 -- config, policy and dispatch (9 files, +201 gate tests,
    # +3 s marginal).  These do not compute a number; they decide which
    # code path computes it, so a silent failure routes the run somewhere the
    # author did not intend and every number downstream is wrong without
    # anything looking broken.  Nearly free -- ``test_tuning_registry.py`` is
    # 155 parametrised cases in 0.2 s, because it is pure schema inspection
    # over the registry rather than anything numerical.
    # ``test_architecture_imports.py`` joins the gate here having been red on
    # ``main`` for a month as #790 precisely because it was unbucketed; #790 is
    # now closed and the file passes.
    "test_architecture_imports.py": "core",
    "test_ipeps_ad_policy.py": "core",
    # #841 follow-up: forward_gauge="auto" resolution -- spies on the
    # hand-off to the CTM, plus one tiny optimize_gs_ad run per AD path.
    "test_forward_gauge_auto.py": "core",
    "test_ipeps_checkpoint.py": "core",
    "test_ipeps_config_chi_ceiling_bailout.py": "core",
    "test_ipeps_config_grad_spike.py": "core",
    "test_ipeps_config_hz_max_iter.py": "core",
    "test_ipeps_config_stall_recovery_retries.py": "core",
    "test_make_neighbors.py": "core",
    "test_tuning_registry.py": "core",
    # ---------------------------------------------------------------- #
    # #805 drain: the last _UNBUCKETED_LEGACY files, bucketed by        #
    # measured CI/local runtime (durations in comments are the max      #
    # observed across the 3.11/3.12/macOS jobs, or a local CPU time).   #
    # core = cheap and a wrong-number/correctness guard; slow = >150s   #
    # (no self-declared slow marks, so the whole file goes to the slow  #
    # bucket); algorithm = everything else (runs on push-to-main and    #
    # the nightly, never silent). This empties the legacy list.         #
    # (test_ipeps_ad_adjoint_methods.py was drained separately by #982.)#
    # ---------------------------------------------------------------- #
    # core: cheap correctness guards (all measured under 8s)
    "test_ctm_honeycomb_env.py": "core",  # 0.2s / 7
    "test_ctm_honeycomb_safeguards.py": "core",  # 0.9s / 5
    "test_ctm_honeycomb_energy.py": "core",  # 2.5s / 14
    "test_ctm_honeycomb_moves.py": "core",  # 3.3s / 10
    "test_ctm_honeycomb_forward.py": "core",  # 5.6s / 7
    "test_pess_local_energy.py": "core",  # 5.8s / 2
    "test_ctm_honeycomb_projector.py": "core",  # 7.9s / 10
    # slow: >150s with no self-declared slow marks, so the whole file
    # runs only in the slow bucket rather than bloating fast-other (#960).
    # (Second figures: local CPU after the slow-bucket prune, #1149.)
    "test_split_ctm_chi_frozen_726.py": "slow",  # 164s / 9 -> 54s / 2
    "test_ctm_670_symmetric_2x2.py": "slow",  # 267s / 2 -> 197s / 2
    "test_pess_3site_multisite_rdm_invariants.py": "slow",  # 375s / 7 -> 335s / 6
    # algorithm: moderate cost; runs push-to-main + nightly.
    "test_ctm_honeycomb_ad.py": "algorithm",  # 15.2s / 2
    "test_ctm_honeycomb_convergence.py": "algorithm",
    "test_ctm_honeycomb_cross_path.py": "algorithm",  # has a slow-marked case
    "test_ctm_honeycomb_init.py": "algorithm",
    "test_block_sparse_ctm_ad.py": "algorithm",  # 18.5s / 2
    "test_c4v_reference_ad.py": "algorithm",  # 35.7s / 19
    "test_coarse_grain.py": "algorithm",  # 126s / 26
    "test_ctm_2x2_projector_symmetric.py": "algorithm",  # 29s / 25
    "test_ctm_674_fermionic_fused.py": "algorithm",  # 85s / 2
    "test_ctm_chi_ramp.py": "algorithm",
    "test_ctm_direction_dependent_bonds.py": "algorithm",
    "test_ctm_energy_implicit_chi_bump.py": "algorithm",  # 61s / 4
    "test_ctm_in_loop_chi_bump.py": "algorithm",  # 37.5s / 18
    "test_ctm_loop_core.py": "algorithm",
    "test_ctm_projector.py": "algorithm",  # 22.4s / 7
    "test_ctm_sharding_backward.py": "algorithm",
    "test_hotrg_sharding.py": "algorithm",  # 13s / 2
    "test_ipeps_ad_conv_criterion.py": "algorithm",  # 27.3s / 15
    "test_ipeps_ad_f3_fused_bwd.py": "algorithm",  # 18.5s / 3
    "test_ipeps_ad_history.py": "algorithm",
    "test_ipeps_history_lengths_1082.py": "algorithm",
    "test_ctm_warning_dedupe_1083.py": "algorithm",
    "test_ipeps_checkpoint_resume.py": "algorithm",  # 134s / 6
    "test_resume_optimizer_reinit.py": "core",
    "test_ipeps_u1sz.py": "algorithm",
    "test_metric_precond.py": "algorithm",  # 59s / 9
    "test_reduced_corner_qr.py": "algorithm",
    "test_split_ctm_energy_gauge.py": "algorithm",
    "test_sublattice_rotation.py": "algorithm",  # 89s / 24
    "test_varipeps_compare.py": "algorithm",  # external compare, skips if absent
    "test_varipeps_compare_su.py": "algorithm",  # external compare
    # #827/#824: the adjoint-method (fixed_point vs gmres) equivalence tests.
    # Drained from ``_UNBUCKETED_LEGACY`` by #982 -- this file running in no
    # gating job is how its energy assertion sat red on one platform for a
    # month (#803, then #827).  Both tests already carry an explicit
    # ``@pytest.mark.algorithm``, so the required ``-m core`` gate is
    # unchanged; this entry makes the bucket reviewed rather than accidental.
    # Cost: two D=2 chi=8 CTM gradient evaluations to conv_tol=1e-10 plus two
    # 1-step optimizations (~40s CPU).
    "test_ipeps_ad_adjoint_methods.py": "algorithm",
    # #974: the non-finite-environment convergence guard.  ``core``: a NaN
    # env certifying as converged is a silently-wrong-answer bug in the
    # required path, and the file is pure aggregation logic -- 3.96s CPU.
    "test_ctm_nonfinite_convergence_974.py": "core",
    "test_ctm_mixing_1060.py": "core",
    # #1264: Anderson acceleration of the forward CTM.  Synthetic maps and
    # spies only, no CTM converges; a few seconds for the file.
    "test_ctm_anderson_1264.py": "core",
    "test_ctm_cycle_1306.py": "core",
    "test_ctm_cycle_fermionic_1306.py": "algorithm",
    "test_ctm_implicit_eager_layout_1306.py": "algorithm",
    # #1136: projector alignment of the 2x2 sweep.  ``core``: the mechanism
    # (a known gauge plus tensor signs must be undone; what may and may not
    # pin a family), D=2 chi=6 envs and single sweeps, ~35s CPU.
    "test_ctm_projector_align_1136.py": "core",
    "test_ctm_projector_align_implicit_1275.py": "core",
    "test_ctm_projector_covariant_1275.py": "core",
    # #1275: the only test that holds D1, D2 and D3 together on the
    # degenerate state (mutants of the eigh range solve and the quarter roots
    # fail it and nothing else).  ``core`` by decision despite ~2 min CPU.
    "test_ctm_aligned_sweep_jacobian_1275.py": "core",
    "test_ctm_pair_gap_conv_tol_1275.py": "algorithm",
    # #1275 after #1286: an aligned probe sweep on symmetric envs; one D=2
    # chi=4 jitted sweep, a few seconds.
    "test_ctm_align_symmetric_probe_1275.py": "core",
    "test_ctm_align_no_generators_1275.py": "core",
    # The degenerate D=3 state end to end: SU, 2 x 250 sweeps, a converged
    # loop, an implicit-AD forward and one gradient, ~2 min CPU.
    "test_ctm_projector_align_degenerate_1136.py": "algorithm",
    # #1274: a bosonic symmetric env with in-block corner pairs is aligned.
    "test_ctm_projector_align_symmetric_1274.py": "algorithm",
    # PESS losses hand ctm_mixing to ctm_energy_implicit (#1060, Codex on
    # #1069).  Spy on the energy entry point; no CTM runs, ~3s for the file.
    "test_pess_loss_threads_mixing.py": "core",
    "test_pess_forward_check_1084.py": "core",
    "test_ad_no_converge_after_rollback.py": "core",
    # #899: the returned-energy-is-fresh guard.  ``core``: it is the
    # regression test for a wrong number coming out of ``optimize_gs_ad``,
    # which is exactly what should gate a merge, and it is cheap -- D=2
    # chi=6, 4 L-BFGS steps with a line search, 21.6s CPU for the file.
    "test_ipeps_final_energy_is_fresh_899.py": "core",
    # #983: the 2x2 projector-response guard.  ``core``: the frozen
    # projector made the gradient of the DEFAULT recipe wrong by up to 15x
    # and sometimes wrong in sign, which is a silently-wrong-answer bug on
    # the required AD path, and the file is cheap -- single CTM sweeps at
    # D=2 chi=4, 31.5s CPU for all eight tests (fused and split).
    "test_ctm_2x2_projector_backward_983.py": "core",
    "test_projector_backward_default_1028.py": "core",
    "test_flow_slope_check_1111.py": "core",
    # #1275: a plateaued flowing adjoint is kept after the slope check.
    "test_flow_plateau_1275.py": "core",
    "test_flow_plateau_degenerate_1275.py": "slow",
    # #1116 item 2: the slope-check probe must not recompile the warm
    # forward inside the backward (abstract-mesh cache key).  ~20 s CPU.
    "test_probe_mesh_context_1116.py": "core",
    # #1024: the split-CTM chi-seam layout invariant.  ``core``: a charge
    # layout that disagrees across a chi bond kills the 2x2 projector with a
    # shape error on any state whose horizontal and vertical bonds differ --
    # which is what simple update produces once truncation is free to pick
    # the bond charges (#878) -- and the invariant itself is checked at init
    # cheaply.  The end-to-end sweeps in that file carry an explicit
    # ``slow`` marker and so stay out of the gate: measured 784.7s for those
    # 3 against 11.7s for the 25 the gate does run, and they confirm the same
    # defect the init-time invariant already catches.
    # The twist primitive (#555's deferred non-planar operation).  ``core``:
    # it is pure block algebra with no CTM in it -- 1.1s for all six tests --
    # and it is the operation a non-planar fermionic reference needs to be
    # correct at all, so a regression here silently invalidates any periodic
    # oracle built on it.
    "test_twist_primitive.py": "core",
    # The HZ dφ probe's value_and_grad at the accepted α is carried into the
    # next step instead of recomputed.  ``core``: it changes what every
    # L-BFGS + Hager-Zhang optimizer step evaluates.  Mechanism tests only
    # (spied evaluation counts, a scripted line search) at D=2, chi<=6.
    "test_ls_reuse_accepted_eval.py": "core",
    # gs_reject_energy_rise: a line-search accept whose converged energy rose
    # above φ0 is rolled back.  ``core``: it gates every AD optimizer step.
    # Mechanism tests only (a mocked uphill accept), D=2 chi=4.
    "test_ad_reject_energy_rise.py": "core",
    # history["stop_reason"] names the exit that ended the AD loop (#1220).
    # ``core``: it reads every exit of the three default AD loops.  Mechanism
    # tests only (mocked line searches, a raised CTM error), D=2 chi=4.
    "test_ad_stop_reason.py": "core",
    # A step gradient or dφ probe whose adjoint solve ended above
    # CTMConfig.adjoint_residual_ceiling is refused (#1004).  ``core``: it
    # gates every implicit-AD optimizer step.  Mechanism tests only (a mocked
    # residual), D=2 chi=4, one or two steps.
    "test_adjoint_residual_ceiling_1004.py": "core",
    # The metric preconditioner normalises N by <A|N|A> so g' is invariant to
    # the CTM environment's arbitrary overall scale (phase vs bond_phase
    # differed by ~40%).  ``core``: it shapes every default (gs_metric_precond
    # =True) L-BFGS/CG direction.  D=2 chi=8 SU fixture, no AD.
    "test_metric_precond_env_norm.py": "core",
    # Hager-Zhang phi probes warm-start CTM from the step's env, not the last
    # probe's.  ``core``: it sets the env every L-BFGS + HZ probe starts from.
    # Mechanism tests only (spied env_init, a scripted line search), D=2 chi=4.
    "test_hz_probe_warm_start.py": "core",
    "test_metric_precond_1site_current_params.py": "core",
    # gs_log_probes: one log line + history record per line-search probe.
    # ``core``: diagnostics on the HZ probe path.  Mechanism tests only
    # (scripted line search, D=2 chi=4), one optimizer step each.
    "test_ipeps_probe_log.py": "core",
    # Every L-BFGS loop keeps a curvature pair when s.y > 1e-8 |s| |y|.
    # ``core``: the rule shapes every default (gs_optimizer="lbfgs") direction.
    # Mechanism tests only (a scripted rule, a spied two-loop), D=2 chi=4,
    # three steps per loop.
    "test_lbfgs_pair_rule.py": "core",
    # A run parked at a CTM fold ends with stop_reason="ctm_fold" (#1219).
    # ``core``: mechanism tests only (a scripted line search), D=2 chi=4.
    "test_ctm_fold_stop_1219.py": "core",
    # The in-CTM chi bump on the 1x1 C4v path, which the docs recommend at
    # D>=3 (#1219).  ``core``: two steps at D=2 chi=4.
    "test_c4v_chi_bump_1219.py": "core",
}


# ------------------------------------------------------------------ #
# Frozen debt: test files that predate the bucket guard.              #
# See tests/test_bucket_registry.py and issue #805.                    #
# This list may SHRINK, never grow. Fully drained (#805).             #
# ------------------------------------------------------------------ #

_UNBUCKETED_LEGACY: set[str] = set()


def pytest_collection_modifyitems(items):
    """Apply the file's bucket marker, except where an explicit ``slow`` wins.

    ``core`` is the *required* CI gate (``pytest -m core``, see
    ``.github/workflows/ci.yml``), and ``-m core`` is a positive selector: a
    test carrying both ``core`` and ``slow`` is selected by it.  So for a file
    mapped to ``core``, an explicit ``@pytest.mark.slow`` on a test has to
    *withhold* the file marker or it means nothing — the test would run in the
    required gate anyway, which is how an 8.63 GB block-sparse AD test came to
    be pointed at GitHub's ~7 GB Linux runners (#731; that fixture is 4.78 GB
    since the adjoint loop came out of the jit, but it is still the largest
    here and still marked).

    The ``algorithm`` files are deliberately left alone.  Their coexistence of
    ``algorithm`` + explicit ``slow`` is already correct and already relied on
    (e.g. ``test_split_ctm_tensor.py``, which carries both): the two
    non-core buckets select ``not core and not slow``, so a slow test in an
    ``algorithm`` file is excluded from them by the ``slow`` half regardless.
    Measured, this rule moves exactly the two tests it is meant to move —
    ``-m "core and slow"`` collected 2 items before it, both in
    ``test_ctm_root_implicit_symmetric.py``, against 17 for
    ``-m "algorithm and slow"``.
    """
    for item in items:
        marker = _FILE_MARKERS.get(item.path.name)
        if marker is None:
            continue
        if marker == "core" and item.get_closest_marker("slow") is not None:
            continue
        item.add_marker(getattr(pytest.mark, marker))

    # ``diagnostic`` is opt-in, not a bucket: measurements, research findings
    # and acceptance sweeps of engines that are not shipped yet.  They pin no
    # promise the library makes to users, so no CI job runs them; they are
    # skipped (not deselected) so ``-m slow`` still shows them as present.
    # Every diagnostic test also carries ``slow`` (explicitly, or through its
    # file's ``"slow"`` registry entry), which keeps it out of ``-m core`` and
    # ``-m "not core and not slow"`` even when the variable is set.
    if os.environ.get("TENAX_RUN_DIAGNOSTIC") != "1":
        skip_diagnostic = pytest.mark.skip(
            reason="diagnostic test (measurement / research finding / unshipped "
            "engine); set TENAX_RUN_DIAGNOSTIC=1 to run it"
        )
        for item in items:
            if item.get_closest_marker("diagnostic") is not None:
                item.add_marker(skip_diagnostic)


# ------------------------------------------------------------------ #
# Cap memory growth across tests by clearing the JAX in-memory       #
# compile cache once peak RSS crosses a threshold.                    #
#                                                                    #
# Why this matters: each AD/CTM test compiles a distinct JAX/XLA     #
# variant (different chi, charges, optimizer config, ...). The JIT   #
# cache retains compiled artifacts in memory across tests. With the  #
# fast-ipeps bucket's ~30+ AD tests this snowballs past 18 GB locally,#
# OOM-killing GH's 7 GB Linux runners (manifesting as "the runner    #
# lost communication with the server" mid-bucket).                   #
#                                                                    #
# ``jax.clear_caches()`` releases the Python-side cache references   #
# so XLA can reuse buffer slots; combined with ``gc.collect()`` it   #
# bounds peak RSS to a single test's working set (~5 GB) instead of  #
# accumulating. The persistent on-disk cache (``~/.cache/jax``, see  #
# ``tenax/__init__.py``) is preserved, so cross-session reuse still  #
# works.                                                             #
#                                                                    #
# Threshold gating: ``ru_maxrss`` is monotonic, so once a bucket's   #
# peak crosses the threshold we clear from then on, but cheap        #
# buckets that never cross stay fast forever.                        #
#                                                                    #
# Threshold tuning (measured locally, 735-test ``-m core`` run):     #
#                                                                    #
#   threshold     core peak       core time   fast-ipeps?            #
#   2 GB          3.0 GB          12m51s      OK (cleared)           #
#   4 GB          4.8 GB           9m15s      OK (cleared)           #
#   6 GB          5.6 GB           2m53s      OK (cleared @ t#44)    #
#   ∞ (no clear)  5.6 GB           2m54s      18 GB → OOM            #
#                                                                    #
# 6 GB is the sweet spot: above ``-m core`` natural peak (5.6 GB) so #
# the cheap bucket stays at baseline speed, but below the 7 GB GH    #
# Linux runner limit so fast-ipeps still engages clearing in time    #
# (its first AD-heavy test crosses 6 GB at iteration ~44, well       #
# before the without-clearing snowball reaches 7 GB OOM).            #
# ------------------------------------------------------------------ #

_RSS_CLEAR_THRESHOLD_MB = 6000


def _peak_rss_mb() -> float:
    """Peak RSS used by this process, in MB.

    ``ru_maxrss`` units differ by platform (BSD convention): macOS reports
    bytes, Linux reports KB.
    """
    import resource
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    if _peak_rss_mb() < _RSS_CLEAR_THRESHOLD_MB:
        return

    import gc

    jax.clear_caches()
    gc.collect()


# ------------------------------------------------------------------ #
# Symmetry fixtures                                                    #
# ------------------------------------------------------------------ #


@pytest.fixture
def u1():
    return U1Symmetry()


@pytest.fixture
def z2():
    return ZnSymmetry(2)


@pytest.fixture
def z3():
    return ZnSymmetry(3)


# ------------------------------------------------------------------ #
# Random key fixture                                                   #
# ------------------------------------------------------------------ #


@pytest.fixture
def rng():
    return jax.random.PRNGKey(42)


@pytest.fixture
def rng2():
    return jax.random.PRNGKey(99)


# ------------------------------------------------------------------ #
# TensorIndex fixtures                                                 #
# ------------------------------------------------------------------ #


@pytest.fixture
def u1_charges_3(u1):
    """U(1) charges [-1, 0, 1] — typical for spin-1 or bond dim 3."""
    return np.array([-1, 0, 1], dtype=np.int32)


@pytest.fixture
def u1_charges_2(u1):
    """U(1) charges [-1, 1] — typical for spin-1/2."""
    return np.array([-1, 1], dtype=np.int32)


@pytest.fixture
def idx_in_3(u1, u1_charges_3):
    """U(1) IN index with charges [-1, 0, 1], label='left'."""
    return TensorIndex.from_charges(u1, u1_charges_3, FlowDirection.IN, label="left")


@pytest.fixture
def idx_out_3(u1, u1_charges_3):
    """U(1) OUT index with dual charges [1, 0, -1], label='right'.
    This is the proper dual of idx_in_3.
    """
    return TensorIndex.from_charges(
        u1, u1.dual(u1_charges_3), FlowDirection.OUT, label="right"
    )


@pytest.fixture
def u1_index_pair(idx_in_3, idx_out_3):
    """A compatible pair of U(1) indices (IN and its dual OUT)."""
    return idx_in_3, idx_out_3


# ------------------------------------------------------------------ #
# DenseTensor fixtures                                                 #
# ------------------------------------------------------------------ #


@pytest.fixture
def small_dense_matrix(u1, rng):
    """A 3x3 DenseTensor (matrix) with U(1) indices."""
    charges = np.array([-1, 0, 1], dtype=np.int32)
    data = jax.random.normal(rng, (3, 3))
    indices = (
        TensorIndex.from_charges(u1, charges, FlowDirection.IN, label="row"),
        TensorIndex.from_charges(u1, charges, FlowDirection.OUT, label="col"),
    )
    return DenseTensor(data, indices)


@pytest.fixture
def dense_vector(u1, rng):
    """A 3-element DenseTensor (vector) with U(1) index."""
    charges = np.array([-1, 0, 1], dtype=np.int32)
    data = jax.random.normal(rng, (3,))
    idx = TensorIndex.from_charges(u1, charges, FlowDirection.IN, label="vec")
    return DenseTensor(data, (idx,))


# ------------------------------------------------------------------ #
# SymmetricTensor fixtures                                             #
# ------------------------------------------------------------------ #


@pytest.fixture
def u1_sym_tensor_2leg(u1, rng):
    """2-leg U(1)-symmetric tensor: IN x OUT, charges [-1, 0, 1]."""
    charges = np.array([-1, 0, 1], dtype=np.int32)
    indices = (
        TensorIndex.from_charges(u1, charges, FlowDirection.IN, label="in"),
        TensorIndex.from_charges(u1, u1.dual(charges), FlowDirection.OUT, label="out"),
    )
    return SymmetricTensor.random_normal(indices, rng)


@pytest.fixture
def u1_sym_tensor_3leg(u1, rng):
    """3-leg U(1)-symmetric tensor: phys x left x right."""
    phys_c = np.array([-1, 1], dtype=np.int32)
    virt_c = np.array([-1, 0, 1], dtype=np.int32)
    indices = (
        TensorIndex.from_charges(u1, phys_c, FlowDirection.IN, label="phys"),
        TensorIndex.from_charges(u1, virt_c, FlowDirection.IN, label="left"),
        TensorIndex.from_charges(u1, u1.dual(virt_c), FlowDirection.OUT, label="right"),
    )
    return SymmetricTensor.random_normal(indices, rng)


@pytest.fixture
def u1_sym_tensor_pair(u1, rng, rng2):
    """A pair of 3-leg U(1)-symmetric tensors that can be contracted on 'bond'.

    Both tensors use the SAME charge array for the shared bond leg with
    opposite flow directions (OUT for A, IN for B). Same charge array means
    position i in A's bond and position i in B's bond store the same charge
    value, so dense einsum contraction works correctly (no ordering mismatch).
    """
    phys_c = np.array([-1, 1], dtype=np.int32)
    bond_c = np.array(
        [-1, 0, 1], dtype=np.int32
    )  # same charges for both ends of shared bond

    indices_A = (
        TensorIndex.from_charges(u1, phys_c, FlowDirection.IN, label="p0"),
        TensorIndex.from_charges(u1, bond_c, FlowDirection.IN, label="bond_left"),
        TensorIndex.from_charges(
            u1, bond_c, FlowDirection.OUT, label="bond"
        ),  # OUT end of shared bond
    )
    indices_B = (
        TensorIndex.from_charges(u1, phys_c, FlowDirection.IN, label="p1"),
        TensorIndex.from_charges(
            u1, bond_c, FlowDirection.IN, label="bond"
        ),  # IN end of shared bond (same charges)
        TensorIndex.from_charges(u1, bond_c, FlowDirection.OUT, label="bond_right"),
    )
    A = SymmetricTensor.random_normal(indices_A, rng)
    B = SymmetricTensor.random_normal(indices_B, rng2)
    return A, B
