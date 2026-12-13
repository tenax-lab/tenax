"""The CTM convergence criterion must not certify what it cannot see (#898).

`_ctm_sv_diff` compares the corner spectrum **normalised by its sum**. That
normalisation is deliberate — under `renormalize=True` the absolute corner
scale is meaningless, so a scale-free comparison is the only one that carries
across sweeps. But it has a blind spot that is structural rather than
numerical: a rank-1 spectrum normalises to `[1, 0, ..., 0]` *whatever* the
environment is doing, so two completely different environments compare equal
to within one ulp.

The loop that reads it then exits on sweep 2 or 3 and reports success. Measured
before the fix: the returned energy was bit-identical at `max_iter` 60/120/300/
400/800, at `conv_tol` 1e-9/1e-12/1e-14 and at `chi` 8/12/24/48 — **8.8e-3
above** the fixed point the same loop reaches by sweep 41. There was no knob a
caller could turn to notice.

These tests are written against that mechanism, not against an energy. A frozen
number from a collapsed environment is a snapshot of a sweep index (#898), so
asserting one would re-freeze the bug.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tenax.algorithms._ctm_tensor_convergence import (
    _ctm_sv_diff,
    _spectrum_can_show_change,
)

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------- #
# The blind spot itself                                                  #
# --------------------------------------------------------------------- #


#: ``ctm_tensor``/``ctm_tensor_2site``'s default. The operative question is not
#: "is the diff zero" but "does the loop certify", and this is where that is
#: decided.
_DEFAULT_CONV_TOL = 1e-8


def _raw_sum_normalised_diff(a, b):
    """What `_ctm_sv_diff` computed before #898 — the blind comparison itself.

    Recomputed here rather than imported, so these tests pin the *mechanism*
    the guard protects against even after the guard makes it unreachable.
    """
    n = max(a.shape[0], b.shape[0])
    a = jnp.pad(a, (0, n - a.shape[0]))
    b = jnp.pad(b, (0, n - b.shape[0]))
    a = a / (jnp.sum(a) + 1e-15)
    b = b / (jnp.sum(b) + 1e-15)
    return float(jnp.max(jnp.abs(a - b)))


@pytest.mark.parametrize("s1,s2", [(1.0, 1e10), (1e-3, 1e7), (1e5, 1e5), (1e-4, 1.0)])
def test_two_rank_one_corners_now_report_inf_instead_of_agreement(s1, s2):
    """The fix, and the defect it replaces, in one place.

    `inf` is not a sentinel: on a rank-1 corner the true difference between the
    two environments is genuinely unbounded, because the sum-normalised
    spectrum carries no information about them. Every one of the nine loops
    that reads this already compares against `conv_tol`, so all nine fail
    closed with no change at the call site.
    """
    a = jnp.asarray([s1, 0.0, 0.0, 0.0])
    b = jnp.asarray([s2, 0.0, 0.0, 0.0])

    # The fix.
    assert float(_ctm_sv_diff(a, b)) == float("inf")

    # The defect it protects against: the raw comparison certifies, at every
    # magnitude, however far apart the two corners really are. The residue it
    # does leave is the `+1e-15` guard (about `1e-15 / min(scale)`), which
    # tracks absolute scale — the very thing `renormalize=True` exists to make
    # irrelevant.
    assert _raw_sum_normalised_diff(a, b) < _DEFAULT_CONV_TOL

    # Healthy corners at the same magnitudes are unaffected by the guard and
    # separated immediately, so the blindness belongs to the rank, not the scale.
    c = jnp.asarray([s1, 0.5 * s1, 0.1 * s1, 0.01 * s1])
    d = jnp.asarray([s2, 0.9 * s2, 0.8 * s2, 0.7 * s2])
    assert float(_ctm_sv_diff(c, d)) > 1e-2
    assert _spectrum_can_show_change(a) is False
    assert _spectrum_can_show_change(c) is True


def test_a_healthy_comparison_is_left_exactly_as_it_was():
    """The guard must be inert wherever the criterion could already see.

    Otherwise it would be trading one wrong answer for another, and every
    converged CTM in the suite would shift.
    """
    a = jnp.asarray([1.0, 0.4, 0.2, 0.05])
    b = jnp.asarray([1.0, 0.4000001, 0.2, 0.05])
    assert float(_ctm_sv_diff(a, b)) == pytest.approx(
        _raw_sum_normalised_diff(a, b), rel=0, abs=0
    )


def test_a_corner_smaller_than_the_epsilon_guard_was_already_failing_CLOSED():
    """The guard's other regime, pinned so nobody "tidies" it into blindness.

    Once `sum(sv)` drops below the `1e-15` in the denominator the raw
    comparison returns ~1.0 — the loop keeps sweeping, which is the *safe*
    direction and the opposite of the #898 failure. The rank guard now covers
    it too, so the loop is protected from both sides.
    """
    tiny = jnp.asarray([1e-30, 0.0, 0.0, 0.0])
    normal = jnp.asarray([1.0, 0.0, 0.0, 0.0])

    assert _raw_sum_normalised_diff(normal, tiny) > 0.5
    assert float(_ctm_sv_diff(normal, tiny)) == float("inf")
    assert _spectrum_can_show_change(tiny) is False


def test_the_criterion_survives_tracing():
    """The criterion must stay traceable (#898).

    Until 0.9.3 ``ctm`` and ``ctm_2site`` ran it inside ``jax.lax.while_loop``;
    every caller now runs it eagerly, and this test keeps it safe to trace.

    The first version of this guard branched on the predicate with a Python
    ``if``, which raises ``TracerBoolConversionError`` the moment the spectrum
    is a tracer -- and the eager tests all passed, because none of them traces.
    Both arms of the ``jnp.where`` are cheap, so there is no reason to branch.
    """

    def body(carry):
        sv, i = carry
        _ = _ctm_sv_diff(sv, sv * 1.01)
        return (sv, i + 1)

    for sv in ([1.0, 0.5, 0.2], [1.0, 0.0, 0.0]):
        jax.lax.while_loop(lambda c: c[1] < 2, body, (jnp.asarray(sv), 0))

    # And jit gives the same answers as eager, in both regimes.
    healthy = (jnp.asarray([1.0, 0.5, 0.2]), jnp.asarray([1.0, 0.51, 0.2]))
    blind = (jnp.asarray([1.0, 0.0, 0.0]), jnp.asarray([9.0, 0.0, 0.0]))
    assert float(jax.jit(_ctm_sv_diff)(*healthy)) == float(_ctm_sv_diff(*healthy))
    assert float(jax.jit(_ctm_sv_diff)(*blind)) == float("inf")
    assert float(_ctm_sv_diff(*blind)) == float("inf")


@pytest.mark.parametrize(
    "sv,expected,why",
    [
        ([1.0, 0.5, 0.25, 0.1], True, "healthy full-rank corner"),
        ([1.0, 1e-14, 0.0, 0.0], False, "rank 1: second value is numerical dust"),
        ([1.0, 0.0, 0.0, 0.0], False, "rank 1 exactly"),
        ([1.0], False, "a single value cannot show a shape change"),
        ([0.0, 0.0], False, "zero corner (#666)"),
        ([1.0, 1e-9, 0.0], True, "1e-9 is above the 1e-10 relative cutoff"),
    ],
)
def test_the_predicate_matches_the_collapse_detector(sv, expected, why):
    """`_spectrum_can_show_change` is deliberately `env_is_collapsed`'s twin.

    A corner the collapse detector calls dead is exactly one the convergence
    detector cannot see. If these two predicates ever drift apart, one of them
    is lying about the same environment.
    """
    assert _spectrum_can_show_change(jnp.asarray(sv)) is expected, why


def test_the_predicate_refuses_a_non_finite_corner():
    """NaN must not read as "fine to certify" — `nan > x` is False."""
    assert _spectrum_can_show_change(jnp.asarray([jnp.nan, 1.0])) is False
    assert _spectrum_can_show_change(jnp.asarray([])) is False


def test_the_predicate_is_scale_free():
    """It is a rank test, not a magnitude test."""
    base = np.array([1.0, 0.3, 0.01])
    for scale in (1e-30, 1.0, 1e30):
        assert _spectrum_can_show_change(jnp.asarray(scale * base)) is True
    for scale in (1e-30, 1.0, 1e30):
        assert (
            _spectrum_can_show_change(jnp.asarray(scale * np.array([1.0, 0.0])))
            is False
        )


# --------------------------------------------------------------------- #
# The loop must act on it                                                #
# --------------------------------------------------------------------- #


def _collapsing_pair():
    """A 2-site fixture whose 2x2 CTM corner collapses to rank 1.

    Imported from the direction-dependent-bonds test rather than rebuilt, so
    this file cannot drift into exercising a different state than the one #898
    was measured on.

    Densified, exactly as ``test_ctm_670_symmetric_2x2.py`` does with the same
    pair (slow-bucket prune, #1149).  The criterion under test
    (``_ctm_sv_diff`` + ``_spectrum_is_uninformative``) is array algebra on
    corner spectra and cannot tell the representations apart, while the
    symmetric CTM cost ~2 min per sweep (every new block shape is a fresh XLA
    compile).  The collapse itself is representation-independent: 670 asserts
    ``ctm_corner_rank == 1`` and the "could not be certified" warning on the
    dense pair.
    """
    import numpy as np
    from test_ctm_direction_dependent_bonds import _su_direction_dependent_pair

    from tenax.core.tensor import DenseTensor

    # The pre-#889 gate: its mis-wiring is what collapses this pair (see
    # ``_su_direction_dependent_pair``); the fixed gate gives rank 12.
    A, B = _su_direction_dependent_pair(pre_889_gate=True)
    return (
        DenseTensor(np.array(A.todense()), A.indices),
        DenseTensor(np.array(B.todense()), B.indices),
    )


#: The two budgets straddle the blind loop's exit.  Measured on this fixture
#: with both guards disabled (``_spectrum_can_show_change`` -> True and
#: ``_spectrum_is_uninformative`` -> False, i.e. the pre-#898 criterion): the
#: loop certifies on sweep 3, so the energy at ``max_iter=4`` is bit-identical
#: to ``max_iter=3`` (-0.424537656216 both); the guarded loop moves on to
#: -0.428340678043.  Budgets used to be (4, 12, 30) -- 46 sweeps at ~2 min each
#: and growing (every new block shape is a fresh XLA compile), 2h37m locally,
#: which timed the slow shard out at the 240 min cap on every CI run.  Since
#: the pair is densified (#1149) the guarded loop returns the same two
#: energies to 12 digits (-0.42453765621562 / -0.42834067804325) and the
#: fixture costs ~38 s instead of ~414 s.
_BUDGETS = (3, 4)


@pytest.fixture(scope="module")
def collapsed_runs():
    """One CTM run per budget on the collapsing fixture, shared by the two
    tests below: the energy each returned and the RuntimeWarnings it raised."""
    import tenax
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor_2site

    A, B = _collapsing_pair()
    gate = tenax.heisenberg_gate()
    runs = {}
    for max_iter in _BUDGETS:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            eA, eB = ctm_tensor_2site(
                A, B, chi=12, max_iter=max_iter, conv_tol=1e-9, recipe="2x2"
            )
        energy = float(compute_energy_ctm_tensor_2site(A, B, eA, eB, gate, 2))
        runtime = [w.message for w in rec if issubclass(w.category, RuntimeWarning)]
        runs[max_iter] = (energy, runtime)
    return runs


@pytest.mark.slow
def test_a_collapsed_corner_is_not_certified_and_the_budget_is_respected(
    collapsed_runs,
):
    """The behavioural claim: the answer must depend on `max_iter` again.

    Before the fix the returned environment was bit-identical at every budget
    past the sweep where the blind comparison certified, which is the
    observable signature of a criterion that exits on a quantity it cannot
    read.  After it, one more sweep must do more work -- that is the whole
    contract of `max_iter`.
    """
    energies = {k: e for k, (e, _) in collapsed_runs.items()}
    print(f"#898 budget response: {energies}")
    lo, hi = _BUDGETS
    assert energies[lo] != energies[hi], energies
    # And it is descending toward the true fixed point, not wandering.
    assert energies[hi] < energies[lo], energies


@pytest.mark.slow
def test_a_collapsed_corner_says_so_out_loud(collapsed_runs):
    """Silence was the actual damage: the caller had no way to know.

    The environment is still returned — the sweeps ran and, on this fixture,
    kept improving — but it must not be mistaken for a fixed point.
    """
    _, runtime = collapsed_runs[_BUDGETS[-1]]
    certified = [m for m in runtime if "could not be certified" in str(m)]
    assert certified, [str(m) for m in runtime]

    # The strong diagnosis, and it must be reserved for this case: the corner
    # is *still* rank-1, so the mean-field reading is a claim about the
    # environment being returned rather than about the comparison.
    # Its twin
    # (``test_a_corner_blind_on_the_penultimate_sweep_still_warns``) asserts
    # the same phrase is absent when the corner recovered -- together they pin
    # that the message says only what that run established (#903 review, P2
    # round 3).
    text = str(certified[0])
    assert "mean-field" in text, text


@pytest.mark.slow
def test_a_healthy_state_still_converges_early_and_silently():
    """The over-rejection check, and the one that would sink the fix.

    A physical state has full-rank corners, so the criterion is meaningful
    there and must still be believed: early exit preserved, no warning, and
    critically **the same answer as before the guard** — `_ctm_sv_diff` is
    inert wherever it could already see.
    """
    from tenax.algorithms._ctm_diagnostics import ctm_corner_rank
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tests._su_fixtures import physical_su_d2

    A = physical_su_d2()

    with warnings.catch_warnings():
        # Any warning at all fails this test: silence is part of the contract.
        warnings.simplefilter("error", RuntimeWarning)
        eA, eB = ctm_tensor_2site(A, A, chi=8, max_iter=60, conv_tol=1e-8, recipe="2x2")

    rank_a, rank_b = ctm_corner_rank(eA), ctm_corner_rank(eB)
    print(f"#898 healthy-state corner ranks: {rank_a}, {rank_b} (chi=8)")
    assert rank_a > 1, rank_a
    assert rank_b > 1, rank_b


# --------------------------------------------------------------------- #
# The path a user actually reaches                                       #
# --------------------------------------------------------------------- #


def test_ctm_split_compares_spectra_with_the_guarded_criterion():
    """The guard is worth nothing if a loop runs its own, unguarded comparison.

    One did.  ``ipeps_ctm_convergence`` carried its **own** ``_ctm_sv_diff`` --
    the same sum-normalised comparison without the rank test -- and that is the
    copy the public path ran: ``ipeps.py`` imported ``ctm_2site`` from there
    and called it, so every ``ipeps()`` call kept comparing ``[1, 0, ..., 0]``
    against ``[1, 0, ..., 0]`` and exiting early, while the tests above passed
    against the guarded module.  A fix that leaves the production path broken
    is worse than no fix, because the closed issue stops anyone looking.

    Asserted as **object identity**, not by re-testing the behaviour: the
    behaviour is already covered above, and what regresses is someone
    re-introducing a local definition -- which identity catches and a
    value assertion would not, since a fresh unguarded copy returns the same
    number as the guarded one on every input except the collapsed ones.

    Since 0.9.3 ``ctm`` and ``ctm_2site`` delegate to the 2x2 recipe, and
    ``ctm_split`` is the one loop left in that module; it calls the name bound
    at module scope.  ``ipeps()`` reaches the multisite loop of
    ``_ctm_tensor_convergence`` instead (pinned by the next test).
    """
    from tenax.algorithms import ipeps_ctm_convergence

    assert ipeps_ctm_convergence._ctm_sv_diff is _ctm_sv_diff, (
        "ipeps_ctm_convergence._ctm_sv_diff is not the guarded implementation "
        "from _ctm_tensor_convergence -- ctm_split compares corner spectra "
        "with an unguarded copy again (#898), so a rank-1 corner will certify "
        "as converged there no matter what this file's other tests say"
    )


def test_the_public_loop_is_the_one_ipeps_calls(monkeypatch):
    """Pin the routing the guard tests depend on.

    Since 0.9.3 ``ipeps()`` measures with the multisite loop of
    ``_ctm_tensor_convergence`` (through ``_ctm_2site_via_2x2``), which
    compares corner spectra with the guarded ``_ctm_sv_diff`` defined there.
    If the routing moves, the tests above keep passing and stop meaning
    anything -- so a spy on the guarded function asserts that ``ipeps()``
    reaches it.  The source check keeps ``ipeps_ctm_convergence``, whose
    ``ctm_split`` loop compares spectra too, on the imported copy (#898).
    """
    import inspect

    import tenax.algorithms._ctm_tensor_convergence as tensor_convergence
    from tenax.algorithms import ipeps_ctm_convergence
    from tenax.algorithms.ipeps import heisenberg_gate, ipeps
    from tenax.algorithms.ipeps_config import CTMConfig, iPEPSConfig

    guarded = tensor_convergence._ctm_sv_diff
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return guarded(*args, **kwargs)

    monkeypatch.setattr(tensor_convergence, "_ctm_sv_diff", spy)
    config = iPEPSConfig(
        max_bond_dim=2,
        num_imaginary_steps=1,
        dt=0.1,
        ctm=CTMConfig(chi=4, max_iter=3),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ipeps(heisenberg_gate(), None, config)

    assert calls, (
        "ipeps() no longer compares corner spectra with the guarded "
        "_ctm_sv_diff of _ctm_tensor_convergence, so the guard tests above are "
        "no longer about the public path -- re-point them at whatever ipeps() "
        "reaches now"
    )
    source = inspect.getsource(ipeps_ctm_convergence)
    assert "def _ctm_sv_diff" not in source, (
        "ipeps_ctm_convergence defines _ctm_sv_diff again; it must import the "
        "guarded one from _ctm_tensor_convergence (#898)"
    )


# --------------------------------------------------------------------- #
# The warning must describe the sweep the loop exited on                 #
# --------------------------------------------------------------------- #


@pytest.mark.core
def test_a_corner_that_recovers_is_not_reported_as_blind(monkeypatch):
    """A corner blind early and healthy later must not warn (#903 review, P2).

    ``blind_coords`` was accumulated with ``.add`` and never cleared, so one
    transiently rank-deficient sweep marked a coordinate for the rest of the
    run.  The loop could then converge and exit early while the post-loop
    warning still fired -- asserting *in its own text* that "the full max_iter
    budget was run instead of exiting early", which had not happened.  That is
    a false statement to the caller, and under ``-W error::RuntimeWarning`` it
    turns a successful run into a failure.

    The blindness is injected rather than fished out of a physical fixture on
    purpose.  What is under test is the bookkeeping -- *does the reported set
    describe the sweep the loop exited on* -- and a fixture that happened to
    recover would be testing the fixture's luck as much as the code.  One
    sweep reports blind, every later sweep reports the truth.

    Note the two are not independent: a genuinely blind corner forces
    ``_ctm_sv_diff`` to ``inf``, so ``converged`` cannot be true while any
    corner is blind.  The last sweep's set is therefore non-empty exactly when
    the budget ran out because of blindness -- which is what the warning says.
    """
    from tenax.algorithms import _ctm_tensor_convergence as conv
    from tests._su_fixtures import physical_su_d2

    A = physical_su_d2()
    real = conv._spectrum_can_show_change
    sweeps = {"n": 0}

    def blind_on_the_first_sweep_only(sv, *args, **kwargs):
        sweeps["n"] += 1
        if sweeps["n"] <= 1:
            return False
        return real(sv, *args, **kwargs)

    monkeypatch.setattr(
        conv, "_spectrum_can_show_change", blind_on_the_first_sweep_only
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        conv.ctm_tensor_2site(A, A, chi=8, max_iter=60, conv_tol=1e-8, recipe="2x2")

    assert sweeps["n"] > 1, (
        f"the patch was consulted {sweeps['n']} time(s), so the loop never got "
        f"past the sweep this test marks blind -- it would pass with the bug "
        f"present.  This test is only meaningful if a later, healthy sweep ran."
    )


@pytest.mark.core
def test_a_corner_blind_on_the_penultimate_sweep_still_warns(monkeypatch):
    """Budget exhausted *because* of blindness must warn, even when the final
    sweep's own spectrum is healthy (#903 review, P2 round 2).

    ``_ctm_sv_diff`` reads **both** spectra.  A corner that is blind on sweep
    ``N-1`` and healthy on sweep ``N`` still forces ``inf`` on sweep ``N``'s
    comparison, so the loop spends its whole budget without certifying -- and a
    ``blind_coords`` built from the *current* spectrum alone is empty in exactly
    that case.  The warning is suppressed precisely where it is load-bearing.

    This is the mirror image of
    ``test_a_corner_that_recovers_is_not_reported_as_blind``: that one pins
    "recovered, converged, stay silent", this one pins "recovered, still ran
    out, say so".  A set keyed on the current spectrum passes the first and
    fails this one; a set keyed on the whole comparison passes both.

    **Both predicates are faked together because production couples them.**
    ``_spectrum_can_show_change`` is the eager per-spectrum form of the test
    ``_ctm_sv_diff`` applies to each of its two arguments, so a fake that blinds
    one without the other builds a state the real code cannot reach -- and the
    test would then be measuring the fake.  Here one spectrum object is marked,
    and every question either function is asked about *that object* answers
    "uninformative", exactly as it would if the corner really were rank-1.
    """
    from tenax.algorithms import _ctm_tensor_convergence as conv
    from tests._su_fixtures import physical_su_d2

    A = physical_su_d2()
    real_can_show = conv._spectrum_can_show_change
    real_diff = conv._ctm_sv_diff
    marked: dict[str, object] = {}

    def _is_marked(sv):
        return "sv" in marked and sv is marked["sv"]

    def fake_can_show(sv, *args, **kwargs):
        if "sv" not in marked:  # the first spectrum the loop ever sees
            marked["sv"] = sv
            return False
        return False if _is_marked(sv) else real_can_show(sv, *args, **kwargs)

    def fake_diff(a, b, *args, **kwargs):
        if _is_marked(a) or _is_marked(b):
            return jnp.asarray(jnp.inf)
        return real_diff(a, b, *args, **kwargs)

    monkeypatch.setattr(conv, "_spectrum_can_show_change", fake_can_show)
    monkeypatch.setattr(conv, "_ctm_sv_diff", fake_diff)

    # Exactly two sweeps: sweep 1's spectrum is the marked (blind) one, sweep 2
    # is healthy but must still compare against it.
    with pytest.warns(RuntimeWarning, match="could not be certified") as rec:
        conv.ctm_tensor_2site(A, A, chi=8, max_iter=2, conv_tol=1e-8, recipe="2x2")

    # It must warn -- and it must not overclaim.  The returned corner is rank
    # > 1, so this environment is *uncertified*, not established to be bad.
    # Calling it a mean-field boundary that does not respond to chi would invite
    # callers to discard a healthy environment, which is the opposite of what
    # the warning is for (#903 review, P2 round 3).
    text = str(rec[0].message)
    assert "mean-field" not in text, (
        f"the recovered case must not borrow the collapsed case's diagnosis; "
        f"the corner returned here has rank > 1: {text}"
    )
    assert "recovered" in text, text


# --------------------------------------------------------------------- #
# Which diagnosis each coordinate licenses                              #
# --------------------------------------------------------------------- #


@pytest.mark.core
@pytest.mark.parametrize(
    "blind,collapsed,strong_for,weak_for",
    [
        # all collapsed: the strong diagnosis, no weak clause at all
        ({(0, 0), (1, 0)}, {(0, 0), (1, 0)}, [(0, 0), (1, 0)], []),
        # all recovered: the weak diagnosis, and "mean-field" must not appear
        ({(0, 0), (1, 0)}, set(), [], [(0, 0), (1, 0)]),
        # MIXED -- the case #903's round-3 fix got wrong (P2 round 4)
        ({(0, 0), (1, 0)}, {(0, 0)}, [(0, 0)], [(1, 0)]),
        ({(0, 0), (1, 0)}, {(1, 0)}, [(1, 0)], [(0, 0)]),
        # single coordinate, each way
        ({(0, 0)}, {(0, 0)}, [(0, 0)], []),
        ({(0, 0)}, set(), [], [(0, 0)]),
    ],
)
def test_each_coordinate_gets_only_the_diagnosis_it_licenses(
    blind, collapsed, strong_for, weak_for
):
    """A mixed sweep must name each group separately (#903 review, P2 round 4).

    Round 3 split the message by ``if collapsed_coords:`` and then listed *all*
    of ``blind_coords`` in it, so one still-collapsed coordinate pulled every
    recovered coordinate into the "mean-field number that will not respond to
    chi" claim.  That claim is licensed per coordinate, not per sweep: a
    recovered corner is full rank and its environment is merely uncertified.

    The message is a pure function precisely so this can be checked
    exhaustively.  Driving a real multisite CTM into "one coordinate collapsed,
    another recovered, on the same sweep" is far harder than the branch
    deserves, and the two end-to-end tests above cover only the uniform cases
    -- which is exactly why the mixed one survived three review rounds.
    """
    from tenax.algorithms._ctm_tensor_convergence import _blind_corner_message

    # chi=4: at chi=1 a corner still at rank 1 has its own text (tested below).
    text = _blind_corner_message(blind, collapsed, chi=4)

    # Each clause opens with "The corner at <coords>", so splitting on that
    # lead-in puts every coordinate in the same segment as its own diagnosis.
    segments = text.split("The corner at ")
    strong = next((seg for seg in segments if "STILL rank" in seg), "")
    weak = next((seg for seg in segments if "earlier sweep" in seg), "")

    if strong_for:
        assert "mean-field" in text, text
        assert strong, f"expected a still-collapsed clause: {text}"
        for c in strong_for:
            assert str(c) in strong, (
                f"{c} is still rank-1 and must be named in the strong clause, "
                f"not merely somewhere in the message: {text}"
            )
        for c in weak_for:
            assert str(c) not in strong, (
                f"{c} recovered, so it must not be swept into the mean-field "
                f"claim: {text}"
            )
    else:
        assert "mean-field" not in text, (
            f"no coordinate is still rank-1, so nothing licenses the "
            f"mean-field claim: {text}"
        )

    if weak_for:
        assert "NOT known to be bad" in text, text
        assert weak, f"expected a recovered clause: {text}"
        for c in weak_for:
            assert str(c) in weak, (
                f"{c} recovered and must be named in the uncertified clause: {text}"
            )
        for c in strong_for:
            assert str(c) not in weak, (
                f"{c} is still rank-1 and must not be described as recovered: {text}"
            )
    else:
        assert "recovered" not in text, (
            f"every coordinate is still rank-1, so there is no recovered "
            f"group to describe: {text}"
        )


# --------------------------------------------------------------------- #
# Why a corner is blind: chi=1, a broken corner, or rank 1 above chi=1  #
# --------------------------------------------------------------------- #


def _clause_with(text, marker):
    """The one per-corner clause of the blind message that contains ``marker``.

    Every per-corner clause opens with "The corner at <coords>", so a split on
    that lead-in gives one segment per clause after the header.  The tests
    assert on the segment, not on the whole text, because the header names
    every cause in general terms: only the segment ties a corner to its cause.
    """
    segments = [s for s in text.split("The corner at ")[1:] if marker in s]
    assert len(segments) == 1, f"expected one clause with {marker!r}: {text}"
    return segments[0]


@pytest.mark.core
def test_at_chi_1_the_message_says_raise_chi_not_collapse():
    """At ``chi=1`` rank 1 is forced, so the collapse text is false there.

    Every corner is a 1x1 matrix at ``chi=1``, so its sum-normalised spectrum
    is ``[1]`` however the environment moves, and the criterion is blind for
    any state with ``D > 1`` (``_forced_corner_rank``, #903 review P1 round
    2).  The text for a corner still at rank 1 above ``chi=1`` describes a
    collapse whose energy does not respond to chi.  At ``chi=1`` the energy can
    respond: the uniform state of ``test_ipeps_2site_energy.py`` gives
    -0.64987 at chi 1 and -0.65431 at chi 2.  It can also move with
    ``max_iter`` alone: decoupled chains give the same energy at chi 1 and 4,
    0.17812 after 2 sweeps and 0.18623 after 10
    (``test_a_rank_1_corner_does_not_mean_a_converged_energy``).  So the text
    advises a larger chi, the only way to a corner the criterion can read, and
    a second budget.
    """
    from tenax.algorithms._ctm_tensor_convergence import _blind_corner_message

    coords = {(0, 0), (1, 0)}
    text = _blind_corner_message(coords, coords, chi=1)

    clause = _clause_with(text, "1x1")
    for c in coords:
        assert str(c) in clause, text
    assert "Raise chi" in clause, text
    assert "two values of max_iter" in clause, text
    for claim in ("STILL rank", "mean-field", "respond to chi"):
        assert claim not in text, f"{claim!r} is false at chi=1: {text}"


@pytest.mark.core
@pytest.mark.parametrize("chi", [1, 4])
def test_a_zero_or_non_finite_corner_is_called_broken_not_rank_1(chi):
    """A corner with no spectrum to read gets its own text (#903).

    ``_spectrum_is_uninformative`` refuses a zero or non-finite spectrum as
    well as a rank-1 one, and the loop put all of them in the "STILL rank <= 1
    ... mean-field number" clause.  A NaN environment gives no mean-field
    number, and at ``chi=1`` a larger chi is not the known cure.
    """
    from tenax.algorithms._ctm_tensor_convergence import _blind_corner_message

    coords = {(0, 0), (1, 0)}
    text = _blind_corner_message(coords, coords, broken=coords, chi=chi)

    clause = _clause_with(text, "zero or non-finite")
    for c in coords:
        assert str(c) in clause, text
    for claim in ("STILL rank", "mean-field", "Raise chi", "1x1"):
        assert claim not in text, f"{claim!r} does not fit a broken corner: {text}"


@pytest.mark.core
@pytest.mark.parametrize(
    "chi,blind,collapsed,broken,cause_of",
    [
        (
            4,
            {(0, 0), (1, 0), (0, 1)},
            {(0, 0), (1, 0)},
            {(0, 0)},
            {
                (0, 0): "zero or non-finite",
                (1, 0): "STILL rank",
                (0, 1): "earlier sweep",
            },
        ),
        (
            1,
            {(0, 0), (1, 0)},
            {(0, 0), (1, 0)},
            {(1, 0)},
            {(1, 0): "zero or non-finite", (0, 0): "1x1"},
        ),
    ],
)
def test_each_corner_is_named_only_with_its_own_cause(
    chi, blind, collapsed, broken, cause_of
):
    """One sweep can hold several causes, and each corner gets only its own.

    The per-coordinate rule of
    ``test_each_coordinate_gets_only_the_diagnosis_it_licenses``, with the two
    new causes: a broken corner and the forced rank of ``chi=1``.
    """
    from tenax.algorithms._ctm_tensor_convergence import _blind_corner_message

    text = _blind_corner_message(blind, collapsed, broken=broken, chi=chi)

    for c, cause in cause_of.items():
        clause = _clause_with(text, cause)
        assert str(c) in clause, f"{c} must be named with {cause!r}: {text}"
        for other, other_cause in cause_of.items():
            if other_cause != cause:
                assert str(other) not in clause, (
                    f"{other} must not be named with {cause!r}: {text}"
                )


@pytest.mark.core
@pytest.mark.parametrize("chi", [2, 12])
def test_rank_1_above_chi_1_names_the_exact_case_and_the_collapse(chi):
    """Above ``chi=1`` a rank-1 corner is exact or collapsed: the text gives both.

    The criterion can decide neither, and neither is a fact about the energy:

    * the dimer state of ``test_ipeps_2site_energy.py`` keeps rank-1 corners at
      every budget, and its energy is exact;
    * decoupled chains keep exact rank-1 corners while their edge tensors
      still converge, so the energy moves with ``max_iter``
      (``test_a_rank_1_corner_does_not_mean_a_converged_energy``);
    * the pair of this file's ``_collapsing_pair`` keeps rank-1 corners, and
      its energy reaches one value, the same at every ``max_iter`` from 60 to
      240 and every ``chi`` from 8 to 24 (``_E_DENSE_2X2`` in
      ``test_ctm_670_symmetric_2x2.py``) -- so "NOT a converged fixed point"
      is false there, whatever the state is.

    So the clause names both readings as possibilities, and the check that
    tells a moving energy from a settled one.
    """
    from tenax.algorithms._ctm_tensor_convergence import _blind_corner_message

    text = _blind_corner_message({(0, 0)}, {(0, 0)}, chi=chi)

    clause = _clause_with(text, "STILL rank <= 1")
    assert "(0, 0)" in clause, text
    assert "no correlation crosses that corner" in clause, text
    assert "collapse" in clause and "mean-field" in clause, text
    assert "two values of max_iter" in clause, text
    for claim in ("NOT a converged fixed point", "energy is then exact"):
        assert claim not in clause, f"{claim!r} is not known here: {text}"


@pytest.mark.core
@pytest.mark.parametrize(
    "sv,broken",
    [
        ([1.0, 0.5], False),
        ([1.0, 0.0, 0.0], False),  # rank 1 is a low rank, not a broken corner
        ([0.0, 0.0], True),
        ([float("nan"), 1.0], True),
        ([1.0, 0.5, float("nan")], True),  # non-finite in the tail only (#903)
        ([float("inf"), 1.0], True),
        ([], True),
    ],
)
def test_a_broken_spectrum_is_one_with_nothing_to_read(sv, broken):
    """Zero, empty or non-finite: the spectra the healthy test refuses (#903)."""
    from tenax.algorithms._ctm_tensor_convergence import _spectrum_is_broken

    assert _spectrum_is_broken(jnp.asarray(sv, dtype=jnp.float64)) is broken


def _blind_warning_text(rec):
    """The text of the one "could not be certified" warning in ``rec``."""
    texts = [str(w.message) for w in rec if "could not be certified" in str(w.message)]
    assert len(texts) == 1, [str(w.message)[:80] for w in rec]
    return texts[0]


@pytest.mark.core
def test_the_loop_gives_the_chi_1_text_at_chi_1():
    """End to end: the multisite loop passes its ``chi`` to the message.

    On eb30e700 this run gave the text for a corner still at rank 1, with
    "will not respond to chi".
    """
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tests._su_fixtures import physical_su_d2

    A = physical_su_d2()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ctm_tensor_2site(A, A, chi=1, max_iter=3, conv_tol=1e-9, recipe="2x2")

    text = _blind_warning_text(rec)
    clause = _clause_with(text, "1x1")
    assert "(0, 0)" in clause and "(1, 0)" in clause, text
    assert "STILL rank" not in text and "respond to chi" not in text, text


@pytest.mark.core
@pytest.mark.parametrize("kind", ["zero", "nan"])
def test_the_loop_calls_a_zero_or_nan_corner_broken(kind):
    """End to end: the multisite loop finds a broken corner and says so.

    An all-zero site tensor gives all-zero corners, and one NaN entry gives
    non-finite ones.  On eb30e700 both runs gave the text for a corner still at
    rank 1, with "mean-field number".
    """
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.core.tensor import DenseTensor
    from tests._su_fixtures import physical_su_d2

    A = physical_su_d2()
    data = np.array(A.todense())
    if kind == "zero":
        data[...] = 0.0
    else:
        data[0, 0, 0, 0, 0] = np.nan
    bad = DenseTensor(jnp.asarray(data), A.indices)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ctm_tensor_2site(bad, bad, chi=4, max_iter=3, conv_tol=1e-9, recipe="2x2")

    text = _blind_warning_text(rec)
    clause = _clause_with(text, "zero or non-finite")
    assert "(0, 0)" in clause and "(1, 0)" in clause, text
    assert "STILL rank" not in text and "mean-field" not in text, text


def _decoupled_chain_pair(seed=7):
    """Decoupled horizontal chains, D=2: the u and d legs carry only index 0.

    No correlation crosses a corner of this state, so its corners are exactly
    rank 1 at any chi.  Its edge tensors are the chains' boundary vectors,
    which a CTM sweep reaches only by power iteration.
    """
    from tenax.core.tensor import DenseTensor
    from tests._su_fixtures import physical_su_d2

    # (u, d, l, r, phys), D=2 and d=2, trivial charges.
    indices = physical_su_d2().indices
    pair = []
    for key in jax.random.split(jax.random.PRNGKey(seed)):
        data = (
            jnp.zeros((2, 2, 2, 2, 2)).at[0, 0].set(jax.random.normal(key, (2, 2, 2)))
        )
        pair.append(DenseTensor(data / jnp.linalg.norm(data), indices))
    return pair


@pytest.mark.core
def test_a_rank_1_corner_does_not_mean_a_converged_energy():
    """Exact rank-1 corners, and an energy that still moves with ``max_iter``.

    The corners of decoupled chains are exactly rank 1, so every comparison is
    blind.  The edge tensors still converge: at chi=4 the energy is 0.17812
    after 2 sweeps and 0.18623 after 10 (chi=1 gives the same numbers).  A text
    that called this energy exact would be wrong by 8e-3 after 2 sweeps, so the
    clause must point to a second budget.
    """
    import tenax
    from tenax.algorithms._ctm_diagnostics import ctm_corner_rank
    from tenax.algorithms._ctm_tensor_convergence import ctm_tensor_2site
    from tenax.algorithms._ctm_tensor_energy import compute_energy_ctm_tensor_2site

    A, B = _decoupled_chain_pair()
    energy, text = {}, {}
    for max_iter in (2, 10):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            eA, eB = ctm_tensor_2site(
                A, B, chi=4, max_iter=max_iter, conv_tol=1e-10, recipe="2x2"
            )
        # Regime: the corners are rank 1 at both budgets.
        assert (ctm_corner_rank(eA), ctm_corner_rank(eB)) == (1, 1), max_iter
        energy[max_iter] = float(
            compute_energy_ctm_tensor_2site(A, B, eA, eB, tenax.heisenberg_gate(), 2)
        )
        text[max_iter] = _blind_warning_text(rec)

    # Regime: the energy still moves between the two budgets.
    assert abs(energy[10] - energy[2]) > 1e-3, energy
    clause = _clause_with(text[2], "STILL rank <= 1")
    assert "(0, 0)" in clause and "(1, 0)" in clause, text[2]
    assert "two values of max_iter" in clause, text[2]


# --------------------------------------------------------------------- #
# A genuinely rank-1 fixed point is not a collapse                      #
# --------------------------------------------------------------------- #


@pytest.mark.core
@pytest.mark.parametrize(
    "sv,max_rank,uninformative,why",
    [
        # D=1: chi may be 4, but the corner cannot carry more than one
        # singular value, so rank 1 IS full rank -- there is nothing the
        # criterion is failing to see.
        ([1.0, 0.0, 0.0, 0.0], 1, False, "D=1 padded to chi=4: full rank"),
        ([1.0], 1, False, "D=1 at chi=1: full rank"),
        # The defect #898 targets: the corner COULD have carried 4, and does
        # not.  That is a collapse and must still fail closed.
        ([1.0, 0.0, 0.0, 0.0], 4, True, "rank 1 of an attainable 4: collapsed"),
        ([1.0, 0.5, 0.0, 0.0], 4, False, "rank 2: informative either way"),
        # Without a bound the caller has told us nothing, so keep the
        # conservative reading -- rank 1 is treated as blind.
        ([1.0, 0.0, 0.0, 0.0], None, True, "no bound: fail closed"),
        # A dead corner stays uninformative whatever the bound says.
        ([0.0, 0.0], 1, True, "zero corner is not a fixed point"),
    ],
)
def test_full_attainable_rank_is_not_a_collapse(sv, max_rank, uninformative, why):
    """rank <= 1 means "collapsed" only if a higher rank was reachable (#903 P1).

    The guard equated rank-1 with collapse.  For ``D=1`` -- an exact product
    state, which this project supports and tests -- every corner is
    legitimately rank 1 *at the exact fixed point*.  Those states could
    therefore never converge: measured before this fix,
    ``ctm(D=1, chi=4, max_iter=20)`` returned ``converged=False`` with
    ``diff=inf`` after burning the full budget, and ``_ctm_sv_diff(sv, sv)``
    -- a spectrum against *itself* -- returned ``inf``.

    What distinguishes the two is not the rank but whether a higher rank was
    available: ``_forced_corner_rank(D_doublelayer)``.  The comparison is blind
    only when the corner could have carried more and does not.  ``chi`` is not
    part of the bound (round 2 of the review): at ``chi=1`` with ``D > 1`` the
    comparison stays blind (``test_the_rank_ceiling_comes_from_the_state_not_from_chi``).
    """
    from tenax.algorithms._ctm_tensor_convergence import _spectrum_is_uninformative

    got = bool(_spectrum_is_uninformative(jnp.asarray(sv), max_rank=max_rank))
    assert got is uninformative, f"{why}: expected {uninformative}, got {got}"


@pytest.mark.core
def test_a_d1_product_state_converges_and_does_not_warn():
    """The end-to-end case: `TestProductStateEnergy`'s state (#903 P1).

    Its energy was always right -- the environment is exact -- so no test
    failed.  What broke was the *convergence report*: `converged=False`,
    `diff=inf`, the full budget burned, and `ipeps()` emitting "CTM did not
    converge" for a state that had converged exactly. That is the same
    silent-wrongness #898 exists to remove, pointing the other way.
    """
    import warnings as _w

    from tenax.algorithms.ipeps_config import CTMConfig
    from tenax.algorithms.ipeps_ctm_convergence import ctm

    A = jnp.zeros((1, 1, 1, 1, 2)).at[0, 0, 0, 0, 0].set(1.0)

    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        _, info = ctm(A, CTMConfig(chi=4, max_iter=20, conv_tol=1e-8), return_meta=True)

    assert bool(info.converged), (
        f"a D=1 product state is an exact CTM fixed point; it reported "
        f"converged={info.converged} after {info.n_iter} sweeps with "
        f"diff={float(info.diff)}"
    )
    assert int(info.n_iter) < 20, (
        f"it should exit early, not burn the budget: {info.n_iter} sweeps"
    )


@pytest.mark.core
@pytest.mark.parametrize(
    "bond_dim,expected,why",
    [
        (1, 1, "D=1: the state itself cannot carry more, so rank 1 is exact"),
        (4, 4, "D=2: rank 1 is a collapse whatever chi is"),
        (9, 9, "D=3: likewise"),
    ],
)
def test_the_rank_ceiling_comes_from_the_state_not_from_chi(bond_dim, expected, why):
    """``chi`` must not enter the ceiling (#903 review, P1 round 2).

    The first version took ``min(chi, D_doublelayer)``, on the reasoning that
    rank 1 says nothing about collapse whenever rank 1 is all that was on
    offer.  The first half of that is true for ``chi == 1`` as well as
    ``D == 1``; the second half is not.

    At ``chi = 1`` with ``D > 1`` the corner is 1x1, so its sum-normalised
    spectrum is ``[1]`` **however the environment moves** -- which is #898's
    blindness precisely, not an exact fixed point.  Certifying there would
    report success on the first eligible comparison of an environment that has
    not converged.  Only ``D == 1`` makes the environment exact by
    construction, because then the *state* has nothing more to express.

    So the ceiling is a property of the state alone.  A small ``chi`` makes the
    comparison less able to see, which is a reason to stay fail-closed, never a
    licence to certify.
    """
    from tenax.algorithms._ctm_tensor_convergence import _forced_corner_rank

    for chi in (1, 2, 8, 64):
        got = _forced_corner_rank(bond_dim)
        assert got == expected, f"chi={chi}, {why}: expected {expected}, got {got}"


@pytest.mark.core
def test_every_wrapper_of_the_criterion_forwards_the_rank_bound():
    """No re-export or wrapper may swallow ``max_rank`` (#903 review).

    ``ad_utils`` imports the criterion **aliased** -- ``_ctm_sv_diff as
    _ctm_sv_diff_tensor`` -- and wraps it again as ``_ctm_sv_diff_local``.  A
    grep for ``_ctm_sv_diff(`` matches neither, which is exactly how that
    production caller was missed twice while the surrounding commits claimed
    "all eleven call sites".  A wrapper that drops the argument silently
    reinstates the bug on the path it covers.

    This asserts the behaviour rather than the spelling: a bound that makes the
    bare criterion informative must do the same through the wrapper.
    """
    from tenax.algorithms._ctm_tensor_convergence import _ctm_sv_diff
    from tenax.algorithms.ad_utils import _ctm_sv_diff_local

    sv = jnp.asarray([1.0, 0.0, 0.0, 0.0])

    # D=1: the ceiling is 1, so an identical comparison is a fixed point.
    assert jnp.isfinite(_ctm_sv_diff(sv, sv, max_rank=1)), "bare criterion"
    assert jnp.isfinite(_ctm_sv_diff_local(sv, sv, max_rank=1)), (
        "the ad_utils wrapper dropped max_rank; a D=1 product state would burn "
        "the whole budget on every AD forward evaluation"
    )
    # D>=2: still fail-closed through both, which is the property to keep.
    assert not jnp.isfinite(_ctm_sv_diff(sv, sv, max_rank=4)), "bare criterion"
    assert not jnp.isfinite(_ctm_sv_diff_local(sv, sv, max_rank=4)), "wrapper"


class _FakeIndex:
    def __init__(self, dim):
        self.dim = dim


class _FakeTensor:
    """Minimal stand-in: the accessor only reads ``indices`` and ``labels``."""

    def __init__(self, dims, labels):
        self.indices = tuple(_FakeIndex(d) for d in dims)
        self._labels = labels

    def labels(self):
        return self._labels


@pytest.mark.core
@pytest.mark.parametrize(
    "dims,expected,why",
    [
        ((1, 1, 1, 1, 2), 1, "every virtual leg is 1: a true product state"),
        ((1, 1, 4, 4, 2), 4, "chain embedding -- l,r carry correlations"),
        ((4, 4, 1, 1, 2), 4, "the same, transposed: order must not matter"),
        ((1, 2, 1, 1, 2), 2, "a single nontrivial leg is enough"),
        ((2, 2, 2, 2, 2), 2, "isotropic D=2"),
    ],
)
def test_the_exemption_needs_every_virtual_leg_to_be_trivial(dims, expected, why):
    """Rank-one is exempt only if *all* virtual dims are 1 (#903 review, P1).

    The accessor read ``indices[0]`` alone.  For a supported anisotropic state
    such as a chain embedding with ``(u, d, l, r) = (1, 1, 4, 4)`` that reports
    ``1`` purely because the *first* leg is trivial; the call sites then pass
    ``max_rank=1`` and every positive rank-one corner is accepted as
    informative, while the horizontal bonds still carry correlations and the
    edges may still be moving.  That silently reinstates the premature
    convergence #898 exists to remove.

    **A wrong bound is worse than a missing one.**  Omitting ``max_rank``
    fails closed; computing it wrongly fails *open*, and nothing downstream can
    tell the difference.  The transposed case is included because reading one
    fixed position passes any test that happens to put the large leg first.

    Physical legs are excluded by label, so the same accessor serves a site
    tensor and a double layer (which has none).
    """
    from tenax.algorithms._ctm_tensor_convergence import (
        _forced_corner_rank,
        _max_virtual_bond_dim,
    )

    t = _FakeTensor(dims, ("u", "d", "l", "r", "phys")[: len(dims)])
    got = _max_virtual_bond_dim(t)
    assert got == expected, f"{why}: expected {expected}, got {got}"

    # And the consequence that matters: only the all-trivial state is exempt.
    bound = _forced_corner_rank(got**2)
    sv = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    exempt = bool(jnp.isfinite(_ctm_sv_diff(sv, sv, max_rank=bound)))
    assert exempt is (expected == 1), (
        f"{why}: rank-1 exemption should be {expected == 1} but bound={bound} "
        f"gave {exempt}"
    )


@pytest.mark.core
@pytest.mark.parametrize(
    "sv,uninformative,why",
    [
        ([1.0, 0.5, float("nan")], True, "NaN in the tail, healthy leading value"),
        ([1.0, 0.5, float("inf")], True, "inf in the tail"),
        ([1.0, float("nan"), 0.25], True, "NaN in the middle"),
        ([1.0, 0.5, 0.25], False, "wholly finite: unchanged"),
    ],
)
def test_a_non_finite_value_anywhere_fails_closed(sv, uninformative, why):
    """Every element must be finite, not just ``sv[0]`` (#903 review, P1).

    A block-sparse corner can go non-finite in one block while the others stay
    healthy, so ``[1, 0.5, nan]`` reaches the criterion with a perfectly good
    leading value.  Checking ``sv[0]`` alone called that informative;
    ``_ctm_sv_diff`` then returned **NaN**, and the Python loops compare
    ``diff >= conv_tol``, which is ``False`` for NaN.  The corrupted
    environment was therefore certified as converged -- silently, and by the
    guard whose entire purpose is to refuse exactly that.

    NaN is the dangerous case precisely because it is not "large": every
    ordering comparison against it is false, so it passes any threshold test
    written the natural way.
    """
    from tenax.algorithms._ctm_tensor_convergence import _spectrum_is_uninformative

    got = bool(_spectrum_is_uninformative(jnp.asarray(sv)))
    assert got is uninformative, f"{why}: expected {uninformative}, got {got}"

    if uninformative:
        healthy = jnp.asarray([1.0, 0.5, 0.25])
        diff = _ctm_sv_diff(jnp.asarray(sv), healthy)
        assert jnp.isinf(diff), (
            f"{why}: the comparison must fail closed with inf, not NaN -- "
            f"`diff >= conv_tol` is False for NaN, which certifies: got {diff}"
        )


@pytest.mark.core
def test_two_empty_spectra_fail_closed_instead_of_raising():
    """An empty block-sparse corner must exhaust the budget, not crash (#903).

    ``_corner_singular_values`` returns an empty array when a
    ``SymmetricTensor`` corner has no populated blocks.  If that persists
    across consecutive sweeps both arguments are empty, and the reduction
    inside ``_ctm_sv_diff`` raised on the empty array *before* the guard could
    return its fail-closed value -- turning a diagnosable non-convergence into
    a `ValueError` from inside the criterion.
    """
    empty = jnp.asarray([])
    diff = _ctm_sv_diff(empty, empty)
    assert jnp.isinf(diff), f"expected inf, got {diff}"
    # And the mixed case still fails closed rather than comparing lengths.
    assert jnp.isinf(_ctm_sv_diff(empty, jnp.asarray([1.0, 0.5])))


@pytest.mark.core
@pytest.mark.parametrize(
    "cell,exempt,why",
    [
        ({"a": (1, 1, 1, 1, 2), "b": (1, 1, 1, 1, 2)}, True, "uniformly trivial"),
        ({"a": (1, 1, 1, 1, 2), "b": (4, 4, 4, 4, 2)}, False, "one rich site"),
        ({"a": (4, 4, 4, 4, 2), "b": (1, 1, 1, 1, 2)}, False, "same, order swapped"),
        ({"a": (1, 1, 1, 1, 2), "b": (1, 1, 4, 4, 2)}, False, "one anisotropic site"),
    ],
)
def test_one_global_bound_per_cell_can_never_under_cover(cell, exempt, why):
    """The bound is the max over EVERY site, and nothing finer (#898, #916).

    Six successive per-corner derivations were each a correct fix to the last
    and each still under-covered: ``indices[0]``; ``min`` across sites; ``max``
    across sites; per coordinate; ``{c} | neighbours(c)`` -- which still misses
    the *diagonal* sites of the four-site plaquettes the ``2x2`` projectors are
    built from.  Every miss failed **open**: too small a bound certifies a
    collapsed corner, and no downstream signal distinguishes that from a real
    fixed point.

    A global max cannot under-cover, in any recipe, by construction.  The price
    is that a legitimate ``D=1`` coordinate inside a heterogeneous cell is no
    longer exempt and spends its budget instead -- the safe direction, and the
    exemption only ever mattered for *uniformly* trivial states, where the
    global max is still 1.  That is the first row below; the rest are the cases
    where being conservative is the whole point.
    """
    from tenax.algorithms._ctm_tensor_convergence import (
        _forced_corner_rank,
        _max_virtual_bond_dim,
    )

    sites = {k: _FakeTensor(d, ("u", "d", "l", "r", "phys")) for k, d in cell.items()}
    bound = _forced_corner_rank(
        max(_max_virtual_bond_dim(A) ** 2 for A in sites.values())
    )
    sv = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    got = bool(jnp.isfinite(_ctm_sv_diff(sv, sv, max_rank=bound)))
    assert got is exempt, f"{why}: exemption should be {exempt}, bound={bound}"


def _aniso_site(du, dd, dl, dr, d=2, seed=0):
    """An iPEPS site tensor with independently chosen virtual bond dims."""
    from tenax.core.index import FlowDirection, TensorIndex
    from tenax.core.symmetry import U1Symmetry
    from tenax.core.tensor import DenseTensor

    sym = U1Symmetry()
    zeros = lambda n: np.zeros(n, dtype=np.int32)  # noqa: E731
    data = jax.random.normal(jax.random.PRNGKey(seed), (du, dd, dl, dr, d))
    data = data / (jnp.linalg.norm(data) + 1e-10)
    return DenseTensor(
        data,
        (
            TensorIndex.from_charges(sym, zeros(du), FlowDirection.OUT, label="u"),
            TensorIndex.from_charges(sym, zeros(dd), FlowDirection.IN, label="d"),
            TensorIndex.from_charges(sym, zeros(dl), FlowDirection.OUT, label="l"),
            TensorIndex.from_charges(sym, zeros(dr), FlowDirection.IN, label="r"),
            TensorIndex.from_charges(sym, zeros(d), FlowDirection.OUT, label="phys"),
        ),
    )


def test_a_coordinate_fed_by_a_richer_neighbour_is_still_covered():
    """The bound must not be keyed to the coordinate a corner is STORED under.

    #903's review P1, and the defect #916 fixes.  In the ``2x2`` recipe
    ``_ctm_tensor_sweep_multisite`` builds a destination's C1 from a
    *neighbour's* double layer, so ``envs[c].C1`` is not necessarily produced
    by the site at ``c``.  An all-``D=1`` coordinate fed by a richer neighbour
    can therefore reach a corner rank above what its own tensor implies, and a
    per-coordinate bound hands it ``max_rank=1`` -- which exempts its collapsed
    corner from the criterion and certifies it.  Every miss in that family
    failed **open**.

    This is the black-box discriminator, and it is the part the sibling
    ``test_one_global_bound_per_cell_can_never_under_cover`` cannot supply:
    that test computes the bound in its own body, so it asserts its own
    arithmetic and passes whatever the production keying does.  Here the
    collapse warning has to *name* the under-covered coordinate.  Measured:
    keyed per coordinate the warning names only ``(0,1), (1,0), (1,1)`` and
    silently omits ``(0,0)``; with one global bound it names all four.

    The cell is anisotropic so that ``(0,0)`` is all-``D=1`` while its
    neighbours carry bonds of 2 -- row 0 horizontal and column 0 vertical are
    1, row 1 and column 1 are 2, which keeps every shared bond consistent
    under the 2x2 wrap.
    """
    from tenax.algorithms._ctm_tensor_convergence import _ctm_tensor_multisite

    cell = {
        (0, 0): _aniso_site(1, 1, 1, 1, seed=1),  # the under-covered coordinate
        (0, 1): _aniso_site(2, 2, 1, 1, seed=2),
        (1, 0): _aniso_site(1, 1, 2, 2, seed=3),
        (1, 1): _aniso_site(2, 2, 2, 2, seed=4),
    }
    neighbors = {
        (r, c): {
            "top": ((r - 1) % 2, c),
            "bottom": ((r + 1) % 2, c),
            "left": (r, (c - 1) % 2),
            "right": (r, (c + 1) % 2),
        }
        for (r, c) in cell
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ctm_tensor_multisite(
            cell, neighbors, chi=4, max_iter=3, conv_tol=1e-12, recipe="2x2"
        )

    collapse = [str(w.message) for w in caught if "is STILL rank" in str(w.message)]
    assert collapse, "no collapse diagnosis was emitted at all"
    named = collapse[0]
    assert "(0, 0)" in named, (
        "the all-D=1 coordinate (0, 0) was exempted from the criterion: its "
        "corner is built from a richer neighbour, so a bound keyed to (0, 0) "
        "itself under-covers and certifies a collapsed corner. Warning was: "
        f"{named}"
    )
