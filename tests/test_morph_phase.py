"""One-shot independent rejection pool and its permanent local-walk fallback."""

from types import SimpleNamespace

import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    Evaluator,
    GaussianProposal,
    Model,
    MorphImportance,
    MoveWeights,
    NestedImportanceSampler,
    NISResult,
)
from nismo.pool import MorphPool


def gaussian_problem():
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    model = Model(("x",), likelihood.log_prob, prior.log_prob)
    return model, prior


def ordered_sampler(monkeypatch, values, **kwargs):
    """Supply a known independent-stream realization with validation isolated."""
    q = GaussianProposal([0.0], [[1.0]])
    model = Model(("x",), lambda x: float(x[0]), q.log_prob)
    monkeypatch.setattr(
        "nismo.sampler.validate_importance",
        lambda *args: (np.empty((0, 1)), {}),
    )
    calls = []

    def draw(importance, n, rng):
        calls.append(n)
        assert n == len(values)
        return np.asarray(values, dtype=float)[:, None]

    monkeypatch.setattr("nismo.sampler.draw_importance", draw)
    monkeypatch.setattr(
        "nismo.sampler.MorphPool",
        lambda points, nlive, rng: MorphPool(
            points, nlive, SimpleNamespace(permutation=np.arange)
        ),
    )
    sampler = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=4,
        seed=12,
        morph_phase=True,
        morph_batch_size=len(values),
        move_weights={"de": 0.8, "stretch": 0.2},
        de_n_steps=40,
        de_min_accepted=1,
        **kwargs,
    )
    return sampler, calls


def test_first_passing_is_not_lowest_and_evaluations_are_cached(monkeypatch):
    sampler, calls = ordered_sampler(monkeypatch, [0, 1, 2, 3, -1, 8, 4, 0.5])
    result = sampler.run(max_iterations=2, dlogz=1e-10, print_progress=False)
    assert calls == [8]
    assert result.n_likelihood_calls == result.n_prior_calls == 8
    assert [r["replacement_theta_x"] for r in result.trace.replacements] == [8, 4]
    assert [r["n_proposed"] for r in result.trace.replacements] == [2, 1]
    assert all(
        r["likelihood_calls"] == r["n_mh_accepted"] == 0
        for r in result.trace.replacements
    )
    assert all(r["start_live_index"] == -1 for r in result.trace.replacements)
    assert result.de_settings["recovery"]["attempts"] == []
    phase = result.move_settings["morph_phase"]
    assert phase["consumed"] == 3
    assert phase["accepted"] == 2
    assert phase["rejected"] == 1
    assert phase["unused"] == 1
    assert phase["switch_iteration"] is None
    np.testing.assert_array_equal(result.dead_log_psi, [0, 1])
    np.testing.assert_allclose(result.dead_log_x, [-0.25, -0.5])


def test_pool_exhaustion_switches_once_and_counts_rejected_tail(monkeypatch):
    sampler, calls = ordered_sampler(
        monkeypatch, [0, 1, 2, 3, 8, -1, 0.5], de_adapt=True
    )
    result = sampler.run(max_iterations=4, dlogz=1e-10, print_progress=False)
    assert calls == [7]  # No refills, including after the switch.
    phase = result.move_settings["morph_phase"]
    assert phase["switch_iteration"] == 2
    assert phase["consumed"] == 3
    assert phase["accepted"] == 1
    assert phase["rejected"] == 2
    assert phase["unused"] == 0
    history = result.move_settings["history"]
    assert [row["source"] for row in history] == ["morph_phase", "walk", "walk", "walk"]
    assert set(history[1]["moves"]) == {"de", "stretch"}
    assert result.trace.replacements[1]["n_proposed"] == (
        2 + sum(m["n_proposed"] for m in history[1]["moves"].values())
    )
    assert [row["iteration"] for row in result.de_settings["history"]] == [2, 3, 4]
    assert result.n_likelihood_calls == 7 + sum(
        r["likelihood_calls"] for r in result.trace.replacements
    )


def test_batch_equal_to_nlive_falls_back_immediately(monkeypatch):
    sampler, calls = ordered_sampler(monkeypatch, [0, 1, 2, 3])
    result = sampler.run(max_iterations=1, dlogz=1e-10, print_progress=False)
    assert calls == [4]
    assert result.move_settings["morph_phase"]["switch_iteration"] == 1
    assert result.move_settings["morph_phase"]["consumed"] == 0


def test_failed_walk_includes_cached_rejections(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [0, 1, 2, 3, -1, -2], de_retries=0)
    monkeypatch.setattr("nismo.constrained._de_increment", lambda *a, **kw: np.zeros(1))
    monkeypatch.setattr(
        "nismo.constrained.propose_stretch", lambda current, *a: (current, 0.0)
    )
    with pytest.raises(ConstrainedSamplingError) as error:
        sampler.run(max_iterations=1, print_progress=False)
    assert error.value.replacement.n_proposed == 42
    assert sampler._morph_pool.consumed == 2


def test_zero_plateau_falls_back_to_independent_rejection(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [-1, 0, 1, 2, -2])
    q = sampler.importance
    sampler.model = Model(
        ("x",),
        lambda x: float(x[0]),
        lambda x: -np.inf if x[0] < 0 else float(q.log_prob(x)),
    )
    sampler.evaluate = Evaluator(sampler.model, q)

    def forbidden(*a, **kw):
        pytest.fail("zero-plateau fallback must use independent rejection")

    monkeypatch.setattr(sampler, "_draw_de", forbidden)
    result = sampler.run(max_iterations=1, print_progress=False)
    assert result.move_settings["morph_phase"]["switch_iteration"] == 1
    assert result.move_settings["history"][0]["source"] == "zero_rejection"
    assert result.trace.replacements[0]["n_prior_rejected"] >= 1
    assert result.trace.replacements[0]["likelihood_calls"] == 1


def test_early_convergence_keeps_unused_pool(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [0, 1, 2, 3, 8, 4, 5])
    result = sampler.run(max_iterations=10, dlogz=100, print_progress=False)
    assert result.termination_reason == "dlogz"
    assert result.niter == 1
    assert result.move_settings["morph_phase"]["unused"] == 2
    assert result.move_settings["morph_phase"]["switch_iteration"] is None


def test_flat_live_set_stops_without_consuming_pool(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [1] * 8)
    result = sampler.run(print_progress=False)
    assert result.termination_reason == "flat_log_psi"
    assert result.niter == 0
    assert result.move_settings["morph_phase"]["unused"] == 4
    assert result.move_settings["morph_phase"]["switch_iteration"] is None


def test_partial_ties_still_fail(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [0, 0, 2, 3, 8])
    with pytest.raises(ConstrainedSamplingError, match="strictly above"):
        sampler.run(max_iterations=1, print_progress=False)


def test_zero_prior_points_use_pool_and_preserve_mass_accounting(monkeypatch):
    sampler, _ = ordered_sampler(monkeypatch, [-1, 0, 1, 2, -2, 5, 6])
    q = sampler.importance
    sampler.model = Model(
        ("x",),
        lambda x: float(x[0]),
        lambda x: -np.inf if x[0] < 0 else float(q.log_prob(x)),
    )
    sampler.evaluate = Evaluator(sampler.model, q)
    result = sampler.run(max_iterations=1, dlogz=1e-10, print_progress=False)
    assert result.n_likelihood_calls == 5  # Both prior failures short circuit.
    assert result.n_prior_rejected == 2
    assert result.trace.replacements[0]["n_prior_rejected"] == 1
    assert result.trace.replacements[0]["replacement_theta_x"] == 5
    assert result.dead_log_psi[0] == -np.inf
    assert result.dead_log_x[0] == pytest.approx(np.log(3 / 4))


def test_mapped_likelihoods_preserve_the_morph_stream(monkeypatch):
    values = [-1, 0, 1, 2, -2, 5, 6]
    mapped = []

    def map_likelihood(points):
        for theta in points:
            mapped.append(theta[0])
            yield parallel.model.log_likelihood(theta)

    serial, _ = ordered_sampler(monkeypatch, values)
    parallel, _ = ordered_sampler(
        monkeypatch, values, morph_likelihood_map=map_likelihood
    )
    for sampler in (serial, parallel):
        q = sampler.importance
        sampler.model = Model(
            ("x",),
            lambda theta: float(theta[0]),
            lambda theta, q=q: -np.inf if theta[0] < 0 else float(q.log_prob(theta)),
        )
        sampler.evaluate = Evaluator(sampler.model, q)

    run = dict(max_iterations=2, dlogz=1e-10, print_progress=False)
    expected, actual = serial.run(**run), parallel.run(**run)
    assert mapped == [0, 1, 2, 5, 6]
    assert actual.trace.replacements == expected.trace.replacements
    assert actual.trace.dead_points == [
        pytest.approx(row, nan_ok=True) for row in expected.trace.dead_points
    ]
    assert actual.n_prior_calls == expected.n_prior_calls == 7
    assert actual.n_prior_rejected == expected.n_prior_rejected == 2
    assert actual.n_likelihood_calls == expected.n_likelihood_calls == 5
    assert actual.logz == expected.logz
    np.testing.assert_array_equal(actual.samples, expected.samples)
    np.testing.assert_array_equal(actual.posterior_weights, expected.posterior_weights)


def test_disabled_phase_preserves_draws_and_rng():
    model, q = gaussian_problem()
    kwargs = dict(
        model=model, importance=q, nlive=16, seed=20, de_n_steps=40, de_min_accepted=1
    )
    baseline = NestedImportanceSampler(**kwargs).run(
        max_iterations=4, print_progress=False
    )
    disabled = NestedImportanceSampler(
        **kwargs, morph_phase=False, morph_batch_size=1
    ).run(max_iterations=4, print_progress=False)
    np.testing.assert_array_equal(baseline.samples, disabled.samples)
    assert baseline.trace == disabled.trace
    assert baseline.n_likelihood_calls == disabled.n_likelihood_calls
    assert disabled.move_settings["morph_phase"]["generated"] == 0


def test_random_split_replay_and_saved_diagnostics(tmp_path):
    model, q = gaussian_problem()
    kwargs = dict(
        model=model,
        importance=q,
        nlive=16,
        seed=23,
        morph_phase=True,
        morph_batch_size=100,
        move_weights={"de": 8, "stretch": 2},
        de_n_steps=40,
        de_min_accepted=1,
    )
    results = [
        NestedImportanceSampler(**kwargs).run(
            max_iterations=80, dlogz=1e-10, print_progress=False
        )
        for _ in range(2)
    ]
    first, second = results
    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.trace == second.trace
    assert first.move_settings == second.move_settings
    phase = first.move_settings["morph_phase"]
    assert phase["generated"] == 100
    assert phase["initial_live"] + phase["consumed"] + phase["unused"] == 100
    assert phase["accepted"] + phase["rejected"] == phase["consumed"]
    assert phase["switch_iteration"] is not None
    first.save(tmp_path)
    restored = NISResult.load(tmp_path)
    assert restored.move_settings == first.move_settings
    assert restored.logz == first.logz


@pytest.mark.parametrize("size", [0, -1, 1.5, True, np.bool_(True), None, 3])
def test_invalid_batch_sizes(size):
    model, q = gaussian_problem()
    with pytest.raises(ValueError, match="morph_batch_size"):
        NestedImportanceSampler(
            model=model, importance=q, nlive=4, morph_phase=True, morph_batch_size=size
        )


@pytest.mark.parametrize("enabled", [1, "yes", None])
def test_phase_requires_bool(enabled):
    model, q = gaussian_problem()
    with pytest.raises(TypeError, match="morph_phase"):
        NestedImportanceSampler(model=model, importance=q, morph_phase=enabled)


def test_morph_is_no_longer_a_move():
    with pytest.raises(ValueError, match="only 'de', 'stretch', and 'rwalk'"):
        MoveWeights.resolve({"morph": 1})


def test_fitted_morph_supports_one_shot_phase(morph_dependency):
    model, _ = gaussian_problem()
    training = np.random.default_rng(8).normal(0.8, np.sqrt(0.8), size=(400, 1))
    q = MorphImportance.fit(training, parameter_names=("x",), seed=8)
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=16,
        seed=8,
        morph_phase=True,
        morph_batch_size=200,
        move_weights={"de": 8, "stretch": 2},
        de_n_steps=40,
        de_min_accepted=1,
    ).run(max_iterations=5, dlogz=1e-10, print_progress=False)
    assert result.move_settings["morph_phase"]["generated"] == 200
    assert result.move_settings["morph_phase"]["accepted"] > 0
    assert result.importance["importance_type"] == "Morph"


@pytest.mark.statistical
def test_pool_draws_match_constrained_gaussian():
    rng = np.random.default_rng(12)
    q = GaussianProposal([0.0], [[1.0]])
    evaluate = Evaluator(Model(("x",), lambda x: float(x[0]), q.log_prob), q)
    pool = MorphPool([evaluate(x) for x in q.sample(12_000, rng)], 100, rng)
    values = []
    while (point := pool.draw(0.0)) is not None:
        values.append(point.theta[0])
    assert len(values) > 5000
    assert np.mean(values) == pytest.approx(np.sqrt(2 / np.pi), abs=0.03)
    assert np.var(values) == pytest.approx(1 - 2 / np.pi, abs=0.03)
    assert abs(np.corrcoef(values[:-1], values[1:])[0, 1]) < 0.05


@pytest.mark.statistical
@pytest.mark.parametrize("batch_size", [128, 4000])
def test_complete_phase_gaussian_evidence_and_posterior(batch_size):
    model, q = gaussian_problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=64,
        seed=231,
        morph_phase=True,
        morph_batch_size=batch_size,
        move_weights={"de": 8, "stretch": 2},
        de_n_steps=80,
        de_min_accepted=1,
    ).run(dlogz=0.05, max_iterations=2000, print_progress=False)
    logz = -0.5 * (np.log(2 * np.pi * 5) + 1 / 5)
    assert result.termination_reason == "dlogz"
    assert abs(result.logz - logz) < max(0.12, 5 * result.logzerr)
    mean = result.posterior_weights @ result.samples[:, 0]
    variance = result.posterior_weights @ (result.samples[:, 0] - mean) ** 2
    assert mean == pytest.approx(0.8, abs=0.25)
    assert variance == pytest.approx(0.8, abs=0.25)
    assert np.all(np.diff(result.dead_log_psi) > 0)
