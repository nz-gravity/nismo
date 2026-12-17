"""Bounded, reproducible adaptation and fixed-length production walks."""

from types import SimpleNamespace

import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    DESettings,
    GaussianProposal,
    Model,
    NestedImportanceSampler,
    NISResult,
)
from nismo.de import AdaptiveDE


def controller():
    return AdaptiveDE(
        DESettings(n_steps=1000, min_accepted=1).resolve(30),
        target_acceptance=0.2,
        max_steps=4000,
        target_moves=60,
    )


def observation(settings, rate):
    return SimpleNamespace(
        n_proposed=settings.n_steps,
        n_mh_accepted=int(settings.n_steps * rate),
        n_constraint_passed=settings.n_steps,
        standardized_squared_displacement=0.1,
    )


def test_low_acceptance_reduces_scale_and_increases_budget_with_bounds():
    c = controller()
    first = c.current
    for i in range(100):
        previous = c.current
        c.update(observation(previous, 0.01), iteration=i + 1)
        assert c.current.n_steps <= np.ceil(1.25 * previous.n_steps)
        assert c.current.min_accepted == 1
    assert c.current.gamma == pytest.approx(0.05 * first.gamma)
    assert c.current.n_steps == 4000
    assert c.history[0]["n_steps"] == 1000
    assert c.history[0]["gamma"] == first.gamma
    assert c.history[0]["next_gamma"] < first.gamma


def test_high_acceptance_increases_scale_and_reduces_previous_budget():
    c = controller()
    for i in range(10):
        c.update(observation(c.current, 0.01), iteration=i + 1)
    for i in range(100):
        c.update(observation(c.current, 0.8), iteration=i + 11)
    assert c.current.gamma == pytest.approx(2 * c.initial.gamma)
    assert c.current.n_steps == c.initial.n_steps


@pytest.mark.parametrize(
    "kwargs",
    [
        {"de_adapt": 1},
        {"de_target_acceptance": 0},
        {"de_target_acceptance": 1},
        {"de_target_acceptance": np.nan},
        {"de_max_steps": 0},
        {"de_n_steps": 100, "de_max_steps": 99},
    ],
)
def test_invalid_adaptation_configuration(kwargs):
    q = GaussianProposal([0], [[1]])
    with pytest.raises((ValueError, TypeError)):
        NestedImportanceSampler(
            model=Model(("x",), q.log_prob, q.log_prob), importance=q, **kwargs
        )


def problem():
    prior = GaussianProposal([0], [[1]])
    likelihood = GaussianProposal([1], [[1]])
    return Model(("x",), likelihood.log_prob, prior.log_prob), prior


def test_adaptive_replay_history_and_result_round_trip(tmp_path):
    model, q = problem()
    results = [
        NestedImportanceSampler(
            model=model,
            importance=q,
            nlive=32,
            seed=19,
            de_adapt=True,
            de_n_steps=100,
            de_max_steps=300,
        ).run(max_iterations=8, print_progress=False)
        for _ in range(2)
    ]
    a, b = results
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.de_settings == b.de_settings
    assert a.de_settings["resolved"]["min_accepted"] == 5
    history = a.de_settings["history"]
    assert len(history) == 8
    for i, row in enumerate(history):
        assert row["n_steps"] == a.trace.replacements[i]["n_proposed"]
        if i:
            assert row["planned_n_steps"] == history[i - 1]["next_n_steps"]
            assert row["gamma"] == history[i - 1]["next_gamma"]
    a.save(tmp_path)
    assert NISResult.load(tmp_path).de_settings == a.de_settings


def test_explicit_minimum_is_respected_and_failed_walk_not_retried(monkeypatch):
    model, q = problem()
    settings_seen = []

    def fail(**kwargs):
        assert "max_steps" not in kwargs
        settings_seen.append(kwargs["de"])
        raise ConstrainedSamplingError("deliberate failure")

    monkeypatch.setattr("nismo.sampler.draw_constrained_de", fail)
    sampler = NestedImportanceSampler(
        model=model, importance=q, nlive=16, de_adapt=True, de_min_accepted=7, seed=19
    )
    with pytest.raises(ConstrainedSamplingError, match="deliberate"):
        sampler.run(print_progress=False)
    assert len(settings_seen) == 1
    assert settings_seen[0].min_accepted == 7
    assert sampler._de_controller.history == []


def test_disabled_adaptation_preserves_static_settings():
    model, q = problem()
    result = NestedImportanceSampler(model=model, importance=q, nlive=16, seed=19).run(
        max_iterations=3, print_progress=False
    )
    assert result.de_settings["resolved"]["min_accepted"] == 5
    assert result.de_settings["history"] == []
    assert all(row["n_proposed"] == 300 for row in result.trace.replacements)


@pytest.mark.statistical
def test_adaptive_gaussian_evidence_and_posterior():
    model, q = problem()
    result = NestedImportanceSampler(
        model=model, importance=q, nlive=64, seed=17, de_adapt=True, de_n_steps=300
    ).run(max_iterations=1000, print_progress=False)
    expected_logz = -0.5 * (np.log(4 * np.pi) + 0.5)
    weights = result.posterior_weights
    mean = weights @ result.samples[:, 0]
    variance = weights @ (result.samples[:, 0] - mean) ** 2
    assert result.termination_reason == "dlogz"
    assert result.logz == pytest.approx(expected_logz, abs=0.3)
    assert mean == pytest.approx(0.5, abs=0.2)
    assert variance == pytest.approx(0.5, abs=0.2)


@pytest.mark.parametrize("adaptive", [False, True])
def test_no_moves_abort_at_planned_budget_without_extension(monkeypatch, adaptive):
    model, q = problem()
    monkeypatch.setattr("nismo.constrained._de_increment", lambda *a, **kw: np.zeros(1))
    sampler = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=16,
        seed=19,
        de_adapt=adaptive,
        de_n_steps=4,
        de_min_accepted=1,
        de_max_steps=100,
        de_retries=0,
    )
    with pytest.raises(ConstrainedSamplingError) as error:
        sampler.run(print_progress=False)
    assert error.value.replacement.n_proposed == 4
    assert error.value.replacement.n_mh_accepted == 0


def test_one_move_suffices_but_does_not_end_walk_early(monkeypatch):
    from nismo import Evaluator, draw_constrained_de

    class Flat:
        ndim = 1

        def log_prob(self, theta):
            return np.asarray(0.0)

    evaluate = Evaluator(Model(("x",), lambda x: x[0], lambda x: 0.0), Flat())
    live = [evaluate(np.array([x])) for x in (-1.0, 1.0, 2.0)]
    calls = []

    def increment(*args, **kwargs):
        calls.append(1)
        return np.array([0.1 if len(calls) == 1 else -100.0])

    monkeypatch.setattr("nismo.constrained._de_increment", increment)
    result = draw_constrained_de(
        live=live,
        worst=0,
        threshold=0,
        evaluate=evaluate,
        rng=np.random.default_rng(1),
        de=DESettings(n_steps=7, min_accepted=1),
    )
    assert len(calls) == result.n_proposed == 7
    assert result.n_mh_accepted == 1
    assert result.point.log_psi > 0
