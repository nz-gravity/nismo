from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from nismo import (
    DESettings,
    Evaluator,
    GaussianProposal,
    Model,
    NestedImportanceSampler,
    NISResult,
    draw_constrained_de,
)
from nismo.constrained import _de_increment


@pytest.mark.parametrize(
    "ndim,steps,minimum", [(1, 300, 5), (30, 300, 5), (40, 400, 5)]
)
def test_defaults_and_independent_resolution(ndim, steps, minimum):
    resolved = DESettings().resolve(ndim)
    assert resolved.n_steps == steps
    assert resolved.min_accepted == minimum
    assert resolved.gamma == 2.38 / np.sqrt(2 * ndim)
    assert DESettings(min_accepted=2).resolve(ndim).n_steps == steps
    assert DESettings(n_steps=5000).resolve(ndim).min_accepted == minimum
    with pytest.raises(FrozenInstanceError):
        resolved.jitter = 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_steps": 0},
        {"n_steps": True},
        {"n_steps": 2.5},
        {"min_accepted": 0},
        {"min_accepted": -1},
        {"min_accepted": True},
        {"min_accepted": 1.5},
        {"gamma": 0},
        {"gamma": -1},
        {"gamma": np.inf},
        {"gamma": np.nan},
        {"gamma": True},
        {"jitter": -1},
        {"jitter": np.nan},
        {"jitter": [1]},
        {"n_steps": 10, "min_accepted": 11},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        DESettings(**kwargs)


def problem():
    q = GaussianProposal([0.0], [[1.0]])
    model = Model(("x",), lambda x: -0.5 * (x[0] - 1) ** 2, q.log_prob)
    return model, q


def test_dimension_dependent_validation_precedes_sampling():
    model, q = problem()
    with pytest.raises(ValueError, match="min_accepted"):
        NestedImportanceSampler(
            model=model, importance=q, de_n_steps=10, de_min_accepted=11
        )


def test_explicit_defaults_replay_implicit_defaults():
    model, q = problem()
    results = []
    for kwargs in (
        {},
        dict(
            de_n_steps=300,
            de_min_accepted=5,
            de_gamma=2.38 / np.sqrt(2),
            de_jitter=1e-6,
        ),
    ):
        results.append(
            NestedImportanceSampler(
                model=model, importance=q, nlive=16, seed=41, **kwargs
            ).run(max_iterations=3, print_progress=False)
        )
    np.testing.assert_array_equal(results[0].samples, results[1].samples)
    assert results[0].trace == results[1].trace
    assert results[0].logz == results[1].logz


def test_flat_sampler_api_and_metadata_round_trip(tmp_path):
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=16,
        seed=41,
        de_n_steps=np.int64(40),
        de_min_accepted=1,
        de_gamma=0.5,
        de_jitter=0.02,
    ).run(max_iterations=3, print_progress=False)
    assert all(row["n_proposed"] == 40 for row in result.trace.replacements)
    assert result.de_settings["resolved"] == dict(
        n_steps=40, min_accepted=1, gamma=0.5, jitter=0.02
    )
    result.save(tmp_path)
    assert NISResult.load(tmp_path).de_settings == result.de_settings


def test_custom_gamma_and_jitter_reach_kernel(monkeypatch):
    import nismo.constrained as kernel

    model, q = problem()
    evaluate = Evaluator(model, q)
    live = [evaluate(np.array([x])) for x in (-1, 0, 1, 2)]
    seen = []
    original = kernel._de_increment

    def record(bank, a, b, jitter_scale, rng, *, gamma):
        seen.append((gamma, jitter_scale.copy()))
        return original(bank, a, b, jitter_scale, rng, gamma=gamma)

    monkeypatch.setattr(kernel, "_de_increment", record)
    replacement = draw_constrained_de(
        live=live,
        worst=0,
        threshold=-np.inf,
        evaluate=evaluate,
        rng=np.random.default_rng(8),
        de=DESettings(n_steps=50, min_accepted=1, gamma=0.4, jitter=0.03),
    )
    assert len(seen) == replacement.n_proposed == 50
    assert all(gamma == 0.4 for gamma, _ in seen)
    for _, jitter in seen:
        np.testing.assert_allclose(jitter, [0.03])
    assert replacement.n_mh_accepted > 0


def test_gamma_changes_difference_step_and_keeps_symmetry():
    bank = np.array([[0.0, 1.0], [2.0, 4.0]])
    rng = np.random.default_rng(1)
    step = _de_increment(bank, 0, 1, np.zeros(2), rng, gamma=0.5)
    np.testing.assert_array_equal(step, 0.5 * (bank[0] - bank[1]))
    np.testing.assert_array_equal(
        _de_increment(bank, 1, 0, np.zeros(2), rng, gamma=0.5), -step
    )


@pytest.mark.statistical
def test_custom_settings_preserve_gaussian_target():
    model, q = problem()
    evaluate = Evaluator(model, q)
    live = [evaluate(row) for row in q.sample(129, np.random.default_rng(101))]
    rng = np.random.default_rng(102)
    endpoints = np.array(
        [
            draw_constrained_de(
                live=live,
                worst=0,
                threshold=-np.inf,
                evaluate=evaluate,
                rng=rng,
                de=DESettings(n_steps=100, min_accepted=1, gamma=0.7, jitter=0.01),
            ).point.theta[0]
            for _ in range(500)
        ]
    )
    assert endpoints.mean() == pytest.approx(0, abs=0.18)
    assert endpoints.var() == pytest.approx(1, abs=0.25)


@pytest.mark.parametrize("minimum", [1, 3])
def test_zero_moves_fail_after_fixed_length(monkeypatch, minimum):
    from nismo import ConstrainedSamplingError

    model, q = problem()
    evaluate = Evaluator(model, q)
    live = [evaluate(np.array([x])) for x in (-1, 0, 1)]
    monkeypatch.setattr("nismo.constrained._de_increment", lambda *a, **kw: np.zeros(1))
    with pytest.raises(ConstrainedSamplingError) as error:
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=-np.inf,
            evaluate=evaluate,
            rng=np.random.default_rng(1),
            de=DESettings(n_steps=7, min_accepted=minimum),
        )
    assert error.value.replacement.n_proposed == 7
    assert error.value.replacement.n_mh_accepted == 0


@pytest.mark.parametrize("adaptive", [False, True])
def test_sampler_rejects_zero_minimum(adaptive):
    model, q = problem()
    with pytest.raises(ValueError, match="min_accepted"):
        NestedImportanceSampler(
            model=model, importance=q, de_adapt=adaptive, de_min_accepted=0
        )
