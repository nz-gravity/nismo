"""Bounded live-point restarts after failed DE walks."""

import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    GaussianProposal,
    Model,
    NestedImportanceSampler,
    NISResult,
)


def make_sampler(**kwargs):
    q = GaussianProposal([0.0], [[1.0]])
    model = Model(("x",), lambda x: float(x[0]), q.log_prob)
    kwargs.setdefault("de_min_accepted", 1)
    return NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=16,
        seed=19,
        de_n_steps=4,
        de_max_steps=16,
        **kwargs,
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_failed_walk_recovers_with_new_start_smaller_scale_and_more_steps(
    monkeypatch, tmp_path, adaptive
):
    calls = []

    def increment(*args, **kwargs):
        calls.append(kwargs["gamma"])
        return np.array([0.0 if len(calls) <= 4 else 1e-4])

    monkeypatch.setattr("nismo.constrained._de_increment", increment)
    result = make_sampler(de_adapt=adaptive).run(max_iterations=1, print_progress=False)
    attempts = result.de_settings["recovery"]["attempts"]
    assert len(attempts) == 2
    first, second = attempts
    assert not first["succeeded"] and second["succeeded"]
    assert first["start_index"] != second["start_index"]
    assert first["n_steps"] == 4 and second["n_steps"] == 8
    assert second["gamma"] == first["gamma"] / 2
    assert calls == [first["gamma"]] * 4 + [second["gamma"]] * 8
    row = result.trace.replacements[0]
    assert row["n_proposed"] == row["likelihood_calls"] == 12
    assert row["n_mh_accepted"] == second["n_mh_accepted"] >= 1
    assert result.n_likelihood_calls == 64 + 16 + 12
    assert result.final_live_log_psi.min() > result.dead_log_psi[0]
    if adaptive:
        assert result.de_settings["history"][0]["n_steps"] == 8
    result.save(tmp_path)
    assert NISResult.load(tmp_path).de_settings == result.de_settings


def test_recovery_is_bounded_and_does_not_mutate_live_set_on_exhaustion(monkeypatch):
    monkeypatch.setattr("nismo.constrained._de_increment", lambda *a, **kw: np.zeros(1))
    sampler = make_sampler(de_retries=3)
    live = [sampler.evaluate(np.array([x])) for x in (-1.0, 0.0, 1.0, 2.0, 3.0)]
    before = np.stack([point.theta for point in live])
    with pytest.raises(
        ConstrainedSamplingError, match="exhausted after 4 attempts"
    ) as error:
        sampler._draw_de(live, 0, 1)
    np.testing.assert_array_equal(before, np.stack([point.theta for point in live]))
    attempts = sampler._de_recovery_history
    assert [r["n_steps"] for r in attempts] == [4, 8, 16, 16]
    assert len({r["start_index"] for r in attempts}) == 4
    assert error.value.replacement.n_proposed == 44
    assert error.value.replacement.n_mh_accepted == 0
    assert all(not r["succeeded"] for r in attempts)


def test_successful_walk_has_no_retries(monkeypatch):
    monkeypatch.setattr(
        "nismo.constrained._de_increment", lambda *a, **kw: np.array([1e-4])
    )
    result = make_sampler().run(max_iterations=1, print_progress=False)
    assert len(result.de_settings["recovery"]["attempts"]) == 1
    assert result.trace.replacements[0]["n_proposed"] == 4


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_retry_counts(value):
    with pytest.raises(ValueError, match="de_retries"):
        make_sampler(de_retries=value)


def test_recovery_replays_with_same_seed(monkeypatch):
    def run():
        calls = []

        def increment(*args, **kwargs):
            calls.append(1)
            return np.array([0.0 if len(calls) <= 4 else 1e-4])

        monkeypatch.setattr("nismo.constrained._de_increment", increment)
        return make_sampler(de_adapt=True).run(max_iterations=2, print_progress=False)

    a, b = run(), run()
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.de_settings == b.de_settings


@pytest.mark.parametrize("index", [0, -1, 5, True])
def test_kernel_rejects_invalid_start_index(index):
    from nismo import draw_constrained_de

    sampler = make_sampler()
    live = [sampler.evaluate(np.array([x])) for x in (-1.0, 0.0, 1.0)]
    with pytest.raises(ValueError, match="start_index"):
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=-1,
            evaluate=sampler.evaluate,
            rng=sampler.rng,
            de=sampler._de,
            start_index=index,
        )
