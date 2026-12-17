"""Correctness, accounting, and distribution checks for weighted walks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    DESettings,
    Evaluator,
    GaussianProposal,
    Model,
    MoveWeights,
    NestedImportanceSampler,
    NISResult,
    draw_constrained_de,
    draw_constrained_mixture,
)
from nismo.constrained import draw_constrained_rejection
from nismo.de import AdaptiveDE
from nismo.moves import (
    AdaptiveMoveWeights,
    AdaptiveRWalk,
    propose_rwalk,
    propose_stretch,
    select_move,
)


def problem(ndim=2):
    q = GaussianProposal(np.zeros(ndim), np.eye(ndim))
    model = Model(
        tuple(f"x{i}" for i in range(ndim)), lambda x: float(x[0]), q.log_prob
    )
    return model, q


def kernel_problem():
    model, q = problem()
    evaluate = Evaluator(model, q)
    live = [evaluate(x) for x in ([-10, 0], [0, 0], [1, 0], [0, 1], [1, 1])]
    return dict(
        live=live,
        worst=0,
        threshold=-10,
        evaluate=evaluate,
        start_index=1,
        de=DESettings(n_steps=1, min_accepted=1),
    )


@pytest.mark.parametrize(
    "weights",
    [
        {},
        {"de": 0, "stretch": 0},
        {"de": -1},
        {"de": True},
        {"stretch": np.nan},
        {"stretch": np.inf},
        {"stretch": "1"},
        {"rwalk": -1},
        {"rwalk": np.nan},
        {"gaussian": 1},
    ],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        MoveWeights.resolve(weights)


def test_weight_normalization_and_selection():
    weights = MoveWeights.resolve({"stretch": 2, "de": 8})
    assert weights.probabilities == {"de": 0.8, "stretch": 0.2}
    assert MoveWeights(1e308, 1e308).probabilities == {"de": 0.5, "stretch": 0.5}
    assert MoveWeights.resolve({"stretch": 1}).de == 0
    assert MoveWeights.resolve({"rwalk": 1}).probabilities == {"rwalk": 1.0}
    assert MoveWeights.resolve({"de": 7, "stretch": 2, "rwalk": 1}).probabilities == (
        pytest.approx({"de": 0.7, "stretch": 0.2, "rwalk": 0.1})
    )
    assert select_move(("de",), (1.0,), object()) == "de"
    names, probabilities = (
        tuple(weights.probabilities),
        tuple(weights.probabilities.values()),
    )
    rng = np.random.default_rng(13)
    moves = [select_move(names, probabilities, rng) for _ in range(10000)]
    assert 0.78 < moves.count("de") / len(moves) < 0.82
    replay = np.random.default_rng(13)
    assert moves[:20] == [select_move(names, probabilities, replay) for _ in range(20)]


@pytest.mark.parametrize("scale", [1, 0, -1, np.inf, np.nan, True, "2"])
def test_invalid_stretch_scale(scale):
    model, q = problem()
    with pytest.raises(ValueError, match="stretch_scale"):
        NestedImportanceSampler(model=model, importance=q, stretch_scale=scale)


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan, True, "1"])
def test_invalid_rwalk_scale(scale):
    model, q = problem()
    with pytest.raises(ValueError, match="rwalk_scale"):
        NestedImportanceSampler(model=model, importance=q, rwalk_scale=scale)


@pytest.mark.parametrize("target", [0, 1, -0.1, np.nan, np.inf, True])
def test_invalid_rwalk_target_acceptance(target):
    model, q = problem()
    with pytest.raises(ValueError, match="rwalk_target_acceptance"):
        NestedImportanceSampler(
            model=model, importance=q, rwalk_target_acceptance=target
        )


def test_rwalk_step_is_diagonal_and_uses_no_dense_covariance(monkeypatch):
    current = np.array([2.0, 3.0])
    step = np.array([0.5, 2.0])
    rng = SimpleNamespace(standard_normal=lambda n: np.array([1.0, -1.0]))
    np.testing.assert_array_equal(propose_rwalk(current, step, rng), [2.5, 1.0])

    kwargs = kernel_problem()
    kwargs["de"] = DESettings(n_steps=1, min_accepted=1)
    rng = SimpleNamespace(
        standard_normal=lambda n: np.array([1.0, 0.0]), random=lambda: 0.0
    )
    monkeypatch.setattr(
        "nismo.constrained.np.linalg.solve",
        lambda *args: pytest.fail("rwalk must not solve a dense covariance"),
    )
    result = draw_constrained_mixture(
        **kwargs, rng=rng, move_weights={"rwalk": 1}, rwalk_scale=2.0
    )
    spread = np.std(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), axis=0, ddof=1)
    np.testing.assert_allclose(result.point.theta, [2 * spread[0], 0.0])
    assert result.move_stats["rwalk"]["n_mh_accepted"] == 1
    assert result.move_stats["rwalk"]["sum_standardized_squared_jump"] == (
        pytest.approx(4)
    )
    assert result.standardized_squared_displacement == pytest.approx(4.0)


def test_rwalk_adaptation_uses_only_its_own_proposals():
    controller = AdaptiveRWalk(1.0, target_acceptance=0.25)
    controller.update({}, iteration=1)
    assert controller.current == 1.0
    assert controller.history == []
    controller.update({"n_proposed": 10, "n_mh_accepted": 0}, iteration=2)
    smaller = controller.current
    assert smaller < 1.0
    controller.update({"n_proposed": 10, "n_mh_accepted": 10}, iteration=3)
    controller.update({"n_proposed": 10, "n_mh_accepted": 10}, iteration=4)
    assert controller.current > controller.history[-1]["scale"]
    assert controller.history[0]["n_proposed"] == 10
    assert controller.history[0]["scale"] == 1.0
    assert smaller == controller.history[1]["scale"]


def test_move_weights_follow_measured_movement_and_keep_exploration():
    controller = AdaptiveMoveWeights(MoveWeights(de=7, stretch=2, rwalk=1))

    def observation(de_jump, rwalk_jump):
        return {
            "de": {"n_proposed": 20, "sum_standardized_squared_jump": de_jump},
            "rwalk": {"n_proposed": 20, "sum_standardized_squared_jump": rwalk_jump},
        }

    controller.update(observation(2, 20), iteration=1)
    assert controller.current.probabilities == pytest.approx(
        {"de": 0.62, "stretch": 0.2, "rwalk": 0.18}
    )
    first = controller.current.probabilities.copy()
    controller.update({"de": observation(2, 20)["de"]}, iteration=2)
    assert controller.current.probabilities == first
    assert len(controller.history) == 1
    for iteration in range(3, 18):
        controller.update(observation(20, 0), iteration=iteration)
    assert controller.current.probabilities["rwalk"] < first["rwalk"]
    assert controller.current.probabilities["rwalk"] > 0
    assert controller.current.probabilities["stretch"] == pytest.approx(0.2)
    assert controller.history[-1]["next_weights"] == controller.current.probabilities


def test_move_adapt_requires_both_local_moves():
    model, q = problem()
    with pytest.raises(ValueError, match="positive DE and rwalk"):
        NestedImportanceSampler(
            model=model,
            importance=q,
            move_adapt=True,
            move_weights={"de": 1},
        )
    with pytest.raises(TypeError, match="move_adapt"):
        NestedImportanceSampler(model=model, importance=q, move_adapt=1)


def test_stretch_transform_and_density():
    current = np.array([2.0, 3.0, 4.0])
    bank = np.array([[1.0, 0.0, -1.0]])
    rng = SimpleNamespace(integers=lambda n: 0, random=lambda: 0.25)
    theta, correction = propose_stretch(current, bank, 2.0, rng)
    z = (1 + 0.25) ** 2 / 2
    np.testing.assert_allclose(theta, bank[0] + z * (current - bank[0]))
    assert correction == pytest.approx(2 * np.log(z))
    rng = np.random.default_rng(8)
    factors = np.array(
        [
            propose_stretch(np.ones(1), np.zeros((1, 1)), 2, rng)[0][0]
            for _ in range(10000)
        ]
    )
    assert np.all((factors >= 0.5) & (factors <= 2))
    # The normalized square root, not z, must be uniform.
    uniform = (np.sqrt(factors) - np.sqrt(0.5)) / (np.sqrt(2) - np.sqrt(0.5))
    assert uniform.mean() == pytest.approx(0.5, abs=0.01)
    assert uniform.var() == pytest.approx(1 / 12, abs=0.003)


@pytest.mark.parametrize(
    "target,correction,accepted",
    [
        ([1.0, 0.0], np.log(2), True),  # Jacobian makes this accepted at u=0.75.
        ([1.0, 0.0], 0.0, False),
        ([5.0, 0.0], np.log(2), False),  # Increasing psi does not replace the q ratio.
        ([0.0, 0.0], 0.0, False),  # Unchanged positions are not accepted moves.
    ],
)
def test_stretch_acceptance_uses_q_and_hastings(
    monkeypatch, target, correction, accepted
):
    monkeypatch.setattr(
        "nismo.constrained.propose_stretch",
        lambda *args: (np.array(target), correction),
    )
    kwargs = kernel_problem()
    kwargs.update(rng=SimpleNamespace(random=lambda: 0.75), move_weights={"stretch": 1})
    if accepted:
        outcome = draw_constrained_mixture(**kwargs)
        assert outcome.n_mh_accepted == 1
        np.testing.assert_array_equal(outcome.point.theta, target)
    else:
        with pytest.raises(ConstrainedSamplingError) as error:
            draw_constrained_mixture(**kwargs)
        outcome = error.value.replacement
        assert outcome.n_mh_accepted == 0
    assert outcome.move_stats["stretch"]["n_proposed"] == 1
    assert outcome.n_constraint_passed == 1


@pytest.mark.parametrize("outside_prior", [False, True])
def test_stretch_constraint_and_prior_rejections(monkeypatch, outside_prior):
    kwargs = kernel_problem()
    if outside_prior:
        model, q = problem()
        kwargs["evaluate"] = Evaluator(
            Model(
                model.parameter_names,
                model.log_likelihood,
                lambda x: q.log_prob(x) if x[0] < 2 else -np.inf,
            ),
            q,
        )
        target = [5.0, 0.0]
    else:
        target = [-10.0, 0.0]  # Equal to the threshold: strict rejection.
    monkeypatch.setattr(
        "nismo.constrained.propose_stretch", lambda *args: (np.array(target), 100.0)
    )
    with pytest.raises(ConstrainedSamplingError) as error:
        draw_constrained_mixture(
            **kwargs, rng=np.random.default_rng(9), move_weights={"stretch": 1}
        )
    outcome = error.value.replacement
    assert outcome.n_constraint_passed == outcome.n_mh_accepted == 0
    assert outcome.likelihood_calls == int(not outside_prior)
    assert outcome.n_prior_rejected == int(outside_prior)
    assert outcome.move_stats["stretch"]["likelihood_calls"] == outcome.likelihood_calls


def test_mixed_partner_bank_is_frozen_and_excludes_start_and_dead(monkeypatch):
    import nismo.constrained as constrained

    kwargs = kernel_problem()
    before = np.stack([p.theta for p in kwargs["live"]])
    expected = before[[2, 3, 4]]
    seen = {"de": 0, "stretch": 0}
    original_de, original_stretch = (
        constrained._de_increment,
        constrained.propose_stretch,
    )

    def check_bank(bank, name):
        np.testing.assert_array_equal(bank, expected)
        assert not bank.flags.writeable
        seen[name] += 1

    def de(bank, a, b, jitter, rng, **options):
        check_bank(bank, "de")
        assert a != b
        return original_de(bank, a, b, jitter, rng, **options)

    def stretch(current, bank, scale, rng):
        check_bank(bank, "stretch")
        return original_stretch(current, bank, scale, rng)

    monkeypatch.setattr(constrained, "_de_increment", de)
    monkeypatch.setattr(constrained, "propose_stretch", stretch)
    kwargs["de"] = DESettings(n_steps=100, min_accepted=1)
    outcome = draw_constrained_mixture(
        **kwargs, rng=np.random.default_rng(42), move_weights={"de": 8, "stretch": 2}
    )
    assert sum(seen.values()) == outcome.n_proposed == 100
    assert min(seen.values()) > 0
    for name, count in seen.items():
        assert outcome.move_stats[name]["n_proposed"] == count
    for field in (
        "n_proposed",
        "n_prior_rejected",
        "n_constraint_passed",
        "n_mh_accepted",
        "likelihood_calls",
    ):
        assert sum(stats[field] for stats in outcome.move_stats.values()) == getattr(
            outcome, field
        )
    np.testing.assert_array_equal(before, np.stack([p.theta for p in kwargs["live"]]))


def test_pure_stretch_requires_full_span_but_other_moves_can_cross_it():
    kwargs = kernel_problem()
    kwargs["live"] = [kwargs["evaluate"](x) for x in ([-10, 0], [0, 0], [1, 0], [2, 0])]
    kwargs["de"] = DESettings(n_steps=100, min_accepted=1)
    with pytest.raises(ConstrainedSamplingError, match="spanning"):
        draw_constrained_mixture(
            **kwargs, rng=np.random.default_rng(8), move_weights={"stretch": 1}
        )
    draw_constrained_mixture(
        **kwargs, rng=np.random.default_rng(8), move_weights={"de": 8, "stretch": 2}
    )
    draw_constrained_mixture(
        **kwargs,
        rng=np.random.default_rng(8),
        move_weights={"rwalk": 8, "stretch": 2},
    )


def test_pure_stretch_rejects_partner_hyperplane_even_when_survivors_span_space():
    kwargs = kernel_problem()
    kwargs["live"] = [
        kwargs["evaluate"](x) for x in ([-10, 0], [0, 0], [1, 1], [2, 1], [3, 1])
    ]
    with pytest.raises(ConstrainedSamplingError, match="fixed partners spanning"):
        draw_constrained_mixture(
            **kwargs, rng=np.random.default_rng(8), move_weights={"stretch": 1}
        )


def test_pure_de_kernel_replays_without_selection_draw():
    kwargs = kernel_problem()
    kwargs["de"] = DESettings(n_steps=100, min_accepted=1)
    first = draw_constrained_de(**kwargs, rng=np.random.default_rng(19))
    second = draw_constrained_mixture(
        **kwargs, rng=np.random.default_rng(19), move_weights={"de": 5, "stretch": 0}
    )
    np.testing.assert_array_equal(first.point.theta, second.point.theta)
    assert first.move_stats == second.move_stats


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nlive": 3, "move_weights": {"de": 8, "stretch": 2}},
        {"nlive": 3, "move_weights": {"stretch": 1}},
        {"nlive": 4, "move_weights": {"stretch": 1}},
        {"walk_n_steps": 10, "de_n_steps": 10},
        {"walk_min_accepted": 1, "de_min_accepted": 1},
        {"walk_n_steps": 0},
        {"walk_min_accepted": 0},
    ],
)
def test_invalid_sampler_mixture_settings(kwargs):
    model, q = problem()
    with pytest.raises(ValueError):
        NestedImportanceSampler(model=model, importance=q, **kwargs)


def test_adaptation_uses_de_counts_for_scale_and_overall_counts_for_length():
    controller = AdaptiveDE(
        DESettings(n_steps=100, min_accepted=1).resolve(2),
        target_acceptance=0.2,
        max_steps=1000,
        target_moves=20,
    )
    initial_gamma = controller.current.gamma
    observation = SimpleNamespace(
        n_proposed=100,
        n_mh_accepted=81,
        n_constraint_passed=100,
        standardized_squared_displacement=1.0,
    )
    controller.update(
        observation, iteration=1, de_counts={"n_proposed": 20, "n_mh_accepted": 1}
    )
    assert controller.current.gamma < initial_gamma  # Overall acceptance is high.
    assert controller.current.n_steps == 100
    assert controller.history[0]["de_acceptance"] == 0.05
    gamma = controller.current.gamma
    controller.update(observation, iteration=2, de_counts={})
    assert controller.current.gamma == gamma
    assert controller.history[-1]["de_acceptance"] is None


@pytest.mark.parametrize("adaptive", [False, True])
def test_sampler_replay_accounting_and_result_round_trip(tmp_path, adaptive):
    model, q = problem()
    kwargs = dict(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"de": 8, "stretch": 2},
        walk_n_steps=60,
        walk_min_accepted=1,
        de_adapt=adaptive,
    )
    first, second = [
        NestedImportanceSampler(**kwargs).run(max_iterations=10, print_progress=False)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.move_settings == second.move_settings
    assert first.move_settings["weights"] == {"de": 0.8, "stretch": 0.2}
    for history, row in zip(first.move_settings["history"], first.trace.replacements):
        assert history["iteration"] == row["iteration"]
        for field in (
            "n_proposed",
            "n_prior_rejected",
            "n_constraint_passed",
            "n_mh_accepted",
            "likelihood_calls",
        ):
            assert (
                sum(stats[field] for stats in history["moves"].values()) == row[field]
            )
    first.save(tmp_path)
    restored = NISResult.load(tmp_path)
    assert restored.move_settings == first.move_settings
    assert restored.de_settings == first.de_settings
    assert restored.recompute().logz == first.logz
    # Older format-2 metadata lacks move_settings and must remain readable.
    with np.load(tmp_path / "result.npz", allow_pickle=False) as data:
        archive = {key: data[key] for key in data.files}
    metadata = json.loads(archive["metadata_json"].item())
    del metadata["move_settings"]
    archive["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(tmp_path / "result.npz", **archive)
    old = NISResult.load(tmp_path)
    assert old.move_settings == {}
    old.save(tmp_path)


def test_adaptive_rwalk_mixture_replays_and_persists(tmp_path):
    model, q = problem()
    kwargs = dict(
        model=model,
        importance=q,
        nlive=24,
        seed=51,
        move_weights={"de": 7, "stretch": 2, "rwalk": 1},
        walk_n_steps=80,
        walk_min_accepted=1,
        de_adapt=True,
    )
    first, second = [
        NestedImportanceSampler(**kwargs).run(max_iterations=8, print_progress=False)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.move_settings == second.move_settings
    settings = first.move_settings
    assert settings["weights"] == pytest.approx(
        {"de": 0.7, "stretch": 0.2, "rwalk": 0.1}
    )
    assert settings["displacement_metric"] == "diagonal"
    assert settings["rwalk_history"]
    assert settings["final_rwalk_scale"] != settings["rwalk_scale"]
    for entry, row in zip(settings["history"], first.trace.replacements):
        moves = entry["moves"]
        assert set(moves) == {"de", "stretch", "rwalk"}
        assert sum(move["n_proposed"] for move in moves.values()) == row["n_proposed"]
        assert (
            sum(move["n_mh_accepted"] for move in moves.values())
            == row["n_mh_accepted"]
        )
    first.save(tmp_path)
    assert NISResult.load(tmp_path).move_settings == settings


def test_adaptive_move_weights_apply_to_the_next_walk():
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=51,
        move_weights={"de": 0.9, "rwalk": 0.1},
        move_adapt=True,
        walk_n_steps=100,
        walk_min_accepted=1,
        de_retries=0,
    ).run(max_iterations=8, print_progress=False)
    history = result.move_settings["weight_history"]
    attempts = result.de_settings["recovery"]["attempts"]
    assert history
    assert len(history) == len(attempts)
    assert any(row["weights"] != row["next_weights"] for row in history)
    for index, row in enumerate(history):
        assert attempts[index]["weights"] == row["weights"]
        assert attempts[index]["next_weights"] == row["next_weights"]
        if index + 1 < len(history):
            assert attempts[index + 1]["weights"] == row["next_weights"]
    assert result.move_settings["final_weights"] == history[-1]["next_weights"]


def test_rwalk_only_keeps_de_gamma_fixed():
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=12,
        move_weights={"rwalk": 1},
        walk_n_steps=60,
        walk_min_accepted=1,
        de_adapt=True,
        de_retries=0,
    ).run(max_iterations=5, print_progress=False)
    assert result.move_settings["weights"] == {"rwalk": 1.0}
    assert result.move_settings["rwalk_history"]
    for step in result.de_settings["history"]:
        assert step["gamma"] == step["next_gamma"]
        assert step["de_acceptance"] is None


def test_rwalk_adaptation_can_be_disabled():
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=12,
        move_weights={"rwalk": 1},
        rwalk_scale=0.7,
        rwalk_adapt=False,
        walk_n_steps=60,
        walk_min_accepted=1,
        de_retries=0,
    ).run(max_iterations=5, print_progress=False)
    assert result.move_settings["final_rwalk_scale"] == 0.7
    assert result.move_settings["rwalk_history"] == []


def test_rwalk_recovery_reduces_scale_and_records_failed_work(monkeypatch):
    import nismo.constrained as constrained

    original = constrained.propose_rwalk
    calls = 0

    def propose(current, step, rng):
        nonlocal calls
        calls += 1
        return current.copy() if calls <= 8 else original(current, step, rng)

    monkeypatch.setattr(constrained, "propose_rwalk", propose)
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"rwalk": 1},
        walk_n_steps=8,
        walk_min_accepted=1,
        de_retries=1,
    ).run(max_iterations=1, print_progress=False)
    attempts = result.de_settings["recovery"]["attempts"]
    assert len(attempts) == 2
    assert [row["rwalk_scale"] for row in attempts] == [1.0, 0.5]
    assert [row["succeeded"] for row in attempts] == [False, True]
    assert result.move_settings["history"][0]["moves"]["rwalk"]["n_proposed"] == calls
    assert result.move_settings["rwalk_history"][0]["scale"] == 0.5


def test_failed_mixed_attempts_are_included_in_recovery_counts(monkeypatch):
    import nismo.constrained as constrained

    original_de, original_stretch = (
        constrained._de_increment,
        constrained.propose_stretch,
    )
    calls = []

    def de(*args, **kwargs):
        calls.append("de")
        return np.zeros(2) if len(calls) <= 8 else original_de(*args, **kwargs)

    def stretch(current, *args):
        calls.append("stretch")
        return (
            (current.copy(), 0.0)
            if len(calls) <= 8
            else original_stretch(current, *args)
        )

    monkeypatch.setattr(constrained, "_de_increment", de)
    monkeypatch.setattr(constrained, "propose_stretch", stretch)
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"de": 8, "stretch": 2},
        walk_n_steps=8,
        walk_min_accepted=1,
        de_max_steps=64,
    ).run(max_iterations=1, print_progress=False)
    attempts = result.de_settings["recovery"]["attempts"]
    assert len(attempts) >= 2
    assert not attempts[0]["succeeded"]
    assert attempts[-1]["succeeded"]
    assert attempts[0]["start_index"] != attempts[1]["start_index"]
    combined = result.move_settings["history"][0]["moves"]
    for move, stats in combined.items():
        for field, value in stats.items():
            assert value == sum(
                attempt["move_stats"][move][field] for attempt in attempts
            )
    assert sum(stats["n_proposed"] for stats in combined.values()) == len(calls)


def test_exhausted_mixture_preserves_all_attempt_counters(monkeypatch):
    monkeypatch.setattr("nismo.constrained._de_increment", lambda *a, **kw: np.zeros(2))
    monkeypatch.setattr(
        "nismo.constrained.propose_stretch",
        lambda current, *a: (current.copy(), 0.0),
    )
    model, q = problem()
    sampler = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"de": 8, "stretch": 2},
        walk_n_steps=8,
        walk_min_accepted=1,
        de_retries=1,
    )
    with pytest.raises(
        ConstrainedSamplingError, match="exhausted after 2 attempts"
    ) as error:
        sampler.run(max_iterations=1, print_progress=False)
    outcome = error.value.replacement
    assert outcome.n_proposed == 24
    assert outcome.n_mh_accepted == 0
    assert sum(stats["n_proposed"] for stats in outcome.move_stats.values()) == 24
    assert sampler._move_history == []


def test_pure_stretch_driver_and_adaptation(tmp_path):
    model, q = problem()
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"stretch": 1},
        walk_n_steps=60,
        walk_min_accepted=1,
        de_adapt=True,
        de_retries=0,
    ).run(max_iterations=5, print_progress=False)
    assert result.move_settings["weights"] == {"stretch": 1.0}
    for step in result.de_settings["history"]:
        assert step["gamma"] == step["next_gamma"]
        assert step["de_acceptance"] is None
    result.save(tmp_path)
    assert NISResult.load(tmp_path).move_settings == result.move_settings


def test_zero_plateau_uses_independent_rejection_with_mixture(monkeypatch):
    def forbidden(**kwargs):
        pytest.fail("the zero plateau must use independent rejection")

    monkeypatch.setattr("nismo.sampler.draw_constrained_mixture", forbidden)
    q = GaussianProposal([0.0], [[1.0]])
    model = Model(
        ("x",), lambda x: 0.0, lambda x: q.log_prob(x) if x[0] > 0 else -np.inf
    )
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=24,
        seed=19,
        move_weights={"de": 8, "stretch": 2},
    ).run(max_iterations=100, print_progress=False)
    assert result.termination_reason == "flat_log_psi"
    assert result.niter > 0
    assert result.move_settings["history"] == []
    assert all(row["start_live_index"] == -1 for row in result.trace.replacements)


@pytest.mark.statistical
@pytest.mark.parametrize(
    "weights",
    [
        {"de": 8, "stretch": 2},
        {"stretch": 1},
        {"rwalk": 1},
        {"de": 7, "stretch": 2, "rwalk": 1},
    ],
)
@pytest.mark.parametrize(
    "distribution", ["truncated_normal", "correlated_normal", "uniform_box"]
)
def test_weighted_walks_match_rejection_oracle(weights, distribution):
    from test_de_kernel import _distribution_case, _ks_distance

    evaluate, threshold = _distribution_case(distribution)
    bank_rng, oracle_rng, chain_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(8128).spawn(3)
    ]

    def exact(n, rng):
        return [
            draw_constrained_rejection(threshold=threshold, evaluate=evaluate, rng=rng)
            for _ in range(n)
        ]

    bank = exact(256, bank_rng)
    oracle = np.array([p.theta for p in exact(6000, oracle_rng)])
    endpoints = np.array(
        [
            draw_constrained_mixture(
                live=[bank[0], *bank],
                worst=0,
                threshold=threshold,
                evaluate=evaluate,
                rng=chain_rng,
                move_weights=weights,
                de=DESettings(n_steps=120, min_accepted=1),
            ).point.theta
            for _ in range(400)
        ]
    )
    bound = np.sqrt(np.log(2e6) / (2 * len(endpoints))) + np.sqrt(
        np.log(2e6) / (2 * len(oracle))
    )
    for direction in np.array([[1, 0], [0, 1], [1, 1], [1, -1]]):
        assert _ks_distance(endpoints @ direction, oracle @ direction) < bound
    assert all(evaluate(theta).log_psi > threshold for theta in endpoints)


@pytest.mark.statistical
@pytest.mark.parametrize("seed", [17, 231])
def test_mixed_gaussian_evidence_and_posterior(seed):
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    q = GaussianProposal([1.2], [[1.4]])
    model = Model(("x",), likelihood.log_prob, prior.log_prob)
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=64,
        seed=seed,
        move_weights={"de": 8, "stretch": 2},
        walk_n_steps=120,
        walk_min_accepted=1,
        de_retries=0,
    ).run(max_iterations=1000, print_progress=False)
    expected_logz = -0.5 * (np.log(2 * np.pi * 5) + 1 / 5)
    assert result.termination_reason == "dlogz"
    assert result.logz == pytest.approx(
        expected_logz, abs=max(0.12, 5 * result.logzerr)
    )
    weights = result.posterior_weights
    mean = weights @ result.samples[:, 0]
    variance = weights @ (result.samples[:, 0] - mean) ** 2
    assert mean == pytest.approx(0.8, abs=0.25)
    assert variance == pytest.approx(0.8, abs=0.25)


@pytest.mark.statistical
def test_adaptive_move_mixture_preserves_gaussian_evidence():
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    q = GaussianProposal([1.2], [[1.4]])
    model = Model(("x",), likelihood.log_prob, prior.log_prob)
    result = NestedImportanceSampler(
        model=model,
        importance=q,
        nlive=64,
        seed=17,
        move_weights={"de": 0.9, "rwalk": 0.1},
        move_adapt=True,
        walk_n_steps=120,
        walk_min_accepted=1,
        de_retries=0,
    ).run(max_iterations=1000, print_progress=False)
    expected_logz = -0.5 * (np.log(2 * np.pi * 5) + 1 / 5)
    assert result.termination_reason == "dlogz"
    assert result.logz == pytest.approx(
        expected_logz, abs=max(0.12, 5 * result.logzerr)
    )
    assert result.move_settings["weight_history"]
