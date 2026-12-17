import numpy as np
import pytest

from nismo import ConstrainedSamplingError, Evaluator, GaussianProposal, Model
from nismo.constrained import (
    _de_increment,
    _reference_pair,
    draw_constrained_de,
    draw_constrained_rejection,
)


class UniformBoxProposal:
    """Normalized box proposal used to exercise hard support boundaries."""

    def __init__(self, lower, upper):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.ndim = len(self.lower)
        self._log_density = -float(np.log(self.upper - self.lower).sum())

    def sample(self, n, rng):
        return rng.uniform(self.lower, self.upper, size=(n, self.ndim))

    def log_prob(self, theta):
        theta = np.asarray(theta, dtype=float)
        inside = np.all((theta >= self.lower) & (theta <= self.upper), axis=-1)
        return np.where(inside, self._log_density, -np.inf)


class GaussianMixtureProposal:
    """A separated mixture that makes an incorrect MH ratio easy to detect."""

    def __init__(self):
        self.ndim = 2
        self.weight = 0.35
        covariance = [[0.45, 0.12], [0.12, 0.7]]
        self.left = GaussianProposal([-2.5, -0.5], covariance)
        self.right = GaussianProposal([1.8, 1.0], covariance)

    def sample(self, n, rng):
        choose_left = rng.random(n) < self.weight
        draws = self.right.sample(n, rng)
        count = int(choose_left.sum())
        draws[choose_left] = self.left.sample(count, rng)
        return draws

    def log_prob(self, theta):
        return np.logaddexp(
            np.log(self.weight) + self.left.log_prob(theta),
            np.log1p(-self.weight) + self.right.log_prob(theta),
        )

    def classify(self, theta):
        scores = np.stack(
            (
                np.log(self.weight) + self.left.log_prob(theta),
                np.log1p(-self.weight) + self.right.log_prob(theta),
            ),
            axis=-1,
        )
        return np.argmax(scores, axis=-1)


def _distribution_case(name):
    def constant_log_likelihood(theta):
        return 0.0

    if name == "truncated_normal":
        proposal = GaussianProposal(np.zeros(2), np.eye(2))

        def log_likelihood(theta):
            return float(theta[0])

        threshold = 0.0
    elif name == "correlated_normal":
        proposal = GaussianProposal([1.5, -0.75], [[2.0, 1.1], [1.1, 1.0]])
        log_likelihood = constant_log_likelihood
        threshold = -np.inf
    elif name == "uniform_box":
        proposal = UniformBoxProposal([-2.0, -0.5], [1.0, 2.5])
        log_likelihood = constant_log_likelihood
        threshold = -np.inf
    elif name == "gaussian_mixture":
        proposal = GaussianMixtureProposal()
        log_likelihood = constant_log_likelihood
        threshold = -np.inf
    else:  # pragma: no cover - only named parametrizations call this helper
        raise AssertionError(name)
    model = Model(
        ("x", "y"),
        log_likelihood=log_likelihood,
        log_prior=lambda theta: float(proposal.log_prob(theta)),
    )
    return Evaluator(model, proposal), threshold


def _ks_distance(first, second):
    """Exact two-sample empirical CDF distance, including tied values."""
    first = np.sort(first)
    second = np.sort(second)
    locations = np.unique(np.concatenate((first, second)))
    first_cdf = np.searchsorted(first, locations, side="right") / len(first)
    second_cdf = np.searchsorted(second, locations, side="right") / len(second)
    return float(np.max(np.abs(first_cdf - second_cdf)))


def test_pair_symmetry_and_distinct_indices():
    bank = np.array([[1.0, 3.0], [2.0, -4.0], [-9.0, 0.0]])
    rng = np.random.default_rng(300)
    counts = np.zeros((3, 3), dtype=int)
    for _ in range(6000):
        a, b = _reference_pair(3, rng)
        assert a != b
        counts[a, b] += 1
        delta_ab = _de_increment(bank, a, b, np.zeros(2), rng)
        delta_ba = _de_increment(bank, b, a, np.zeros(2), rng)
        np.testing.assert_array_equal(delta_ab, -delta_ba)
    np.testing.assert_array_equal(counts.diagonal(), 0)
    assert np.all(np.abs(counts[~np.eye(3, dtype=bool)] - 1000) < 125)


def test_frozen_bank_excludes_dead_and_start_is_valid(
    half_normal_evaluator, monkeypatch
):
    import nismo.constrained as constrained

    evaluate = half_normal_evaluator
    live = [evaluate(row) for row in [[1, 0], [-999, -999], [0.2, 1], [2, -1]]]
    before = np.stack([point.theta for point in live])
    expected = before[[0, 2, 3]]
    original = constrained._de_increment
    seen = []

    def checked(bank, a, b, jitter, rng, **kwargs):
        np.testing.assert_array_equal(bank, expected)
        assert not bank.flags.writeable
        assert a != b
        seen.append((a, b))
        return original(bank, a, b, jitter, rng, **kwargs)

    monkeypatch.setattr(constrained, "_de_increment", checked)
    replacement = draw_constrained_de(
        live=live,
        worst=1,
        threshold=0,
        evaluate=evaluate,
        rng=np.random.default_rng(40),
    )
    assert replacement.start_index in (0, 2, 3)
    np.testing.assert_array_equal(
        replacement.start_theta, live[replacement.start_index].theta
    )
    np.testing.assert_array_equal(before, np.stack([point.theta for point in live]))
    assert replacement.point.log_psi > 0
    assert replacement.n_proposed == len(seen) == 300
    assert (
        replacement.n_proposed
        >= replacement.n_constraint_passed
        >= replacement.n_mh_accepted
        >= 5
    )
    assert replacement.likelihood_calls == replacement.n_proposed
    delta = replacement.point.theta - replacement.start_theta
    assert replacement.squared_displacement == pytest.approx(delta @ delta)
    assert np.isfinite(replacement.standardized_squared_displacement)


def test_no_movement_raises_with_diagnostics(half_normal_evaluator, monkeypatch):
    monkeypatch.setattr(
        "nismo.constrained._de_increment",
        lambda *args, **kwargs: np.array([-1000.0, 0.0]),
    )
    live = [half_normal_evaluator(row) for row in [[-1, 0], [1, 0], [2, 0]]]
    with pytest.raises(ConstrainedSamplingError, match="accepted 0/5") as error:
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=0,
            evaluate=half_normal_evaluator,
            rng=np.random.default_rng(2),
        )
    failed = error.value.replacement
    assert failed.n_proposed == 300
    assert failed.n_constraint_passed == failed.n_mh_accepted == 0
    assert failed.squared_displacement == 0


def test_mh_uses_q_even_when_pseudo_likelihood_increases(
    half_normal_evaluator, monkeypatch
):
    # log_psi=x increases by 10, but q decreases by many orders of magnitude.
    # A psi-based MH ratio would accept every step, which is the wrong target.
    monkeypatch.setattr(
        "nismo.constrained._de_increment", lambda *args, **kwargs: np.array([10.0, 0.0])
    )
    live = [half_normal_evaluator(row) for row in [[-1, 0], [1, 0], [2, 0]]]
    with pytest.raises(ConstrainedSamplingError) as error:
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=0,
            evaluate=half_normal_evaluator,
            rng=np.random.default_rng(5),
        )
    assert error.value.replacement.n_constraint_passed == 300
    assert error.value.replacement.n_mh_accepted == 0


def test_prior_rejections_do_not_call_likelihood(monkeypatch):
    proposal = GaussianProposal([0.0], [[1.0]])
    evaluate = Evaluator(
        Model(
            ("x",),
            lambda x: 0.0,
            lambda x: float(proposal.log_prob(x)) if x[0] > 0 else -np.inf,
        ),
        proposal,
    )
    live = [evaluate([x]) for x in [-1, 1, 2]]
    monkeypatch.setattr(
        "nismo.constrained._de_increment", lambda *args, **kwargs: np.array([-1000.0])
    )
    with pytest.raises(ConstrainedSamplingError) as error:
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=-1,
            evaluate=evaluate,
            rng=np.random.default_rng(0),
        )
    assert error.value.replacement.n_prior_rejected == 300
    assert error.value.replacement.likelihood_calls == 0


def test_strict_constraint_and_invalid_survivors(half_normal_evaluator):
    live = [half_normal_evaluator(row) for row in [[-1, 0], [0, 0], [1, 1]]]
    with pytest.raises(ConstrainedSamplingError, match="strictly"):
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=0,
            evaluate=half_normal_evaluator,
            rng=np.random.default_rng(1),
        )


def test_singular_covariance_is_regularized(half_normal_evaluator):
    live = [half_normal_evaluator(row) for row in [[-1, 0], [1, 1], [1, 1], [1, 1]]]
    result = draw_constrained_de(
        live=live,
        worst=0,
        threshold=0,
        evaluate=half_normal_evaluator,
        rng=np.random.default_rng(1),
    )
    assert np.isfinite(result.standardized_squared_displacement)
    assert result.n_mh_accepted >= 5
    assert result.squared_displacement > 0


def test_identical_proposals_are_not_counted_as_moves(
    half_normal_evaluator, monkeypatch
):
    monkeypatch.setattr(
        "nismo.constrained._de_increment", lambda *args, **kwargs: np.zeros(2)
    )
    live = [half_normal_evaluator(row) for row in [[-1, 0], [1, 0], [2, 0]]]
    with pytest.raises(ConstrainedSamplingError) as error:
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=0,
            evaluate=half_normal_evaluator,
            rng=np.random.default_rng(5),
        )
    assert error.value.replacement.n_constraint_passed == 300
    assert error.value.replacement.n_mh_accepted == 0


def test_rejection_oracle_and_exhaustion(half_normal_evaluator):
    first = draw_constrained_rejection(
        threshold=0, evaluate=half_normal_evaluator, rng=np.random.default_rng(4)
    )
    second = draw_constrained_rejection(
        threshold=0, evaluate=half_normal_evaluator, rng=np.random.default_rng(4)
    )
    np.testing.assert_array_equal(first.theta, second.theta)
    assert first.log_psi > 0
    with pytest.raises(ConstrainedSamplingError, match="exhausted 4"):
        draw_constrained_rejection(
            threshold=1e100,
            evaluate=half_normal_evaluator,
            rng=np.random.default_rng(5),
            max_proposals=4,
        )


@pytest.mark.statistical
@pytest.mark.parametrize(
    "distribution",
    ["truncated_normal", "correlated_normal", "uniform_box"],
)
def test_de_moves_target_different_proposal_distributions(distribution):
    """DE endpoints preserve q (or constrained q) for varied target shapes.

    Each chain uses the same frozen bank but independent random moves.  Exact
    rejection draws provide the reference distribution.  Coordinate and
    diagonal projections jointly expose wrong location, scale, correlation,
    mixture weights, or support handling.  The distribution-free two-sample
    DKW bound keeps the seeded test tolerant of ordinary Monte Carlo noise.
    """
    evaluate, threshold = _distribution_case(distribution)
    bank_rng, oracle_rng, chain_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(8128).spawn(3)
    ]

    def exact_draws(n, rng):
        return np.array(
            [
                draw_constrained_rejection(
                    threshold=threshold, evaluate=evaluate, rng=rng
                ).theta
                for _ in range(n)
            ]
        )

    bank = exact_draws(384, bank_rng)
    oracle = exact_draws(12000, oracle_rng)
    # The excluded row represents the dead point; its value cannot influence
    # the frozen bank or starting-state selection.
    live = [evaluate(bank[0]), *[evaluate(row) for row in bank]]
    replacements = [
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=threshold,
            evaluate=evaluate,
            rng=chain_rng,
        )
        for _ in range(500)
    ]
    endpoints = np.array([replacement.point.theta for replacement in replacements])

    assert all(replacement.n_mh_accepted >= 5 for replacement in replacements)
    assert np.count_nonzero(
        [
            replacement.standardized_squared_displacement > 0
            for replacement in replacements
        ]
    ) > 0.95 * len(replacements)
    assert np.all([point.log_psi > threshold for point in map(evaluate, endpoints)])

    n, m = len(endpoints), len(oracle)
    alpha = 1e-6
    dkw_bound = np.sqrt(np.log(2 / alpha) / (2 * n)) + np.sqrt(
        np.log(2 / alpha) / (2 * m)
    )
    projections = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=float)
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)
    distances = [
        _ks_distance(endpoints @ direction, oracle @ direction)
        for direction in projections
    ]
    assert np.all(np.asarray(distances) < dkw_bound)


@pytest.mark.statistical
def test_de_targets_multimodal_distribution_and_switches_modes():
    """A separated mixture keeps its mass split and permits cross-mode moves."""
    evaluate, threshold = _distribution_case("gaussian_mixture")
    proposal = evaluate.proposal
    bank_rng, oracle_rng, chain_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(419).spawn(3)
    ]
    bank = proposal.sample(384, bank_rng)
    oracle = proposal.sample(12000, oracle_rng)
    live = [evaluate(bank[0]), *[evaluate(row) for row in bank]]
    replacements = [
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=threshold,
            evaluate=evaluate,
            rng=chain_rng,
        )
        for _ in range(500)
    ]
    endpoints = np.array([replacement.point.theta for replacement in replacements])
    starts = np.array([replacement.start_theta for replacement in replacements])

    oracle_modes = proposal.classify(oracle)
    endpoint_modes = proposal.classify(endpoints)
    start_modes = proposal.classify(starts)
    oracle_fractions = np.bincount(oracle_modes, minlength=2) / len(oracle)
    endpoint_fractions = np.bincount(endpoint_modes, minlength=2) / len(endpoints)
    standard_error = np.sqrt(
        oracle_fractions
        * (1 - oracle_fractions)
        * (1 / len(oracle) + 1 / len(endpoints))
    )
    assert np.all(np.abs(endpoint_fractions - oracle_fractions) < 6 * standard_error)

    transitions = np.zeros((2, 2), dtype=int)
    np.add.at(transitions, (start_modes, endpoint_modes), 1)
    assert transitions[0, 1] >= 5
    assert transitions[1, 0] >= 5
    assert np.trace(transitions) < 0.9 * len(endpoints)

    n, m = len(endpoints), len(oracle)
    dkw_bound = np.sqrt(np.log(2e6) / (2 * n)) + np.sqrt(np.log(2e6) / (2 * m))
    directions = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    assert all(
        _ks_distance(endpoints @ direction, oracle @ direction) < dkw_bound
        for direction in directions
    )
