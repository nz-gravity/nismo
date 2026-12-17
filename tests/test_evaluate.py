import numpy as np
import pytest

from nismo import EvaluatedPoint, EvaluationError, Evaluator, GaussianProposal, Model


def test_identity_and_call_order():
    calls = []

    class Proposal:
        ndim = 1

        def log_prob(self, theta):
            calls.append("q")
            return -3.0

    def prior(theta):
        calls.append("prior")
        return -2.0

    def likelihood(theta):
        calls.append("likelihood")
        return -4.0

    evaluate = Evaluator(Model(("x",), likelihood, prior), Proposal())
    point = evaluate([0.0])
    assert point.log_psi == point.log_likelihood + point.log_prior - point.log_q == -3.0
    assert calls == ["prior", "q", "likelihood"]
    assert evaluate.n_prior_calls == evaluate.n_likelihood_calls == 1
    assert evaluate.n_prior_rejected == 0


def test_outside_prior_skips_q_and_likelihood():
    def forbidden(theta):
        pytest.fail("expensive callback should not be called")

    class Proposal:
        ndim = 1
        log_prob = staticmethod(forbidden)

    evaluate = Evaluator(Model(("x",), forbidden, lambda x: -np.inf), Proposal())
    point = evaluate([2.0])
    assert point.log_psi == -np.inf
    assert np.isnan(point.log_q) and np.isnan(point.log_likelihood)
    assert evaluate.n_prior_calls == evaluate.n_prior_rejected == 1
    assert evaluate.n_likelihood_calls == 0


@pytest.mark.parametrize("field", ["prior", "q", "likelihood"])
@pytest.mark.parametrize("value", [np.nan, np.inf, [0.0], 1j])
def test_bad_callback_values_are_explicit(field, value):
    class Proposal:
        ndim = 1

        def log_prob(self, theta):
            return value if field == "q" else 0.0

    evaluate = Evaluator(
        Model(
            ("x",),
            lambda x: value if field == "likelihood" else 0.0,
            lambda x: value if field == "prior" else 0.0,
        ),
        Proposal(),
    )
    with pytest.raises(EvaluationError, match="log_" + field):
        evaluate([0.0])


def test_zero_q_is_an_error_but_zero_likelihood_is_valid():
    class Proposal:
        ndim = 1

        def log_prob(self, theta):
            return -np.inf

    model = Model(("x",), lambda x: -np.inf, lambda x: 0.0)
    with pytest.raises(EvaluationError, match="log_q"):
        Evaluator(model, Proposal())([0.0])
    evaluate = Evaluator(model, GaussianProposal([0.0], [[1.0]]))
    assert evaluate([0.0]).log_psi == -np.inf


@pytest.mark.parametrize("theta", [[np.nan, 0], [np.inf, 0], [[0, 0]], [0]])
def test_bad_parameters_fail_before_callbacks(half_normal_evaluator, theta):
    with pytest.raises(EvaluationError, match="theta"):
        half_normal_evaluator(theta)
    assert half_normal_evaluator.n_prior_calls == 0


def test_beta_and_dimension_validation():
    model = Model(("x",), lambda x: 0.0, lambda x: 0.0)
    with pytest.raises(NotImplementedError):
        Evaluator(model, GaussianProposal([0.0], [[1.0]]), beta=0.9)
    with pytest.raises(ValueError, match="dimensions"):
        Evaluator(model, GaussianProposal(np.zeros(2), np.eye(2)))


def test_cached_theta_cannot_be_mutated():
    theta = np.array([1.0])
    point = EvaluatedPoint(theta, 0.0, 0.0, 0.0, 0.0)
    theta[0] = 2.0
    assert point.theta[0] == 1.0
    with pytest.raises(ValueError):
        point.theta[0] = 3.0


@pytest.mark.parametrize("names", [(), ("",), ("x", "x"), (1,)])
def test_bad_parameter_names(names):
    with pytest.raises(ValueError):
        Model(names, lambda x: 0.0, lambda x: 0.0)


def test_callback_exception_is_not_swallowed():
    def broken(theta):
        raise RuntimeError("model bug")

    evaluate = Evaluator(
        Model(("x",), broken, lambda x: 0.0), GaussianProposal([0], [[1]])
    )
    with pytest.raises(RuntimeError, match="model bug"):
        evaluate([0])
    assert evaluate.n_likelihood_calls == 1
