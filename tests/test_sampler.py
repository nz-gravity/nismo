import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    Evaluator,
    GaussianProposal,
    ImportanceValidationError,
    Model,
    NestedImportanceSampler,
    NISResult,
)
from nismo.importance import validate_importance


def gaussian_problem():
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    posterior = GaussianProposal([0.8], [[0.8]])
    model = Model(("x",), likelihood.log_prob, prior.log_prob)
    logz = -0.5 * (np.log(2 * np.pi * 5) + 1 / 5)
    return model, prior, posterior, logz


def test_prior_and_exact_posterior_algebra():
    model, prior, posterior, logz = gaussian_problem()
    for theta in np.linspace(-5, 5, 31).reshape(-1, 1):
        point = Evaluator(model, prior)(theta)
        assert point.log_importance_ratio == 0
        assert point.log_psi == point.log_likelihood
        ideal = Evaluator(model, posterior)(theta)
        assert ideal.log_importance_ratio == ideal.log_prior - ideal.log_q
        assert ideal.log_psi == pytest.approx(logz, abs=2e-14)


def test_exact_posterior_finishes_without_de_and_includes_all_live(
    monkeypatch, tmp_path
):
    model, _, posterior, logz = gaussian_problem()

    def forbidden(**kwargs):
        pytest.fail("constant integrand must not request a strict replacement")

    monkeypatch.setattr("nismo.sampler.draw_constrained_de", forbidden)
    result = NestedImportanceSampler(
        model=model, importance=posterior, nlive=128, seed=2
    ).run()
    assert result.niter == 0
    assert result.termination_reason == "flat_log_psi"
    assert result.logz == pytest.approx(logz, abs=1e-13)
    assert result.logzerr < 1e-7
    assert np.std(result.final_live_log_psi) < 2e-14
    np.testing.assert_allclose(result.posterior_weights, 1 / 128)
    assert result.samples.shape == (128, 1)
    result.save(tmp_path)
    restored = NISResult.load(tmp_path)
    np.testing.assert_array_equal(
        restored.final_live_log_weights, result.final_live_log_weights
    )
    assert restored.importance == result.importance
    assert restored.importance_diagnostics == result.importance_diagnostics
    np.testing.assert_array_equal(
        restored.resample_posterior(20, seed=7), result.resample_posterior(20, seed=7)
    )


@pytest.mark.statistical
@pytest.mark.parametrize("choice", ["prior", "imperfect"])
@pytest.mark.parametrize("seed", [17, 231])
def test_complete_gaussian_nis_evidence_and_posterior(choice, seed):
    model, prior, _, logz = gaussian_problem()
    q = prior if choice == "prior" else GaussianProposal([1.2], [[1.4]])
    result = NestedImportanceSampler(
        model=model, importance=q, nlive=64, seed=seed
    ).run(
        dlogz=0.1,
        max_iterations=1000,
    )
    assert result.termination_reason == "dlogz"
    assert abs(result.logz - logz) < max(0.12, 5 * result.logzerr)
    weights = result.posterior_weights
    assert weights.sum() == pytest.approx(1)
    mean = weights @ result.samples[:, 0]
    variance = weights @ (result.samples[:, 0] - mean) ** 2
    assert mean == pytest.approx(0.8, abs=0.25)
    assert variance == pytest.approx(0.8, abs=0.25)
    assert np.all(np.diff(result.dead_log_psi) > 0)
    assert result.final_live_log_psi.min() > result.dead_log_psi[-1]
    if choice == "prior":
        np.testing.assert_array_equal(result.dead_log_importance_ratio, 0)
        np.testing.assert_array_equal(result.dead_log_psi, result.dead_log_likelihood)
    # Independent direct arithmetic verifies final live volume and no second pi/q.
    volumes = np.r_[
        np.exp(-np.arange(result.niter) / result.nlive)
        - np.exp(-np.arange(1, result.niter + 1) / result.nlive),
        np.full(result.nlive, np.exp(-result.niter / result.nlive) / result.nlive),
    ]
    psi = np.exp(np.r_[result.dead_log_psi, result.final_live_log_psi])
    assert volumes.sum() == pytest.approx(1)
    assert np.log(volumes @ psi) == pytest.approx(result.logz)
    np.testing.assert_allclose(weights, volumes * psi / (volumes @ psi))
    row = result.trace.dead_points[-1]
    assert row["remaining_dlogz"] < 0.1
    assert row["logz_total_estimate"] == pytest.approx(result.logz)
    assert row["live_logq_std"] == pytest.approx(np.std(result.final_live_log_q))
    assert row["live_logpsi_std"] == pytest.approx(np.std(result.final_live_log_psi))


def test_worse_importance_has_larger_pseudo_likelihood_spread():
    model, prior, posterior, _ = gaussian_problem()
    points = posterior.sample(500, np.random.default_rng(8))
    proposals = [posterior, GaussianProposal([1.2], [[1.4]]), prior]
    spreads = [
        np.std([Evaluator(model, q)(row).log_psi for row in points]) for q in proposals
    ]
    assert spreads[0] < 1e-14 < spreads[1] < spreads[2]


def test_max_iterations_reproducibility_and_trace():
    model, prior, _, _ = gaussian_problem()
    first_sampler = NestedImportanceSampler(
        model=model, importance=prior, nlive=8, seed=12
    )
    first = first_sampler.run(dlogz=1e-12, max_iterations=3)
    second = NestedImportanceSampler(
        model=model, importance=prior, nlive=8, seed=12
    ).run(
        dlogz=1e-12,
        max_iterations=3,
    )
    assert first.niter == 3
    assert first.termination_reason == "max_iterations"
    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.trace == second.trace
    for i, row in enumerate(first.trace.dead_points, 1):
        assert row["log_x_previous"] == -(i - 1) / 8
        assert row["log_x"] == -i / 8
        assert row["log_importance_ratio"] == 0
        assert row["delta_log_target"] == row["log_psi"] - row["live_logpsi_median"]
    with pytest.raises(RuntimeError, match="once"):
        first_sampler.run()


def test_support_leakage_is_rejected_with_zero_mass_accounted_for(tmp_path):
    class Leaky:
        ndim = 1
        calls = 0

        def sample(self, n, rng):
            self.calls += 1
            return rng.uniform(-1, 1, (n, 1))

        def log_prob(self, theta):
            return np.full(np.asarray(theta).shape[:-1], -np.log(2))

    q = Leaky()
    model = Model(("x",), lambda x: 0.0, lambda x: 0.0 if 0 <= x[0] <= 1 else -np.inf)
    sampler = NestedImportanceSampler(model=model, importance=q, nlive=128, seed=1)
    result = sampler.run(print_progress=False)
    assert result.n_prior_rejected > 0
    assert result.importance_diagnostics["n_support_leaks"] > 0
    assert result.niter > 0
    assert np.all(result.dead_log_psi == -np.inf)
    assert np.all(result.posterior_weights[: result.niter] == 0)
    assert np.all((result.final_live_theta >= 0) & (result.final_live_theta <= 1))
    # q=1/2 and psi=2 inside the prior. Retain the initial positive mass.
    expected_logz = np.log(2 * (1 - result.niter / result.nlive))
    assert result.logz == pytest.approx(expected_logz)
    assert abs(result.logz) < 0.3
    assert result.trace.dead_points[-1]["logz_total_estimate"] == pytest.approx(
        result.logz
    )
    result.save(tmp_path)
    assert NISResult.load(tmp_path).logz == result.logz


@pytest.mark.parametrize("kind", ["shape", "nan", "batch", "rng", "density"])
def test_importance_contract_failure(kind):
    class Bad:
        ndim = 1
        count = 0

        def sample(self, n, rng):
            self.count += 1
            values = rng.normal(size=(n, 1))
            if kind == "shape":
                return values.T
            if kind == "nan":
                values[0] = np.nan
            return values + (self.count if kind == "rng" else 0)

        def log_prob(self, theta):
            if kind == "density":
                return np.full(theta.shape[:-1], np.nan)
            return np.full(
                theta.shape[:-1], 1.0 if kind == "batch" and theta.ndim == 2 else 0.0
            )

    with pytest.raises(ImportanceValidationError):
        validate_importance(Bad(), np.random.default_rng(2))


def test_failed_de_propagates_without_retry(monkeypatch):
    model, prior, _, _ = gaussian_problem()
    calls = []

    def fail(**kwargs):
        calls.append(1)
        raise ConstrainedSamplingError("no movement")

    monkeypatch.setattr("nismo.sampler.draw_constrained_de", fail)
    with pytest.raises(ConstrainedSamplingError, match="no movement"):
        NestedImportanceSampler(model=model, importance=prior, nlive=8, seed=1).run()
    assert calls == [1]


@pytest.mark.parametrize("kwargs", [{"nlive": 2}, {"nlive": True}, {"seed": -1}])
def test_bad_sampler_configuration(kwargs):
    model, prior, _, _ = gaussian_problem()
    with pytest.raises(ValueError):
        NestedImportanceSampler(model=model, importance=prior, **kwargs)


def test_beta_parameter_order_and_run_configuration():
    model, prior, _, _ = gaussian_problem()
    with pytest.raises(NotImplementedError):
        NestedImportanceSampler(model=model, importance=prior, beta=0.5)
    for kwargs in ({"dlogz": 0}, {"dlogz": np.nan}, {"max_iterations": 0}):
        with pytest.raises(ValueError):
            NestedImportanceSampler(model=model, importance=prior).run(**kwargs)

    class WrongOrder:
        parameter_names = ("other",)

    with pytest.raises(ValueError, match="names/order"):
        NestedImportanceSampler(model=model, importance=WrongOrder())


def test_all_outside_initial_draws_fail_without_calling_likelihood():
    def forbidden(theta):
        pytest.fail("outside-prior points must skip the likelihood")

    model = Model(("x",), forbidden, lambda theta: -np.inf)
    sampler = NestedImportanceSampler(
        model=model, importance=GaussianProposal([0], [[1]]), nlive=8, seed=1
    )
    with pytest.raises(ValueError, match="all live pseudo-likelihoods are zero"):
        sampler.run(print_progress=False)
    assert sampler.evaluate.n_likelihood_calls == 0
