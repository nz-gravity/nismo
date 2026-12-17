"""Check benchmark bookkeeping independently of a long stochastic run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nismo import ConstrainedSamplingError, GaussianProposal, NISResult

spec = importlib.util.spec_from_file_location(
    "shell_benchmark",
    Path(__file__).resolve().parents[1] / "examples" / "benchmark_gaussian_shell.py",
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_shell_symmetry_normalization_and_prior():
    shell = benchmark.TwinGaussianShell()
    theta = np.zeros(30)
    theta[0] = 3.5
    theta[1] = 2
    expected = -np.log(0.1 * np.sqrt(2 * np.pi))
    assert shell.log_likelihood(theta) == pytest.approx(expected)
    assert shell.log_likelihood(-theta) == pytest.approx(expected)
    assert shell.log_prior(theta) == pytest.approx(-30 * np.log(12))
    theta[0] = 6.01
    assert shell.log_prior(theta) == -np.inf


def test_radial_reference_matches_supplied_benchmark():
    pytest.importorskip("scipy")
    logz, bound = benchmark.reference_logz(30)
    assert logz == pytest.approx(-60.13, abs=0.005)
    assert 0 < bound < 0.0001


def test_zero_weight_prior_invalid_points_do_not_poison_kl():
    metrics = benchmark.posterior_metrics(
        np.array([[-7.0], [-3.5], [3.5]]),
        np.array([np.nan, 2.0, 2.0]),
        np.array([0.0, 0.5, 0.5]),
        -60.0,
    )
    assert metrics == {"kl_posterior_prior": 62.0, "positive_mode_mass": 0.5}


def test_failed_walk_aborts_once_and_keeps_unmodified_live_set(monkeypatch, tmp_path):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise ConstrainedSamplingError("deliberate failed walk")

    monkeypatch.setattr(benchmark, "draw_constrained_de", fail)
    proposal = GaussianProposal(np.zeros(30), 0.01 * np.eye(30))
    args = SimpleNamespace(max_iterations=100, max_wall_time=30, dlogz=0.1)
    row = benchmark.run_current(
        benchmark.TwinGaussianShell(), proposal, 5, 123, args, tmp_path
    )
    assert len(calls) == 1
    assert row["status"] == "incomplete"
    assert row["termination_reason"] == "constrained_sampling_failed"
    result = NISResult.load(tmp_path / "nismo")
    assert result.niter == 0
    assert result.nlive == 5
    np.testing.assert_array_equal(
        result.final_live_theta, proposal.sample(5, np.random.default_rng(123))
    )


def test_initial_outside_prior_draw_keeps_its_zero_volume_contribution(tmp_path):
    class FixedDraws:
        ndim = 30

        def sample(self, n, rng):
            points = np.zeros((n, 30))
            points[:, 0] = 3.5
            points[:, 1] = 2.0
            if n == 3:
                points[0, 0] = 7.0
            return points

        def log_prob(self, theta):
            return np.asarray(0.0)

    args = SimpleNamespace(max_iterations=1, max_wall_time=30, dlogz=0.1)
    benchmark.run_current(
        benchmark.TwinGaussianShell(), FixedDraws(), 3, 123, args, tmp_path
    )
    result = NISResult.load(tmp_path / "nismo")
    assert result.niter == 1
    assert result.dead_log_psi[0] == -np.inf
    # One zero draw out of three leaves estimated positive q mass 2/3.
    assert result.dead_log_x[0] == pytest.approx(np.log(2 / 3))
    assert result.logz == pytest.approx(result.final_live_log_psi[0] + np.log(2 / 3))
    assert result.n_prior_calls == 4
    assert result.n_prior_rejected == 1
    assert result.n_likelihood_calls == 3
