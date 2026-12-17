"""Distribution-level checks for multidimensional frozen-bank DE moves."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from nismo import GaussianProposal

spec = importlib.util.spec_from_file_location(
    "de_multidimensional_reference",
    Path(__file__).resolve().parents[1]
    / "examples"
    / "de_multidimensional_reference.py",
)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def test_ar1_target_density_matches_dense_gaussian():
    proposal = reference.AR1GaussianProposal(7)
    indices = np.arange(proposal.ndim)
    correlation = proposal.rho ** np.abs(indices[:, None] - indices[None, :])
    covariance = correlation * np.outer(proposal.scale, proposal.scale)
    dense = GaussianProposal(proposal.mean, covariance)
    points = proposal.sample(50, np.random.default_rng(19))
    np.testing.assert_allclose(proposal.log_prob(points), dense.log_prob(points))
    np.testing.assert_allclose(
        proposal.whiten(points).var(axis=0).mean(),
        1.0,
        atol=0.35,
    )


@pytest.mark.statistical
def test_de_targets_correlated_gaussians_from_5_to_30_dimensions():
    metrics, _ = reference.run_validation(
        dimensions=(5, 10, 15, 20, 25, 30),
        n_endpoints=100,
        n_reference=5000,
        seed=90421,
    )
    assert [row["ndim"] for row in metrics] == [5, 10, 15, 20, 25, 30]
    for row in metrics:
        ndim = row["ndim"]
        assert row["attempts_per_walk"] == 5 * max(60, 2 * ndim)
        assert 0.03 < row["acceptance_fraction"] < 0.75
        assert row["movement_fraction"] > 0.9
        assert row["median_standardized_squared_displacement"] > 0
        assert row["max_projection_ks"] < row["dkw_bound"]
        assert row["radial_ks"] < row["dkw_bound"]
        variance_tolerance = 0.05 + 8 * np.sqrt(2 / (row["n_endpoints"] * ndim))
        assert abs(row["mean_whitened_variance"] - 1) < variance_tolerance
        assert row["max_abs_whitened_mean"] < 0.5
