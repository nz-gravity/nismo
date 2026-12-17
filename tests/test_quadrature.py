import numpy as np
import pytest

from nismo.quadrature import (
    dead_log_contribution,
    estimated_live_logz,
    finalize_quadrature,
    live_log_contributions,
    logdiffexp,
    remaining_dlogz,
)


def test_logdiffexp():
    assert logdiffexp(np.log(7), np.log(2)) == pytest.approx(np.log(5))
    assert logdiffexp(0.0, -1e-15) == pytest.approx(np.log(1e-15))
    assert logdiffexp(-1000.0, -np.inf) == -1000.0
    assert logdiffexp(3.0, 3.0) == -np.inf
    assert logdiffexp(-np.inf, -np.inf) == -np.inf
    assert logdiffexp(10000, 9999) == pytest.approx(10000 + np.log1p(-np.exp(-1)))


@pytest.mark.parametrize("a,b", [(0, 1), (np.inf, 0), (0, np.nan)])
def test_invalid_logdiffexp(a, b):
    with pytest.raises(ValueError):
        logdiffexp(a, b)


def test_deterministic_volumes_and_weights():
    nlive = 20
    for iteration in (1, 7, 100):
        log_x, log_delta, log_weight = dead_log_contribution(iteration, nlive, -3.0)
        assert log_x == -iteration / nlive
        mass = np.exp(-(iteration - 1) / nlive) - np.exp(-iteration / nlive)
        assert np.exp(log_delta) == pytest.approx(mass)
        assert np.exp(log_weight) == pytest.approx(mass * np.exp(-3.0))
    live = live_log_contributions(-2.0, np.log([1.0, 3.0]))
    np.testing.assert_allclose(np.exp(live), np.exp(-2.0) * np.array([1.0, 3.0]) / 2)
    assert estimated_live_logz(-2.0, np.log([1.0, 3.0])) == pytest.approx(
        -2 + np.log(2)
    )


def test_final_evidence_and_information_against_direct_arithmetic():
    dead = np.log([0.1, 0.4, 0.6])
    live = np.log([0.8, 1.0])
    result = finalize_quadrature(dead, live)
    volumes = np.r_[
        np.exp(-np.arange(3) / 2) - np.exp(-np.arange(1, 4) / 2),
        np.full(2, np.exp(-1.5) / 2),
    ]
    psi = np.exp(np.r_[dead, live])
    evidence = np.dot(volumes, psi)
    posterior = volumes * psi / evidence
    expected_h = np.dot(posterior, np.log(psi / evidence))
    assert result.logz == pytest.approx(np.log(evidence))
    np.testing.assert_allclose(np.exp(result.log_posterior_weights), posterior)
    assert result.information == pytest.approx(expected_h)
    assert result.logzerr == pytest.approx(np.sqrt(expected_h / 2))


@pytest.mark.parametrize("offset", [-1e12, -10000, 0, 10000, 1e12])
def test_constant_integrand_large_dynamic_range(offset):
    result = finalize_quadrature(np.full(1500, offset), np.full(37, offset))
    assert result.logz == pytest.approx(offset, abs=1e-11)
    assert np.logaddexp.reduce(result.log_posterior_weights) == pytest.approx(
        0, abs=2e-14
    )
    assert 0 <= result.information < 1e-12
    total_volume = np.logaddexp.reduce(
        np.r_[result.dead_log_delta_x, np.full(37, -1500 / 37 - np.log(37))]
    )
    assert total_volume == pytest.approx(0, abs=2e-14)


def test_zero_likelihood_and_no_dead_points():
    result = finalize_quadrature([], [-np.inf, 0.0])
    assert result.logz == pytest.approx(-np.log(2))
    assert result.information == pytest.approx(np.log(2))
    np.testing.assert_equal(result.log_posterior_weights, [-np.inf, 0.0])
    assert result.dead_log_weights.size == 0


@pytest.mark.parametrize(
    "dead,live", [([], []), ([np.nan], [0]), ([0], [np.inf]), ([-np.inf], [-np.inf])]
)
def test_invalid_quadrature_inputs(dead, live):
    with pytest.raises(ValueError):
        finalize_quadrature(dead, live)


def test_stopping_estimate_is_stable():
    assert remaining_dlogz(10000, 10000) == pytest.approx(np.log(2))
    assert remaining_dlogz(-10000, -10001) == pytest.approx(np.log1p(np.exp(-1)))
    assert remaining_dlogz(-np.inf, -np.inf) == np.inf
    assert remaining_dlogz(0, -np.inf) == 0


@pytest.mark.parametrize("iteration,nlive", [(0, 2), (1, 0), (1.5, 2), (True, 2)])
def test_invalid_volume_inputs(iteration, nlive):
    with pytest.raises(ValueError):
        dead_log_contribution(iteration, nlive, 0.0)


def test_initial_zero_plateau_preserves_mass_before_positive_levels():
    dead = np.array([-np.inf, -np.inf, np.log(0.5)])
    live = np.log([1.0, 1.5, 2.0, 2.5])
    result = finalize_quadrature(dead, live)
    remaining = 0.5 * np.exp(-0.25)
    volumes = np.r_[0.25, 0.25, 0.5 - remaining, np.full(4, remaining / 4)]
    assert volumes.sum() == pytest.approx(1)
    assert result.logz == pytest.approx(np.log(volumes @ np.exp(np.r_[dead, live])))
    np.testing.assert_allclose(np.exp(result.dead_log_delta_x), volumes[:3])
    np.testing.assert_allclose(np.exp(result.dead_log_x), [0.75, 0.5, remaining])
