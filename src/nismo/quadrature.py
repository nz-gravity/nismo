"""Deterministic expected nested-sampling volumes and log-space sums."""

from dataclasses import dataclass

import numpy as np


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _log_values(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or np.any(np.isnan(values)) or np.any(np.isposinf(values)):
        raise ValueError(f"{name} must be a vector of finite values or -inf")
    return values


def logdiffexp(log_a: float, log_b: float) -> float:
    """log(exp(a) - exp(b)), including equal inputs (zero mass => -inf)."""
    if np.isnan(log_a) or np.isnan(log_b) or np.isposinf(log_a) or np.isposinf(log_b):
        raise ValueError("logdiffexp requires finite inputs or -inf")
    if log_b > log_a:
        raise ValueError("log_a must be >= log_b")
    if log_a == log_b:
        return -np.inf
    return float(log_a + np.log(-np.expm1(log_b - log_a)))


def log_volume(iteration: int, nlive: int, n_zero: int = 0) -> float:
    """Remove initial zero-density ties with linear, not exponential, shrinkage.

    k zero draws among N initial draws estimate positive q mass as (N-k)/N.
    Subsequent positive levels use the usual expected log shrinkage.
    """
    removed = min(iteration, n_zero)
    if removed >= nlive:
        raise ValueError("all initial pseudo-likelihoods are zero")
    return float(np.log1p(-removed / nlive) - (iteration - removed) / nlive)


def dead_log_contribution(
    iteration: int, nlive: int, log_psi: float, *, n_zero: int = 0
) -> tuple[float, float, float]:
    """Return (log X_i, log Delta X_i, log evidence contribution), i >= 1."""
    _positive_integer(iteration, "iteration")
    _positive_integer(nlive, "nlive")
    _log_values(np.asarray([log_psi]), "log_psi")
    log_x = log_volume(iteration, nlive, n_zero)
    # The analytic gap avoids subtracting nearly equal log volumes at large i.
    log_delta_x = (
        -np.log(nlive)
        if iteration <= n_zero
        else log_volume(iteration - 1, nlive, n_zero) + np.log(-np.expm1(-1.0 / nlive))
    )
    return log_x, float(log_delta_x), float(log_delta_x + log_psi)


def live_log_contributions(log_x: float, live_log_psi: np.ndarray) -> np.ndarray:
    live = _log_values(live_log_psi, "live_log_psi")
    if live.size == 0 or not np.isfinite(log_x) or log_x > 0:
        raise ValueError(
            "live points must be nonempty and log_x must be finite and <= 0"
        )
    return live + (log_x - np.log(live.size))


def estimated_live_logz(log_x: float, live_log_psi: np.ndarray) -> float:
    return float(np.logaddexp.reduce(live_log_contributions(log_x, live_log_psi)))


def remaining_dlogz(logz_dead: float, logz_live: float) -> float:
    """log(1 + Z_live/Z_dead); no dead mass means no stopping yet."""
    _log_values(np.asarray([logz_dead, logz_live]), "log evidence")
    if logz_dead == -np.inf:
        return np.inf
    return float(np.logaddexp(0.0, logz_live - logz_dead))


@dataclass(frozen=True)
class QuadratureSummary:
    logz: float
    logzerr: float
    information: float
    dead_log_x: np.ndarray
    dead_log_delta_x: np.ndarray
    dead_log_weights: np.ndarray
    final_live_log_weights: np.ndarray
    log_posterior_weights: np.ndarray


def finalize_quadrature(
    dead_log_psi: np.ndarray, live_log_psi: np.ndarray
) -> QuadratureSummary:
    """Recompute everything from cached pseudo-likelihoods, without a model.

    Posterior weights are ordered as all dead points, then final live points.
    H is the discrete KL information relative to q. sqrt(H/nlive) is the
    usual NS approximation; it does not account for MCMC correlations.
    """
    dead = _log_values(dead_log_psi, "dead_log_psi")
    live = _log_values(live_log_psi, "live_log_psi")
    nlive = live.size
    _positive_integer(nlive, "nlive")
    iteration = np.arange(1, dead.size + 1, dtype=float)
    n_zero = int(np.count_nonzero(np.isneginf(dead)))
    if np.any(np.isneginf(dead[n_zero:])):
        raise ValueError("zero-density dead points must precede positive levels")
    removed = np.minimum(iteration, n_zero)
    if n_zero >= nlive:
        raise ValueError("all initial pseudo-likelihoods are zero")
    log_x = np.log1p(-removed / nlive) - (iteration - removed) / nlive
    previous = np.r_[0.0, log_x[:-1]] if dead.size else np.array([])
    log_delta = np.where(
        iteration <= n_zero,
        -np.log(nlive),
        previous + np.log(-np.expm1(-1.0 / nlive)),
    )
    final_log_x = log_volume(dead.size, nlive, n_zero)
    log_volumes = np.concatenate(
        (log_delta, np.full(nlive, final_log_x - np.log(nlive)))
    )
    log_psi = np.concatenate((dead, live))
    offset = float(np.max(log_psi))
    if not np.isfinite(offset):
        raise ValueError(
            "all pseudo-likelihoods are zero; posterior weights are undefined"
        )
    # Subtract a common likelihood scale BEFORE adding log volumes, so even
    # constants near +/-1e12 retain accurately normalized posterior weights.
    with np.errstate(over="ignore"):
        centered = log_psi - offset
    centered_weights = log_volumes + centered
    log_normalizer = float(np.logaddexp.reduce(centered_weights))
    log_posterior = centered_weights - log_normalizer
    weights = np.exp(log_posterior)
    positive = weights > 0
    information = float(
        np.sum(weights[positive] * (centered[positive] - log_normalizer))
    )
    if information < -1e-10:
        raise ArithmeticError(f"negative information: {information}")
    information = max(0.0, information)
    return QuadratureSummary(
        logz=offset + log_normalizer,
        logzerr=float(np.sqrt(information / nlive)),
        information=information,
        dead_log_x=log_x,
        dead_log_delta_x=log_delta,
        dead_log_weights=log_delta + dead,
        final_live_log_weights=live_log_contributions(final_log_x, live),
        log_posterior_weights=log_posterior,
    )
