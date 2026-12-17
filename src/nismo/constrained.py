"""Constrained weighted walks and an exact rejection oracle."""

from collections.abc import Sequence
from typing import Optional

import numpy as np

from .de import DESettings
from .diagnostics import Replacement
from .evaluate import EvaluatedPoint, EvaluationError, Evaluator
from .moves import (
    MoveWeights,
    propose_rwalk,
    propose_stretch,
    select_move,
    validate_rwalk_scale,
    validate_stretch_scale,
)


class ConstrainedSamplingError(RuntimeError):
    """The constraint could not be sampled with adequate movement.

    A failed walk exposes its complete diagnostics as ``replacement``.
    The kernel fails without retry. Sampler-level bounded recovery is a
    heuristic: selecting a successful retry can bias replacement endpoints.
    """

    def __init__(self, message: str, *, replacement: Optional[Replacement] = None):
        super().__init__(message)
        self.replacement = replacement


def _check_threshold(threshold: float) -> None:
    if np.isnan(threshold) or np.isposinf(threshold):
        raise ValueError("threshold must be finite or -inf")


def _reference_pair(size: int, rng: np.random.Generator) -> tuple[int, int]:
    """Uniform ordered pair without replacement (both orientations equally likely)."""
    a = int(rng.integers(size))
    b = int(rng.integers(size - 1))
    return a, b + (b >= a)


def _de_increment(
    bank: np.ndarray,
    a: int,
    b: int,
    jitter_scale: np.ndarray,
    rng: np.random.Generator,
    *,
    gamma: Optional[float] = None,
) -> np.ndarray:
    if gamma is None:
        gamma = 2.38 / np.sqrt(2 * bank.shape[1])
    return gamma * (bank[a] - bank[b]) + jitter_scale * rng.standard_normal(
        bank.shape[1]
    )


def draw_constrained_de(
    *,
    live: Sequence[EvaluatedPoint],
    worst: int,
    threshold: float,
    evaluate: Evaluator,
    rng: np.random.Generator,
    de: Optional[DESettings] = None,
    start_index: Optional[int] = None,
) -> Replacement:
    """Run the original DE-only walk, preserving its bank and RNG sequence."""
    return draw_constrained_mixture(
        live=live,
        worst=worst,
        threshold=threshold,
        evaluate=evaluate,
        rng=rng,
        de=de,
        start_index=start_index,
    )


def draw_constrained_mixture(
    *,
    live: Sequence[EvaluatedPoint],
    worst: int,
    threshold: float,
    evaluate: Evaluator,
    rng: np.random.Generator,
    de: Optional[DESettings] = None,
    start_index: Optional[int] = None,
    move_weights=None,
    stretch_scale: float = 1.5,
    rwalk_scale: float = 1.0,
) -> Replacement:
    """Approximate a draw from q(theta) I[log_psi > threshold].

    Select a move at every proposal using fixed, state-independent weights.
    DE and rwalk are symmetric; stretch adds (ndim - 1) * log(z) to the log q ratio.
    When stretch is enabled, its partners and DE donors use a frozen complementary
    bank that excludes the start and discarded point. DE-only walks retain their
    original all-survivor bank for backward compatibility.

    Every walk runs its predetermined number of proposals, then requires at
    least min_accepted actual moves. A failed walk raises without
    extension or restart. Scale and length may be tuned for subsequent walks.
    """
    _check_threshold(threshold)
    weights = MoveWeights.resolve(move_weights)
    stretch_scale = validate_stretch_scale(stretch_scale)
    rwalk_scale = validate_rwalk_scale(rwalk_scale)
    probabilities = weights.probabilities
    move_names = tuple(probabilities)
    move_probabilities = tuple(probabilities.values())
    label = "/".join("DE" if name == "de" else name for name in move_names)
    if de is not None and not isinstance(de, DESettings):
        raise TypeError("de must be DESettings or None")
    settings = (DESettings() if de is None else de).resolve(evaluate.model.ndim)
    if len(live) < 3:
        raise ValueError("walk requires at least three live points (two survivors)")
    if weights.de and weights.stretch and len(live) < 4:
        raise ValueError("DE/stretch requires at least four live points")
    if (
        isinstance(worst, bool)
        or not isinstance(worst, (int, np.integer))
        or not 0 <= worst < len(live)
    ):
        raise ValueError("worst must index the live list")
    indices = [index for index in range(len(live)) if index != worst]
    survivors = [live[index] for index in indices]
    ndim = evaluate.model.ndim
    if any(point.theta.shape != (ndim,) for point in survivors):
        raise ValueError("survivor dimensions must match the model")
    if any(
        not np.isfinite(point.log_q)
        or not np.isfinite(point.log_psi)
        or point.log_psi <= threshold
        for point in survivors
    ):
        raise ConstrainedSamplingError(
            "every survivor must be finite and strictly above threshold"
        )
    bank = np.stack([point.theta for point in survivors])
    bank.setflags(write=False)
    scale = np.std(bank, axis=0, ddof=1)
    scale = np.maximum(scale, 1e-12 * np.maximum(1.0, np.max(np.abs(bank), axis=0)))
    rwalk_step = rwalk_scale * scale if weights.rwalk else None
    if rwalk_step is not None and not np.all(np.isfinite(rwalk_step)):
        raise ValueError("rwalk_scale produces non-finite proposal steps")
    # Keep even a collapsed coordinate's perturbation representable. The
    # floor depends only on the frozen bank, preserving proposal symmetry.
    jitter_floor = (
        32 * np.finfo(float).eps * np.maximum(1.0, np.max(np.abs(bank), axis=0))
    )
    jitter_scale = np.maximum(settings.jitter * scale, jitter_floor)
    if start_index is None:
        start_local = int(rng.integers(len(survivors)))
    else:
        if (
            isinstance(start_index, bool)
            or not isinstance(start_index, (int, np.integer))
            or start_index not in indices
        ):
            raise ValueError("start_index must identify a surviving live point")
        start_local = indices.index(int(start_index))
    start = current = survivors[start_local]
    proposal_bank = bank
    if weights.stretch:
        proposal_bank = np.delete(bank, start_local, axis=0)
        proposal_bank.setflags(write=False)
        if weights.de:
            # Proposal geometry also comes only from the complementary bank.
            # Keep the all-survivor scale above for displacement diagnostics.
            magnitude = np.maximum(1.0, np.max(np.abs(proposal_bank), axis=0))
            proposal_scale = np.maximum(
                np.std(proposal_bank, axis=0, ddof=1), 1e-12 * magnitude
            )
            jitter_scale = np.maximum(
                settings.jitter * proposal_scale,
                32 * np.finfo(float).eps * magnitude,
            )
        if not weights.de and not weights.rwalk:
            # The fixed partners must span the space themselves. If their
            # affine hull is a hyperplane, positive z cannot take the current
            # point across it, even when current + partners have full rank.
            centered_bank = proposal_bank - np.mean(proposal_bank, axis=0)
            coordinate_scale = np.max(np.abs(centered_bank), axis=0)
            coordinate_scale = np.where(coordinate_scale > 0, coordinate_scale, 1)
            if (
                len(proposal_bank) <= ndim
                or np.linalg.matrix_rank(centered_bank / coordinate_scale) < ndim
            ):
                raise ConstrainedSamplingError(
                    "stretch-only requires fixed partners spanning the parameter space "
                    "(nlive >= ndim + 3)"
                )
    target_accepted = settings.min_accepted
    n_proposed = settings.n_steps
    assert n_proposed is not None and target_accepted is not None
    prior_before = evaluate.n_prior_rejected
    likelihood_before = evaluate.n_likelihood_calls
    constraint_passed = accepted = 0
    move_stats = {
        name: dict(
            n_proposed=0,
            n_prior_rejected=0,
            n_constraint_passed=0,
            n_mh_accepted=0,
            likelihood_calls=0,
            sum_standardized_squared_jump=0.0,
        )
        for name in move_names
    }

    for _ in range(n_proposed):
        move = select_move(move_names, move_probabilities, rng)
        stats = move_stats[move]
        stats["n_proposed"] += 1
        if move == "de":
            a, b = _reference_pair(len(proposal_bank), rng)
            theta = current.theta + _de_increment(
                proposal_bank, a, b, jitter_scale, rng, gamma=settings.gamma
            )
            log_hastings = 0.0
        elif move == "stretch":
            theta, log_hastings = propose_stretch(
                current.theta, proposal_bank, stretch_scale, rng
            )
        else:
            theta = propose_rwalk(current.theta, rwalk_step, rng)
            log_hastings = 0.0
        prior_count = evaluate.n_prior_rejected
        likelihood_count = evaluate.n_likelihood_calls
        proposed = evaluate(theta)
        stats["n_prior_rejected"] += evaluate.n_prior_rejected - prior_count
        stats["likelihood_calls"] += evaluate.n_likelihood_calls - likelihood_count
        if proposed.log_psi <= threshold:
            continue
        constraint_passed += 1
        stats["n_constraint_passed"] += 1
        log_alpha = min(0.0, proposed.log_q - current.log_q + log_hastings)
        uniform = float(rng.random())
        log_uniform = np.log(uniform) if uniform > 0 else -np.inf
        accept = log_uniform < log_alpha
        if accept and not np.array_equal(proposed.theta, current.theta):
            jump = (proposed.theta - current.theta) / scale
            stats["sum_standardized_squared_jump"] += min(
                float(jump @ jump), 4.0 * ndim
            )
            current = proposed
            accepted += 1
            stats["n_mh_accepted"] += 1

    displacement = current.theta - start.theta
    standardized = displacement / scale
    if weights.rwalk:
        # The diagonal diagnostic avoids dense covariance work on rwalk runs.
        distance = float(standardized @ standardized)
    else:
        # Preserve the original DE/stretch diagnostic and DE-only replay.
        centered = (bank - np.mean(bank, axis=0)) / scale
        covariance = centered.T @ centered / (len(bank) - 1)
        covariance += 1e-8 * np.eye(ndim)
        distance = float(standardized @ np.linalg.solve(covariance, standardized))
    replacement = Replacement(
        point=current,
        start_index=indices[start_local],
        start_theta=start.theta,
        n_proposed=n_proposed,
        n_prior_rejected=evaluate.n_prior_rejected - prior_before,
        n_constraint_passed=constraint_passed,
        n_mh_accepted=accepted,
        squared_displacement=float(displacement @ displacement),
        standardized_squared_displacement=max(0.0, distance),
        likelihood_calls=evaluate.n_likelihood_calls - likelihood_before,
        move_stats=move_stats,
    )
    if accepted < target_accepted:
        raise ConstrainedSamplingError(
            f"{label} accepted {accepted}/{target_accepted} required moves in {n_proposed} proposals "
            f"at threshold {threshold}; constraint passes={constraint_passed}",
            replacement=replacement,
        )
    return replacement


def draw_constrained_rejection(
    *,
    threshold: float,
    evaluate: Evaluator,
    rng: np.random.Generator,
    max_proposals: int = 100_000,
) -> EvaluatedPoint:
    """Exact independent rejection for initial zero levels and test oracles.

    A finite cap prevents impossible constraints hanging a test indefinitely.
    Every accepted draw is independent of the number of preceding failures.
    """
    _check_threshold(threshold)
    if (
        isinstance(max_proposals, bool)
        or not isinstance(max_proposals, (int, np.integer))
        or max_proposals < 1
    ):
        raise ValueError("max_proposals must be a positive integer")
    for _ in range(max_proposals):
        theta = np.asarray(evaluate.proposal.sample(1, rng), dtype=float)
        if theta.shape != (1, evaluate.model.ndim) or not np.all(np.isfinite(theta)):
            raise EvaluationError(
                "proposal.sample(1) must return a finite (1, ndim) array"
            )
        point = evaluate(theta[0])
        if point.log_psi > threshold:
            return point
    raise ConstrainedSamplingError(
        f"rejection oracle exhausted {max_proposals} proposals at threshold {threshold}"
    )
