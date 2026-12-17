"""Replacement records and the two per-iteration diagnostic tables."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .evaluate import EvaluatedPoint
from .quadrature import (
    dead_log_contribution,
    estimated_live_logz,
    log_volume,
    remaining_dlogz,
)


def live_statistics(live: Sequence[EvaluatedPoint]) -> dict[str, float]:
    """Post-replacement density/constraint diagnostics; never used as weights."""
    result = {}
    for attribute, label in (("log_q", "logq"), ("log_psi", "logpsi")):
        values = np.asarray([getattr(point, attribute) for point in live])
        for name, function in (("min", np.min), ("median", np.median), ("max", np.max)):
            result[f"live_{label}_{name}"] = float(function(values))
        result[f"live_{label}_std"] = (
            float(np.std(values)) if np.all(np.isfinite(values)) else np.nan
        )
    return result


@dataclass(frozen=True)
class Replacement:
    point: EvaluatedPoint
    start_index: int
    start_theta: np.ndarray
    n_proposed: int
    n_prior_rejected: int
    n_constraint_passed: int
    n_mh_accepted: int
    squared_displacement: float
    standardized_squared_displacement: float
    likelihood_calls: int
    # Per-move counters; persisted in sampler move_settings and recovery history.
    move_stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        start = np.array(self.start_theta, dtype=float, copy=True)
        start.setflags(write=False)
        object.__setattr__(self, "start_theta", start)


@dataclass
class RunTrace:
    """In-memory records only. I/O belongs to NISResult.save.

    Live statistics describe the live set AFTER replacement. start_live_index
    refers to the original live list, before removing its worst point.
    After recovery, counts sum all attempts; start and displacement describe
    the last attempt. Per-attempt details are saved in result.de_settings.
    Per-move replacement totals are saved in result.move_settings.
    Independent pool and zero-plateau replacements use start_live_index=-1, no MH
    accepts, and no standardized walk displacement.
    mh_acceptance_fraction is accepted / constraint-passed; the extra
    overall_acceptance_fraction is accepted / proposed.
    """

    parameter_names: tuple[str, ...]
    dead_points: list[dict] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)

    @property
    def dead_columns(self) -> list[str]:
        return [
            "iteration",
            *[f"theta_{name}" for name in self.parameter_names],
            "log_likelihood",
            "log_prior",
            "log_q",
            "log_importance_ratio",
            "log_psi",
            "delta_log_target",
            "log_x_previous",
            "log_x",
            "log_delta_x",
            "log_evidence_contribution",
            "logz_dead",
            "logz_live_estimate",
            "logz_total_estimate",
            "remaining_dlogz",
            *[
                f"live_{density}_{stat}"
                for density in ("logq", "logpsi")
                for stat in ("min", "median", "max", "std")
            ],
        ]

    @property
    def replacement_columns(self) -> list[str]:
        return [
            "iteration",
            "start_live_index",
            *[
                f"{prefix}_theta_{name}"
                for name in self.parameter_names
                for prefix in ("start", "replacement")
            ],
            "n_proposed",
            "n_prior_rejected",
            "n_constraint_passed",
            "n_mh_accepted",
            "constraint_pass_fraction",
            "mh_acceptance_fraction",
            "overall_acceptance_fraction",
            "squared_displacement",
            "standardized_squared_displacement",
            "likelihood_calls",
            "live_logpsi_min",
            "live_logpsi_median",
            "live_logpsi_max",
            "live_logpsi_std",
        ]

    def record(
        self,
        *,
        dead: EvaluatedPoint,
        replacement: Replacement,
        live: Sequence[EvaluatedPoint],
    ) -> None:
        iteration = len(self.dead_points) + 1
        ndim = len(self.parameter_names)
        if not live or any(
            point.theta.shape != (ndim,) for point in [dead, replacement.point, *live]
        ):
            raise ValueError("trace point dimensions must match parameter_names")
        n_zero = 0
        for row in self.dead_points:
            if row["log_psi"] != -np.inf:
                break
            n_zero += 1
        n_zero += int(dead.log_psi == -np.inf)
        log_x, log_delta, log_weight = dead_log_contribution(
            iteration, len(live), dead.log_psi, n_zero=n_zero
        )
        previous_logz = (
            self.dead_points[-1]["logz_dead"] if self.dead_points else -np.inf
        )
        logz_dead = float(np.logaddexp(previous_logz, log_weight))
        live_psi = np.asarray([point.log_psi for point in live])
        logz_live = estimated_live_logz(log_x, live_psi)
        statistics = live_statistics(live)
        dead_row: dict[str, float] = {"iteration": iteration}
        dead_row.update(
            {
                f"theta_{name}": float(value)
                for name, value in zip(self.parameter_names, dead.theta)
            }
        )
        dead_row.update(
            log_likelihood=dead.log_likelihood,
            log_prior=dead.log_prior,
            log_q=dead.log_q,
            log_importance_ratio=dead.log_importance_ratio,
            log_psi=dead.log_psi,
            delta_log_target=dead.log_psi - statistics["live_logpsi_median"],
            log_x_previous=log_volume(iteration - 1, len(live), n_zero),
            log_x=log_x,
            log_delta_x=log_delta,
            log_evidence_contribution=log_weight,
            logz_dead=logz_dead,
            logz_live_estimate=logz_live,
            logz_total_estimate=float(np.logaddexp(logz_dead, logz_live)),
            remaining_dlogz=remaining_dlogz(logz_dead, logz_live),
            **statistics,
        )
        r = replacement
        replacement_row: dict[str, object] = {
            "iteration": iteration,
            "start_live_index": r.start_index,
        }
        for name, start, end in zip(self.parameter_names, r.start_theta, r.point.theta):
            replacement_row[f"start_theta_{name}"] = float(start)
            replacement_row[f"replacement_theta_{name}"] = float(end)
        # std involving -inf is undefined; preserve that fact without a warning.
        live_std = float(np.std(live_psi)) if np.all(np.isfinite(live_psi)) else np.nan
        replacement_row.update(
            n_proposed=r.n_proposed,
            n_prior_rejected=r.n_prior_rejected,
            n_constraint_passed=r.n_constraint_passed,
            n_mh_accepted=r.n_mh_accepted,
            constraint_pass_fraction=r.n_constraint_passed / r.n_proposed
            if r.n_proposed
            else 0.0,
            mh_acceptance_fraction=r.n_mh_accepted / r.n_constraint_passed
            if r.n_constraint_passed
            else 0.0,
            overall_acceptance_fraction=r.n_mh_accepted / r.n_proposed
            if r.n_proposed
            else 0.0,
            squared_displacement=r.squared_displacement,
            standardized_squared_displacement=r.standardized_squared_displacement,
            likelihood_calls=r.likelihood_calls,
            live_logpsi_min=float(np.min(live_psi)),
            live_logpsi_median=float(np.median(live_psi)),
            live_logpsi_max=float(np.max(live_psi)),
            live_logpsi_std=live_std,
        )
        self.dead_points.append(dead_row)
        self.replacements.append(replacement_row)
