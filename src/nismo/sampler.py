"""The beta=1 fixed-live nested importance sampler."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import asdict, replace
from time import perf_counter
from typing import Optional, Union

import numpy as np

from .constrained import (
    ConstrainedSamplingError,
    draw_constrained_de,
    draw_constrained_mixture,
    draw_constrained_rejection,
)
from .de import AdaptiveDE, DESettings
from .diagnostics import Replacement, RunTrace
from .evaluate import EvaluatedPoint, Evaluator
from .importance import draw_importance, validate_importance
from .model import Model
from .moves import (
    AdaptiveMoveWeights,
    AdaptiveRWalk,
    MoveWeights,
    validate_stretch_scale,
)
from .pool import MorphPool
from .progress import RunProgress
from .proposal import Proposal
from .quadrature import _positive_integer
from .result import NISResult


class NestedImportanceSampler:
    """Nest over q with pseudo-likelihood L*pi/q; walks target constrained q.

    Only beta=1 is supported. The importance density stays fixed throughout
    the run. Validation draws and live draws are separate from fit data.
    An instance runs once; construct a new instance to reproduce a seed.
    de_n_steps counts all attempts; de_min_accepted is checked after the walk.
    None selects the dimension-based defaults for de_n_steps and de_gamma,
    and the configured default for de_min_accepted. de_jitter scales survivor standard deviations.
    de_adapt adjusts scale and length only between completed walks. Failed
    walks can recover via de_retries bounded restarts (default 3), each with a
    fresh live start, smaller gamma and a larger capped budget. This retry
    selection is heuristic; de_retries=0 enables fail-fast operation.

    morph_phase enables one pre-evaluated batch of morph_batch_size q draws,
    including nlive randomly selected initial live points. The remaining draws
    are consumed in random order, accepting the first above the current log_psi
    threshold. Exhaustion switches permanently to the configured local walks.
    No refills or Morph move-weight adaptation are performed.
    morph_likelihood_map optionally evaluates the Morph batch likelihoods. It
    takes an iterable of prior-valid points and must return their log likelihoods
    in input order, as the model would evaluate them. The parent evaluates the
    prior and q. Validation and post-pool walks use the scalar model callbacks.

    move_weights selects DE/stretch/rwalk per proposal in local walks.
    Omission retains DE-only behavior. walk_n_steps and
    walk_min_accepted are move-neutral aliases for the corresponding de_*
    arguments; specify only one spelling. The budget and minimum count all
    moves. stretch_scale > 1 sets the stretch range [1/a, a] (default 1.5).
    rwalk uses diagonal survivor spread and adapts its scale between walks.
    move_adapt optionally shifts weight between DE and rwalk using accepted
    standardized movement per proposal from completed walks.
    DE/stretch mixtures require nlive >= 4. Pure stretch needs a full-span partner bank
    excluding the start (nlive >= ndim + 3).
    DE adaptation uses DE acceptance for gamma and overall acceptance for
    walk length; stretch scale remains fixed, including on retries.
    """

    def __init__(
        self,
        *,
        model: Model,
        importance: Proposal,
        nlive: int = 500,
        seed: Optional[int] = None,
        beta: float = 1.0,
        de_n_steps: Optional[int] = None,
        de_min_accepted: Optional[int] = None,
        de_gamma: Optional[float] = None,
        de_jitter: float = 1e-6,
        de_adapt: bool = False,
        de_target_acceptance: float = 0.2,
        de_max_steps: Optional[int] = None,
        de_retries: int = 3,
        move_weights: Optional[Union[dict[str, float], MoveWeights]] = None,
        stretch_scale: float = 1.5,
        rwalk_scale: float = 1.0,
        rwalk_adapt: bool = True,
        rwalk_target_acceptance: float = 0.25,
        move_adapt: bool = False,
        morph_phase: bool = False,
        morph_batch_size: int = 1000,
        morph_likelihood_map: Optional[
            Callable[[Iterable[np.ndarray]], Iterable[float]]
        ] = None,
        walk_n_steps: Optional[int] = None,
        walk_min_accepted: Optional[int] = None,
    ) -> None:
        _positive_integer(nlive, "nlive")
        if nlive < 3:
            raise ValueError("constrained walks require nlive >= 3")
        self._move_weights = MoveWeights.resolve(move_weights)
        if not isinstance(move_adapt, bool):
            raise TypeError("move_adapt must be a bool")
        self._move_weight_controller = (
            AdaptiveMoveWeights(self._move_weights) if move_adapt else None
        )
        self._stretch_scale = validate_stretch_scale(stretch_scale)
        if not isinstance(rwalk_adapt, bool):
            raise TypeError("rwalk_adapt must be a bool")
        rwalk_controller = AdaptiveRWalk(rwalk_scale, rwalk_target_acceptance)
        self._rwalk = (
            rwalk_controller if self._move_weights.rwalk and rwalk_adapt else None
        )
        self._rwalk_scale = rwalk_controller.initial
        self._rwalk_target_acceptance = rwalk_controller.target_acceptance
        if not isinstance(morph_phase, bool):
            raise TypeError("morph_phase must be a bool")
        if isinstance(morph_batch_size, np.bool_):  # type: ignore[unreachable]  # Validate untyped callers.
            raise ValueError("morph_batch_size must be a positive integer")
        _positive_integer(morph_batch_size, "morph_batch_size")
        if morph_phase and morph_batch_size < nlive:
            raise ValueError(
                "morph_batch_size must be >= nlive when morph_phase is enabled"
            )
        if morph_likelihood_map is not None:
            if not callable(morph_likelihood_map):
                raise TypeError("morph_likelihood_map must be callable")
            if not morph_phase:
                raise ValueError("morph_likelihood_map requires morph_phase")
        self._morph_phase_enabled = morph_phase
        self._morph_batch_size = int(morph_batch_size)
        self._morph_likelihood_map = morph_likelihood_map
        self._morph_pool: Optional[MorphPool] = None
        self._morph_likelihood_calls = 0
        self._morph_switch_iteration: Optional[int] = None
        if self._move_weights.de and self._move_weights.stretch and nlive < 4:
            raise ValueError("DE/stretch requires nlive >= 4")
        if (
            self._move_weights.stretch
            and not self._move_weights.de
            and not self._move_weights.rwalk
            and nlive < model.ndim + 3
        ):
            raise ValueError("stretch-only requires nlive >= ndim + 3")
        if walk_n_steps is not None:
            if de_n_steps is not None:
                raise ValueError("specify only one of walk_n_steps and de_n_steps")
            de_n_steps = walk_n_steps
        if walk_min_accepted is not None:
            if de_min_accepted is not None:
                raise ValueError(
                    "specify only one of walk_min_accepted and de_min_accepted"
                )
            de_min_accepted = walk_min_accepted
        self._move_history: list[dict] = []
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None")
        names = getattr(importance, "parameter_names", model.parameter_names)
        if tuple(names) != model.parameter_names:
            raise ValueError("importance parameter names/order must match the model")
        self._de_requested = DESettings(
            n_steps=de_n_steps,
            min_accepted=de_min_accepted,
            gamma=de_gamma,
            jitter=de_jitter,
        )
        if not isinstance(de_adapt, bool):
            raise TypeError("de_adapt must be a bool")
        self._de = self._de_requested.resolve(model.ndim)
        assert self._de.n_steps is not None and self._de.min_accepted is not None
        assert self._de.gamma is not None
        controller = AdaptiveDE(
            self._de,
            target_acceptance=de_target_acceptance,
            max_steps=10 * self._de.n_steps if de_max_steps is None else de_max_steps,
            target_moves=max(20, 2 * model.ndim, self._de.min_accepted),
        )
        if (
            isinstance(de_retries, bool)
            or not isinstance(de_retries, (int, np.integer))
            or de_retries < 0
        ):
            raise ValueError("de_retries must be a nonnegative integer")
        self._de_retries = int(de_retries)
        self._de_max_steps = controller.max_steps
        self._de_recovery_history: list[dict] = []
        self._de_controller = controller if de_adapt else None
        self._de_adaptation_metadata = dict(
            enabled=de_adapt,
            target_acceptance=controller.target_acceptance,
            extend_until_min_accepted=False,
            stopping_rule="fixed_length",
            max_steps=controller.max_steps,
            target_moves=controller.target_moves,
            gamma_bounds=[0.05 * self._de.gamma, 2 * self._de.gamma],
        )
        self.evaluate = Evaluator(model, importance, beta=beta)
        self.model = model
        self.importance = importance
        self.nlive = int(nlive)
        self.seed = None if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        self._started = False

    def _evaluate_draws(self, samples, *, progress, batch):
        total = len(samples)
        progress.update_initialization(evaluated=0, total=total, batch=batch)
        evaluations = (
            self.evaluate.evaluate_batch(samples, self._morph_likelihood_map)
            if batch == "morph" and self._morph_likelihood_map is not None
            else map(self.evaluate, samples)
        )
        points = []
        for point in evaluations:
            points.append(point)
            progress.update_initialization(
                evaluated=len(points), total=total, batch=batch
            )
        return points

    def _replace_zero(self, discarded):
        """Independent rejection clears the initial zero-density plateau."""
        prior_before = self.evaluate.n_prior_calls
        rejected_before = self.evaluate.n_prior_rejected
        likelihood_before = self.evaluate.n_likelihood_calls
        point = draw_constrained_rejection(
            threshold=-np.inf, evaluate=self.evaluate, rng=self.rng
        )
        return Replacement(
            point=point,
            start_index=-1,
            start_theta=discarded.theta,
            n_proposed=self.evaluate.n_prior_calls - prior_before,
            n_prior_rejected=self.evaluate.n_prior_rejected - rejected_before,
            n_constraint_passed=1,
            n_mh_accepted=0,
            squared_displacement=float(np.sum((point.theta - discarded.theta) ** 2)),
            standardized_squared_displacement=0.0,
            likelihood_calls=self.evaluate.n_likelihood_calls - likelihood_before,
        )

    def _draw_replacement(self, live, worst, iteration):
        """Use cached rejection proposals before local walks, including at zero."""
        discarded = live[worst]
        pool = self._morph_pool
        consumed = prior_rejected = 0
        point = None
        if pool is not None and self._morph_switch_iteration is None:
            before, prior_before = pool.consumed, pool.prior_rejected
            point = pool.draw(discarded.log_psi)
            consumed = pool.consumed - before
            prior_rejected = pool.prior_rejected - prior_before
            if point is None:
                self._morph_switch_iteration = iteration
        if point is not None:
            source = "morph_phase"
            replacement = Replacement(
                point=point,
                start_index=-1,
                start_theta=discarded.theta,
                n_proposed=consumed,
                n_prior_rejected=prior_rejected,
                n_constraint_passed=1,
                n_mh_accepted=0,
                squared_displacement=float(
                    np.sum((point.theta - discarded.theta) ** 2)
                ),
                standardized_squared_displacement=0.0,
                likelihood_calls=0,
            )
        else:
            source = "zero_rejection" if discarded.log_psi == -np.inf else "walk"
            try:
                replacement = (
                    self._replace_zero(discarded)
                    if source == "zero_rejection"
                    else self._draw_de(live, worst, iteration)
                )
            except ConstrainedSamplingError as error:
                if consumed and error.replacement is not None:
                    error.replacement = replace(
                        error.replacement,
                        n_proposed=error.replacement.n_proposed + consumed,
                        n_prior_rejected=(
                            error.replacement.n_prior_rejected + prior_rejected
                        ),
                    )
                raise
            # Include unsuccessful cached proposals consumed before the fallback.
            replacement = replace(
                replacement,
                n_proposed=replacement.n_proposed + consumed,
                n_prior_rejected=replacement.n_prior_rejected + prior_rejected,
            )
        if source != "zero_rejection" or self._morph_phase_enabled:
            self._move_history.append(
                dict(
                    iteration=iteration,
                    source=source,
                    morph_proposed=consumed,
                    morph_accepted=int(point is not None),
                    moves=replacement.move_stats,
                )
            )
        return replacement

    def _morph_metadata(self):
        pool = self._morph_pool
        return dict(
            enabled=self._morph_phase_enabled,
            batch_size=self._morph_batch_size,
            selection="first_passing_random_order",
            generated=pool.generated if pool is not None else 0,
            initial_live=self.nlive if pool is not None else 0,
            consumed=pool.consumed if pool is not None else 0,
            accepted=pool.accepted if pool is not None else 0,
            rejected=pool.consumed - pool.accepted if pool is not None else 0,
            prior_rejected=pool.prior_rejected if pool is not None else 0,
            unused=pool.unused if pool is not None else 0,
            likelihood_calls=int(self._morph_likelihood_calls),
            switch_iteration=self._morph_switch_iteration,
        )

    def _draw_de(self, live, worst, iteration):
        """Bounded recovery with full fixed-length walks and fresh live starts.

        Selecting a successful retry can bias endpoints. Record this policy and
        each attempt explicitly; de_retries=0 restores fail-fast behavior.
        """
        settings = (
            self._de_controller.current if self._de_controller is not None else self._de
        )
        attempts = []
        used_starts = set()
        start_index = None
        weights = (
            self._move_weight_controller.current
            if self._move_weight_controller is not None
            else self._move_weights
        )
        kernel = draw_constrained_de
        move_arguments = {}
        label = "DE"
        rwalk_scale = (
            self._rwalk.current if self._rwalk is not None else self._rwalk_scale
        )
        if weights.stretch or weights.rwalk:
            kernel = draw_constrained_mixture
            label = "/".join(
                "DE" if name == "de" else name for name in weights.probabilities
            )
            move_arguments = dict(
                move_weights=weights,
                stretch_scale=self._stretch_scale,
                rwalk_scale=rwalk_scale,
            )
        for attempt in range(self._de_retries + 1):
            failure = None
            try:
                outcome = kernel(
                    live=live,
                    worst=worst,
                    threshold=live[worst].log_psi,
                    evaluate=self.evaluate,
                    rng=self.rng,
                    de=settings,
                    start_index=start_index,
                    **move_arguments,
                )
            except ConstrainedSamplingError as error:
                # Structural/invalid-survivor errors cannot be fixed by retries.
                if error.replacement is None:
                    raise
                failure = error
                outcome = error.replacement
            attempts.append(outcome)
            used_starts.add(outcome.start_index)
            self._de_recovery_history.append(
                dict(
                    iteration=iteration,
                    attempt=attempt + 1,
                    start_index=outcome.start_index,
                    n_steps=settings.n_steps,
                    gamma=settings.gamma,
                    min_accepted=settings.min_accepted,
                    weights=weights.probabilities,
                    next_weights=weights.probabilities,
                    **({"rwalk_scale": rwalk_scale} if weights.rwalk else {}),
                    n_mh_accepted=outcome.n_mh_accepted,
                    n_constraint_passed=outcome.n_constraint_passed,
                    likelihood_calls=outcome.likelihood_calls,
                    n_prior_rejected=outcome.n_prior_rejected,
                    succeeded=failure is None,
                    **(
                        {"move_stats": outcome.move_stats}
                        if weights.stretch or weights.rwalk
                        else {}
                    ),
                )
            )
            if failure is None:
                if self._rwalk is not None:
                    self._rwalk.current = rwalk_scale
                    self._rwalk.update(
                        outcome.move_stats.get("rwalk", {}), iteration=iteration
                    )
                if self._de_controller is not None:
                    # Tune from the actual successful walk, not pooled attempts.
                    self._de_controller.current = settings
                    adaptation_arguments = {}
                    if weights.stretch or weights.rwalk:
                        adaptation_arguments["de_counts"] = outcome.move_stats.get(
                            "de", {}
                        )
                    self._de_controller.update(
                        outcome, iteration=iteration, **adaptation_arguments
                    )
                if self._move_weight_controller is not None:
                    self._move_weight_controller.update(
                        outcome.move_stats, iteration=iteration
                    )
                    self._de_recovery_history[-1]["next_weights"] = (
                        self._move_weight_controller.current.probabilities
                    )
                break
            if attempt == self._de_retries:
                aggregate = self._combine_attempts(attempts)
                raise ConstrainedSamplingError(
                    f"{label} recovery exhausted after {len(attempts)} attempts "
                    f"({aggregate.n_proposed} total proposals). Last attempt: {failure}",
                    replacement=aggregate,
                ) from failure
            choices = [
                i for i in range(len(live)) if i != worst and i not in used_starts
            ]
            if not choices:
                choices = [
                    i
                    for i in range(len(live))
                    if i != worst and i != outcome.start_index
                ]
            start_index = int(self.rng.choice(choices))
            assert self._de.gamma is not None
            assert settings.gamma is not None and settings.n_steps is not None
            settings = replace(
                settings,
                gamma=(
                    max(0.05 * self._de.gamma, 0.5 * settings.gamma)
                    if weights.de
                    else settings.gamma
                ),
                n_steps=min(self._de_max_steps, 2 * settings.n_steps),
            )
            if self._rwalk is not None:
                rwalk_scale = max(0.05 * self._rwalk_scale, 0.5 * rwalk_scale)
                move_arguments["rwalk_scale"] = rwalk_scale
        combined = self._combine_attempts(attempts)
        return combined

    @staticmethod
    def _combine_attempts(attempts):
        """Trace total work; endpoint and displacement describe the last walk."""
        move_stats: dict[str, dict[str, float]] = {}
        for attempt in attempts:
            for name, counts in attempt.move_stats.items():
                totals = move_stats.setdefault(name, {})
                for key, value in counts.items():
                    totals[key] = totals.get(key, 0) + value
        return replace(
            attempts[-1],
            move_stats=move_stats,
            **{
                field: sum(getattr(attempt, field) for attempt in attempts)
                for field in (
                    "n_proposed",
                    "n_prior_rejected",
                    "n_constraint_passed",
                    "n_mh_accepted",
                    "likelihood_calls",
                )
            },
        )

    def run(
        self,
        *,
        dlogz: float = 0.1,
        max_iterations: int = 100_000,
        print_progress: bool = True,
    ) -> NISResult:
        """Run until remaining_dlogz < dlogz, a flat live set, or the safety limit.

        A numerically flat finite live set uses the remaining-live quadrature
        directly (the exact-posterior limit needs no constrained transition).
        This assumes a continuous pseudo-likelihood or a globally constant
        remaining integrand. The initial zero-density plateau is handled explicitly;
        other discrete/partial plateaus are unsupported;
        ties at the minimum otherwise fail explicitly rather than biasing DE.

        Initialization reports completed samples out of each batch total.
        The update line then displays total logZ, remaining_logZ, H relative to q,
        and the remaining dlogZ stopping estimate from cached point values.
        Set print_progress=False for silent operation.
        """
        scalar = np.isscalar(dlogz)
        if not scalar:
            raise ValueError("dlogz must be finite and positive")
        if not np.isfinite(dlogz) or dlogz <= 0:
            raise ValueError("dlogz must be finite and positive")
        _positive_integer(max_iterations, "max_iterations")
        if self._started:
            raise RuntimeError("sampler instances can only run once")
        if not isinstance(print_progress, bool):
            raise ValueError("print_progress must be a bool")
        self._started = True
        with RunProgress(print_progress) as progress:
            return self._run(
                dlogz=dlogz, max_iterations=max_iterations, progress=progress
            )

    def _run(self, *, dlogz, max_iterations, progress):
        started = perf_counter()
        validation, validation_diagnostics = validate_importance(
            self.importance, self.rng
        )
        validation_points = self._evaluate_draws(
            validation, progress=progress, batch="validation"
        )
        initial_points = self._evaluate_draws(
            draw_importance(
                self.importance,
                self._morph_batch_size if self._morph_phase_enabled else self.nlive,
                self.rng,
            ),
            progress=progress,
            batch="morph" if self._morph_phase_enabled else "live",
        )
        if self._morph_phase_enabled:
            self._morph_pool = MorphPool(initial_points, self.nlive, self.rng)
            self._morph_likelihood_calls = sum(
                point.log_prior != -np.inf for point in initial_points
            )
            live = list(self._morph_pool.live)
        else:
            live = initial_points
        initial_logq = np.asarray(
            self.importance.log_prob(np.stack([point.theta for point in live]))
        )
        support_leaks = sum(
            point.log_prior == -np.inf
            for point in [*validation_points, *initial_points]
        )
        initial_logpsi = np.array([point.log_psi for point in live])
        trace = RunTrace(self.model.parameter_names)
        dead: list[EvaluatedPoint] = []
        reason = "max_iterations"
        progress.update(
            dead=dead, live=live, ncall=self.evaluate.n_likelihood_calls, dlogz=dlogz
        )
        for _ in range(max_iterations):
            logpsi = np.array([point.log_psi for point in live])
            if np.all(np.isneginf(logpsi)):
                raise ValueError(
                    "all live pseudo-likelihoods are zero; no posterior mass"
                )
            if np.all(np.isfinite(logpsi)):
                tolerance = (
                    32 * np.finfo(float).eps * max(1.0, float(np.max(abs(logpsi))))
                )
                if np.ptp(logpsi) <= tolerance:
                    reason = "flat_log_psi"
                    break
            worst = int(np.argmin(logpsi))
            discarded = live[worst]
            if (
                np.isfinite(discarded.log_psi)
                and np.count_nonzero(logpsi == discarded.log_psi) > 1
            ):
                raise ConstrainedSamplingError(
                    "every survivor must be finite and strictly above threshold"
                )
            replacement = self._draw_replacement(live, worst, len(dead) + 1)
            if (
                not np.isfinite(replacement.point.log_q)
                or not np.isfinite(replacement.point.log_psi)
                or replacement.point.log_psi <= discarded.log_psi
            ):
                raise ConstrainedSamplingError(
                    "replacement violates strict log_psi constraint"
                )
            live[worst] = replacement.point
            dead.append(discarded)
            # Trace uses the shared deterministic volume/quadrature routines.
            # Record only complete iterations, after restoring exactly nlive.
            trace.record(dead=discarded, replacement=replacement, live=live)
            progress.update(
                dead=dead,
                live=live,
                ncall=self.evaluate.n_likelihood_calls,
                dlogz=dlogz,
            )
            if trace.dead_points[-1]["remaining_dlogz"] < dlogz:
                reason = "dlogz"
                break

        metadata = deepcopy(getattr(self.importance, "metadata", {}))
        metadata.setdefault("importance_type", type(self.importance).__name__)
        metadata.setdefault("coordinate_system", "model (identity)")
        metadata.setdefault("morph_version", None)
        metadata.setdefault("morph_configuration", None)
        metadata.setdefault("n_training_samples", 0)
        metadata.update(beta=1.0, parameter_names=list(self.model.parameter_names))
        fit_diagnostics = deepcopy(getattr(self.importance, "diagnostics", {}))
        training = fit_diagnostics.get("log_q_training", {})
        diagnostics = {
            "fit": fit_diagnostics,
            "pre_run": validation_diagnostics,
            "training_logq_mean": training.get("mean"),
            "training_logq_std": training.get("std"),
            "initial_live_logq_mean": float(np.mean(initial_logq)),
            "initial_live_logq_std": float(np.std(initial_logq)),
            "initial_live_logpsi_std": (
                float(np.std(initial_logpsi))
                if np.all(np.isfinite(initial_logpsi))
                else None
            ),
            "final_live_logpsi_std": (
                float(np.std([point.log_psi for point in live]))
                if all(np.isfinite(point.log_psi) for point in live)
                else None
            ),
            "n_support_leaks": int(support_leaks),
        }
        result = NISResult.from_points(
            parameter_names=self.model.parameter_names,
            dead=dead,
            final_live=live,
            trace=trace,
            seed=self.seed,
            dlogz=float(dlogz),
            n_likelihood_calls=self.evaluate.n_likelihood_calls,
            n_prior_calls=self.evaluate.n_prior_calls,
            n_prior_rejected=self.evaluate.n_prior_rejected,
            runtime_seconds=perf_counter() - started,
            termination_reason=reason,
            morph_description=metadata["importance_type"],
            morph_version=metadata["morph_version"],
            importance=metadata,
            importance_diagnostics=diagnostics,
            de_settings={
                "requested": asdict(self._de_requested),
                "resolved": asdict(self._de),
                "adaptation": self._de_adaptation_metadata,
                "recovery": {
                    "max_retries": self._de_retries,
                    "max_steps_per_attempt": self._de_max_steps,
                    "policy": (
                        "fail_fast"
                        if not self._de_retries
                        else "restart_smaller_scale"
                        if (self._move_weights.de or self._rwalk is not None)
                        else "restart_longer_walk"
                    ),
                    "attempts": self._de_recovery_history,
                },
                "history": (
                    self._de_controller.history
                    if self._de_controller is not None
                    else []
                ),
            },
            move_settings={
                "requested_weights": asdict(self._move_weights),
                "weights": self._move_weights.probabilities,
                "final_weights": (
                    self._move_weight_controller.current.probabilities
                    if self._move_weight_controller is not None
                    else self._move_weights.probabilities
                ),
                "move_adapt": self._move_weight_controller is not None,
                "weight_history": (
                    self._move_weight_controller.history
                    if self._move_weight_controller is not None
                    else []
                ),
                "weight_adaptation_metric": "capped_standardized_jump_per_proposal",
                "stretch_scale": self._stretch_scale,
                "rwalk_scale": self._rwalk_scale,
                "rwalk_adapt": self._rwalk is not None,
                "rwalk_target_acceptance": self._rwalk_target_acceptance,
                "final_rwalk_scale": (
                    self._rwalk.current
                    if self._rwalk is not None
                    else self._rwalk_scale
                ),
                "rwalk_history": self._rwalk.history if self._rwalk is not None else [],
                "displacement_metric": (
                    "diagonal" if self._move_weights.rwalk else "full_covariance"
                ),
                "selection": "per_proposal",
                "history": self._move_history,
                "morph_phase": self._morph_metadata(),
            },
            max_iterations=int(max_iterations),
        )
        progress.update(
            dead=dead,
            live=live,
            ncall=self.evaluate.n_likelihood_calls,
            dlogz=dlogz,
            status=reason,
        )
        return result
