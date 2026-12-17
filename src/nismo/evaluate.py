"""One evaluation path, with prior-first short circuiting and call counts."""

from dataclasses import dataclass, field

import numpy as np

from .model import Model
from .proposal import Proposal


class EvaluationError(ValueError):
    """A model or proposal returned an unusable value."""


@dataclass(frozen=True)
class EvaluatedPoint:
    theta: np.ndarray
    log_likelihood: float
    log_prior: float
    log_q: float
    log_psi: float
    log_importance_ratio: float = field(init=False)

    def __post_init__(self) -> None:
        theta = np.array(self.theta, dtype=float, copy=True)
        if theta.ndim != 1 or not theta.size or not np.all(np.isfinite(theta)):
            raise ValueError("theta must be a finite, nonempty vector")
        theta.setflags(write=False)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "log_importance_ratio", self.log_prior - self.log_q)


def _log_scalar(value: object, name: str, *, allow_minus_inf: bool) -> float:
    array = np.asarray(value)
    if array.shape != () or np.iscomplexobj(array):
        raise EvaluationError(
            f"{name} must return one real scalar; got shape {array.shape}"
        )
    try:
        result = float(array)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"{name} must return one real scalar") from exc
    if not np.isfinite(result) and not (allow_minus_inf and result == -np.inf):
        raise EvaluationError(
            f"{name} returned {result}; expected a finite log density"
        )
    return result


class Evaluator:
    """Evaluate one vector; NaN/+inf are errors, zero target density is valid.

    Outside the prior, log_likelihood and log_q are NaN (not evaluated),
    while log_psi is -inf. A nonfinite q inside the prior is an error:
    the importance density must cover the target wherever it is evaluated.
    """

    def __init__(self, model: Model, proposal: Proposal, *, beta: float = 1) -> None:
        if beta != 1:
            raise NotImplementedError("Only beta = 1 is implemented")
        if model.ndim != proposal.ndim:
            raise ValueError("model and proposal dimensions must match")
        self.model = model
        self.proposal = proposal
        self.n_prior_calls = 0
        self.n_likelihood_calls = 0
        self.n_prior_rejected = 0

    def _prepare(self, theta: np.ndarray) -> tuple[np.ndarray, float, float]:
        theta = np.array(theta, dtype=float, copy=True)
        if theta.shape != (self.model.ndim,) or not np.all(np.isfinite(theta)):
            raise EvaluationError(
                f"theta must be finite with shape ({self.model.ndim},)"
            )
        theta.setflags(write=False)
        self.n_prior_calls += 1
        log_prior = _log_scalar(
            self.model.log_prior(theta), "log_prior", allow_minus_inf=True
        )
        if log_prior == -np.inf:
            self.n_prior_rejected += 1
            return theta, log_prior, np.nan
        log_q = _log_scalar(
            self.proposal.log_prob(theta), "log_q", allow_minus_inf=False
        )
        return theta, log_prior, log_q

    @staticmethod
    def _finish(theta, log_prior, log_q, likelihood) -> EvaluatedPoint:
        log_likelihood = _log_scalar(likelihood, "log_likelihood", allow_minus_inf=True)
        log_importance_ratio = log_prior - log_q
        if not np.isfinite(log_importance_ratio):
            raise EvaluationError(
                "log_importance_ratio overflowed from finite densities"
            )
        log_psi = log_likelihood + log_importance_ratio
        if log_likelihood != -np.inf and not np.isfinite(log_psi):
            raise EvaluationError("log_psi overflowed from finite log densities")
        return EvaluatedPoint(theta, log_likelihood, log_prior, log_q, log_psi)

    def __call__(self, theta: np.ndarray) -> EvaluatedPoint:
        theta, log_prior, log_q = self._prepare(theta)
        if log_prior == -np.inf:
            return EvaluatedPoint(theta, np.nan, log_prior, log_q, -np.inf)
        self.n_likelihood_calls += 1
        return self._finish(theta, log_prior, log_q, self.model.log_likelihood(theta))

    def evaluate_batch(self, samples, map_likelihood):
        """Evaluate prior-valid likelihoods with an ordered map and restore all rows."""
        prepared = [self._prepare(theta) for theta in samples]
        valid = (theta for theta, log_prior, _ in prepared if log_prior != -np.inf)
        likelihoods = iter(map_likelihood(valid))
        missing = object()
        try:
            for theta, log_prior, log_q in prepared:
                if log_prior == -np.inf:
                    yield EvaluatedPoint(theta, np.nan, log_prior, log_q, -np.inf)
                    continue
                likelihood = next(likelihoods, missing)
                if likelihood is missing:
                    raise EvaluationError(
                        "Morph likelihood map returned too few values"
                    )
                self.n_likelihood_calls += 1
                yield self._finish(theta, log_prior, log_q, likelihood)
            if next(likelihoods, missing) is not missing:
                raise EvaluationError("Morph likelihood map returned too many values")
        finally:
            close = getattr(likelihoods, "close", None)
            if close is not None:
                close()
