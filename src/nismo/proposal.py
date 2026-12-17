"""A density interface and an analytic Gaussian for correctness tests."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class Proposal(Protocol):
    """A fixed, normalized density in the model's parameter order.

    sample returns (n, ndim); log_prob accepts (ndim,) or (n, ndim)
    and returns a scalar array or (n,), respectively. All randomness must
    come from the supplied Generator. The fit must stay fixed during a run.
    """

    @property
    def ndim(self) -> int: ...

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray: ...

    def log_prob(self, theta: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class GaussianProposal:
    """Normalized multivariate Gaussian, intended for analytic tests."""

    mean: np.ndarray
    covariance: np.ndarray
    _cholesky: np.ndarray = field(init=False, repr=False, compare=False)
    _whitener: np.ndarray = field(init=False, repr=False, compare=False)
    _log_normalizer: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        mean = np.array(self.mean, dtype=float, copy=True)
        covariance = np.array(self.covariance, dtype=float, copy=True)
        if mean.ndim != 1 or mean.size == 0 or not np.all(np.isfinite(mean)):
            raise ValueError("mean must be a finite, nonempty vector")
        if covariance.shape != (mean.size, mean.size):
            raise ValueError("covariance must have shape (ndim, ndim)")
        if not np.all(np.isfinite(covariance)) or not np.allclose(
            covariance, covariance.T, rtol=1e-12, atol=1e-14
        ):
            raise ValueError("covariance must be finite and symmetric")
        covariance = (covariance + covariance.T) / 2
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be positive definite") from exc
        mean.setflags(write=False)
        covariance.setflags(write=False)
        cholesky.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "_cholesky", cholesky)
        object.__setattr__(self, "_whitener", np.linalg.inv(cholesky))
        object.__setattr__(
            self,
            "_log_normalizer",
            -0.5 * mean.size * np.log(2 * np.pi) - np.log(cholesky.diagonal()).sum(),
        )

    @property
    def ndim(self) -> int:
        return self.mean.size

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        return self.mean + rng.standard_normal((n, self.ndim)) @ self._cholesky.T

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.ndim not in (1, 2) or theta.shape[-1] != self.ndim:
            raise ValueError("theta must have shape (ndim,) or (n, ndim)")
        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must be finite")
        with np.errstate(over="ignore"):
            whitened = (theta - self.mean) @ self._whitener.T
            return np.asarray(self._log_normalizer - 0.5 * np.sum(whitened**2, axis=-1))
