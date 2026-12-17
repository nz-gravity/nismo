"""Validated, immutable configuration for fixed-length DE walks."""

from dataclasses import dataclass, replace
from numbers import Real
from typing import Optional

import numpy as np

from .quadrature import _positive_integer


@dataclass(frozen=True)
class DESettings:
    """DE controls; None selects the default for each parameter.

    n_steps counts all proposals, including rejected ones. min_accepted is
    checked only after the full walk and must be at least one.
    jitter multiplies each survivor-coordinate standard deviation. Numerical
    floors still apply when jitter is zero. gamma is the absolute DE scale.
    """

    n_steps: Optional[int] = None
    min_accepted: Optional[int] = None
    gamma: Optional[float] = None
    jitter: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_steps is not None:
            _positive_integer(self.n_steps, "n_steps")
            object.__setattr__(self, "n_steps", int(self.n_steps))
        if self.min_accepted is not None:
            value = self.min_accepted
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError("min_accepted must be a positive integer")
            object.__setattr__(self, "min_accepted", int(value))
        for name in ("gamma", "jitter"):
            value = getattr(self, name)
            if name == "gamma" and value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
                or value < 0
                or (name == "gamma" and value == 0)
            ):
                qualifier = "positive" if name == "gamma" else "nonnegative"
                raise ValueError(f"{name} must be a finite {qualifier} scalar")
            object.__setattr__(self, name, float(value))
        if (
            self.n_steps is not None
            and self.min_accepted is not None
            and self.min_accepted > self.n_steps
        ):
            raise ValueError("min_accepted must not exceed n_steps")

    def resolve(self, ndim: int) -> "DESettings":
        """Resolve each default independently and validate the effective settings."""
        _positive_integer(ndim, "ndim")
        baseline = max(60, 2 * ndim)
        return replace(
            self,
            n_steps=5 * baseline if self.n_steps is None else self.n_steps,
            min_accepted=5 if self.min_accepted is None else self.min_accepted,
            gamma=2.38 / np.sqrt(2 * ndim) if self.gamma is None else self.gamma,
        )


class AdaptiveDE:
    """Heuristic between-walk tuning; each walk has a fixed length and scale.

    Scale stays within [0.05, 2] times the initial gamma. Length stays between
    the initial budget and max_steps. Acceptance uses all proposal attempts.
    These controls do not certify mixing or exact independent replacements.
    """

    def __init__(self, initial, *, target_acceptance, max_steps, target_moves):
        if (
            isinstance(target_acceptance, (bool, np.bool_))
            or not isinstance(target_acceptance, Real)
            or not np.isfinite(float(target_acceptance))
            or not 0 < float(target_acceptance) < 1
        ):
            raise ValueError("de_target_acceptance must lie strictly between 0 and 1")
        _positive_integer(max_steps, "de_max_steps")
        if max_steps < initial.n_steps:
            raise ValueError("de_max_steps must be at least de_n_steps")
        self.initial = initial
        self.current = initial
        self.target_acceptance = float(target_acceptance)
        self.max_steps = int(max_steps)
        self.target_moves = target_moves
        self.smoothed_acceptance = None
        self.smoothed_de_acceptance = None
        self.history = []

    def update(self, replacement, *, iteration, de_counts=None):
        # Called only after a successful, completed DE replacement. Settings
        # selected here apply to the next walk, never to the observed endpoint.
        rate = replacement.n_mh_accepted / replacement.n_proposed
        self.smoothed_acceptance = (
            rate
            if self.smoothed_acceptance is None
            else 0.8 * self.smoothed_acceptance + 0.2 * rate
        )
        smoothed = self.smoothed_acceptance
        # Mixtures tune gamma using only DE proposals. An observation with no
        # DE proposals provides no new scale information, so leave gamma fixed.
        scale_acceptance = smoothed
        de_rate = None
        if de_counts is not None:
            scale_acceptance = None
            if de_counts.get("n_proposed", 0):
                de_rate = de_counts["n_mh_accepted"] / de_counts["n_proposed"]
                self.smoothed_de_acceptance = (
                    de_rate
                    if self.smoothed_de_acceptance is None
                    else 0.8 * self.smoothed_de_acceptance + 0.2 * de_rate
                )
                scale_acceptance = self.smoothed_de_acceptance
        factor = (
            1.0
            if scale_acceptance is None
            else np.exp(
                np.clip(
                    0.5 * (scale_acceptance / self.target_acceptance - 1), -0.25, 0.25
                )
            )
        )
        gamma = float(
            np.clip(
                self.current.gamma * factor,
                0.05 * self.initial.gamma,
                2 * self.initial.gamma,
            )
        )
        desired = 1.5 * self.target_moves / max(smoothed, 1e-6)
        # Limit length changes to 25 percent per completed walk.
        steps = int(
            np.ceil(
                np.clip(
                    desired, 0.8 * replacement.n_proposed, 1.25 * replacement.n_proposed
                )
            )
        )
        steps = int(np.clip(steps, self.initial.n_steps, self.max_steps))
        self.history.append(
            dict(
                iteration=int(iteration),
                n_steps=replacement.n_proposed,
                planned_n_steps=self.current.n_steps,
                gamma=self.current.gamma,
                min_accepted=self.current.min_accepted,
                acceptance=rate,
                smoothed_acceptance=smoothed,
                constraint_pass_fraction=(
                    replacement.n_constraint_passed / replacement.n_proposed
                ),
                standardized_squared_displacement=replacement.standardized_squared_displacement,
                next_n_steps=steps,
                next_gamma=gamma,
                **(
                    {
                        "de_acceptance": de_rate,
                        "smoothed_de_acceptance": self.smoothed_de_acceptance,
                    }
                    if de_counts is not None
                    else {}
                ),
            )
        )
        self.current = replace(self.current, n_steps=steps, gamma=gamma)
