"""Weighted local moves and their fixed-within-walk controls."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class MoveWeights:
    """Relative weights; zero disables a move and omission selects DE only."""

    de: float = 1.0
    stretch: float = 0.0
    rwalk: float = 0.0

    def __post_init__(self):
        for name in ("de", "stretch", "rwalk"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} weight must be finite and nonnegative")
            object.__setattr__(self, name, float(value))
        if not (self.de or self.stretch or self.rwalk):
            raise ValueError("at least one move weight must be positive")

    @classmethod
    def resolve(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("move_weights must be a mapping, MoveWeights, or None")
        if set(value) - {"de", "stretch", "rwalk"}:
            raise ValueError("move_weights supports only 'de', 'stretch', and 'rwalk'")
        return cls(
            **{name: value.get(name, 0.0) for name in ("de", "stretch", "rwalk")}
        )

    @property
    def probabilities(self):
        # Scale first to avoid overflow when large finite weights are supplied.
        maximum = max(self.de, self.stretch, self.rwalk)
        values = {
            name: getattr(self, name) / maximum
            for name in ("de", "stretch", "rwalk")
            if getattr(self, name) > 0
        }
        total = sum(values.values())
        return {name: value / total for name, value in values.items()}


def validate_stretch_scale(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
        or value <= 1
    ):
        raise ValueError("stretch_scale must be finite and greater than one")
    return float(value)


def validate_rwalk_scale(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError("rwalk_scale must be finite and positive")
    return float(value)


def select_move(names, probabilities, rng):
    """Pure configurations consume no selection draw, preserving DE replay."""
    if len(names) == 1:
        return names[0]
    return names[int(rng.choice(len(names), p=probabilities))]


def propose_stretch(current, bank, scale, rng):
    """Return a Goodman--Weare proposal and its log Hastings correction."""
    partner = bank[int(rng.integers(len(bank)))]
    # sqrt(z) is uniform on [1/sqrt(a), sqrt(a)]. This avoids squaring a.
    root = np.sqrt(scale)
    z = (1 / root + (root - 1 / root) * float(rng.random())) ** 2
    return partner + z * (current - partner), (len(current) - 1) * np.log(z)


def propose_rwalk(current, step_scale, rng):
    """Diagonal Gaussian step; a frozen scale makes the proposal symmetric."""
    return current + step_scale * rng.standard_normal(len(current))


class AdaptiveRWalk:
    """Tune only from completed walks, leaving each walk's proposal fixed."""

    def __init__(self, initial, target_acceptance=0.33):
        self.initial = self.current = validate_rwalk_scale(initial)
        if (
            isinstance(target_acceptance, (bool, np.bool_))
            or not isinstance(target_acceptance, Real)
            or not np.isfinite(float(target_acceptance))
            or not 0 < float(target_acceptance) < 1
        ):
            raise ValueError(
                "rwalk_target_acceptance must lie strictly between 0 and 1"
            )
        self.target_acceptance = float(target_acceptance)
        self.smoothed_acceptance = None
        self.history: list[dict] = []

    def update(self, counts, *, iteration):
        proposed = counts.get("n_proposed", 0)
        if not proposed:
            return
        rate = counts["n_mh_accepted"] / proposed
        self.smoothed_acceptance = (
            rate
            if self.smoothed_acceptance is None
            else 0.8 * self.smoothed_acceptance + 0.2 * rate
        )
        factor = np.exp(
            np.clip(
                0.5 * (self.smoothed_acceptance / self.target_acceptance - 1),
                -0.25,
                0.25,
            )
        )
        next_scale = float(
            np.clip(self.current * factor, 0.05 * self.initial, 20 * self.initial)
        )
        self.history.append(
            dict(
                iteration=int(iteration),
                n_proposed=int(proposed),
                n_mh_accepted=int(counts["n_mh_accepted"]),
                acceptance=rate,
                smoothed_acceptance=self.smoothed_acceptance,
                scale=self.current,
                next_scale=next_scale,
            )
        )
        self.current = next_scale


class AdaptiveMoveWeights:
    """Shift DE/rwalk probability toward measured movement between walks."""

    def __init__(self, initial: MoveWeights):
        if not initial.de or not initial.rwalk:
            raise ValueError("move_adapt requires positive DE and rwalk weights")
        self.current = initial
        probabilities = initial.probabilities
        self.stretch = probabilities.get("stretch", 0.0)
        local_mass = probabilities["de"] + probabilities["rwalk"]
        if local_mass <= 0:
            raise ValueError("DE and rwalk must have positive selection probability")
        share = probabilities["rwalk"] / local_mass
        self.min_rwalk_share = min(0.05, share)
        self.max_rwalk_share = max(0.9, share)
        self.smoothed: dict[str, Optional[float]] = {"de": None, "rwalk": None}
        self.history: list[dict] = []

    def update(self, moves, *, iteration):
        if any(
            moves.get(name, {}).get("n_proposed", 0) == 0 for name in ("de", "rwalk")
        ):
            return
        scores = {}
        for name in ("de", "rwalk"):
            counts = moves[name]
            score = counts["sum_standardized_squared_jump"] / counts["n_proposed"]
            previous = self.smoothed[name]
            self.smoothed[name] = (
                score if previous is None else 0.8 * previous + 0.2 * score
            )
            scores[name] = score

        probabilities = self.current.probabilities
        local_mass = probabilities["de"] + probabilities["rwalk"]
        share = probabilities["rwalk"] / local_mass
        de_score, rwalk_score = self.smoothed["de"], self.smoothed["rwalk"]
        assert de_score is not None and rwalk_score is not None
        next_share = share
        if rwalk_score > 1.25 * de_score:
            next_share = min(self.max_rwalk_share, share + 0.1)
        elif de_score > 1.25 * rwalk_score:
            next_share = max(self.min_rwalk_share, share - 0.1)
        self.current = MoveWeights(
            de=local_mass * (1 - next_share),
            stretch=self.stretch,
            rwalk=local_mass * next_share,
        )
        self.history.append(
            dict(
                iteration=int(iteration),
                scores=scores,
                smoothed_scores=dict(self.smoothed),
                weights=probabilities,
                next_weights=self.current.probabilities,
            )
        )
