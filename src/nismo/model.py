"""The entire model interface: two scalar log-density callbacks."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    parameter_names: tuple[str, ...]
    log_likelihood: Callable[[np.ndarray], float]
    log_prior: Callable[[np.ndarray], float]

    def __post_init__(self) -> None:
        names = tuple(self.parameter_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("parameter_names must contain nonempty strings")
        if len(set(names)) != len(names):
            raise ValueError("parameter_names must be unique")
        if not callable(self.log_likelihood) or not callable(self.log_prior):
            raise TypeError("log_likelihood and log_prior must be callable")
        object.__setattr__(self, "parameter_names", names)

    @property
    def ndim(self) -> int:
        return len(self.parameter_names)
