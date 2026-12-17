"""A finite, pre-evaluated stream of independent importance proposals."""

import numpy as np


class MorphPool:
    """Split IID draws randomly into live points and a rejection stream.

    Never sort by likelihood: the first passing draw in random order has
    the constrained q distribution. Rejected points cannot pass a later,
    higher threshold. This pool is generated once and never refilled.
    """

    def __init__(self, points, nlive, rng):
        order = rng.permutation(len(points))
        self.live = [points[i] for i in order[:nlive]]
        self._pending = [points[i] for i in order[nlive:]]
        self.generated = len(points)
        self.consumed = 0
        self.accepted = 0
        self.prior_rejected = 0

    @property
    def unused(self):
        return len(self._pending) - self.consumed

    def draw(self, threshold):
        """Return the first unused passing point, or None after exhaustion."""
        while self.unused:
            point = self._pending[self.consumed]
            self.consumed += 1
            self.prior_rejected += int(point.log_prior == -np.inf)
            if point.log_psi > threshold:
                self.accepted += 1
                return point
        return None
