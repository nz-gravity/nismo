"""Live evidence diagnostics from cached values; never evaluates the model."""

import sys
from time import perf_counter

import numpy as np

from .quadrature import (
    estimated_live_logz,
    finalize_quadrature,
    log_volume,
    remaining_dlogz,
)


class RunProgress:
    """A throttled update line for terminals and notebook output streams.

    logZ and H include dead and remaining live contributions. remaining_logZ
    is log(X * mean(psi_live)), while dlogZ is log(1 + Z_live / Z_dead).
    There is no estimated percentage: the stopping iteration is unknown.
    """

    def __init__(self, enabled: bool, *, interval: float = 0.5):
        self.enabled = enabled
        self.interval = interval
        self.started = perf_counter()
        self.last_update = -np.inf
        self.last_initialization_update = -np.inf
        self.width = 0

    def _write(self, message, *, final=False):
        self.width = max(self.width, len(message))
        print(
            "\r" + message.ljust(self.width),
            end="\n" if final else "",
            file=sys.stderr,
            flush=True,
        )

    def __enter__(self):
        if self.enabled:
            self._write("NIS | initializing")
        return self

    def update_initialization(self, *, evaluated, total, batch):
        """Report completed samples in each initialization batch."""
        if not self.enabled:
            return
        now = perf_counter()
        if (
            evaluated not in (0, total)
            and now - self.last_initialization_update < self.interval
        ):
            return
        self.last_initialization_update = now
        self._write(
            f"NIS | initializing | batch={batch} | evaluated={evaluated}/{total}"
            f" | {now - self.started:.1f}s"
        )

    def update(self, *, dead, live, ncall, dlogz, status=None):
        if not self.enabled:
            return
        now = perf_counter()
        if status is None and now - self.last_update < self.interval:
            return
        self.last_update = now
        dead_psi = np.asarray([point.log_psi for point in dead])
        live_psi = np.asarray([point.log_psi for point in live])
        logz_live = estimated_live_logz(
            log_volume(len(dead), len(live), int(np.isneginf(dead_psi).sum())),
            live_psi,
        )
        if np.any(np.isfinite(np.r_[dead_psi, live_psi])):
            summary = finalize_quadrature(dead_psi, live_psi)
            logz, information = summary.logz, summary.information
            logz_dead = float(np.logaddexp.reduce(summary.dead_log_weights))
        else:
            logz, information, logz_dead = -np.inf, np.nan, -np.inf
        delta = remaining_dlogz(logz_dead, logz_live)
        self._write(
            f"NIS | iter={len(dead)} | calls={ncall} | logZ={logz:.6f}"
            f" | remaining_logZ={logz_live:.6f} | H={information:.6f}"
            f" | dlogZ={delta:.6f}/{dlogz:g} | {now - self.started:.1f}s"
            + (f" | {status}" if status else ""),
            final=status is not None,
        )

    def __exit__(self, exc_type, exc, traceback):
        if self.enabled and exc_type is not None:
            self._write(f"NIS | failed: {exc_type.__name__}: {exc}", final=True)
