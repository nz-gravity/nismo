#!/usr/bin/env python3
"""
Repeated twin-Gaussian-shell benchmark: Dynesty ``rwalk`` versus NISMO.

The benchmark follows the model and NISMO setup in:
    examples/notebooks/gaussian shell.ipynb
    the checked-out nismo source in src/nismo

For each n_live value, the script:

1. Runs one pilot Dynesty ``rwalk`` calculation.
2. Converts that run's weighted samples to equal-weight posterior samples.
3. Fits one fixed MorphZ proposal from the thinned posterior, as in the notebook.
4. Runs N independent Dynesty calculations and N independent NISMO calculations.
5. Computes two posterior diagnostics for every successful run:
   * KL(posterior || prior), computed from physical likelihoods (not H relative to q).
   * classifier-estimated JSD to a cached high-accuracy Dynesty reference posterior.
6. Saves every run immediately to CSV, writes aggregate statistics, and creates
   publication-style comparison figures.

The pilot Dynesty run is also Dynesty repeat 0, so exactly N Dynesty results are
reported for each n_live. All N NISMO repeats at a given n_live use the same
fixed Morph proposal, matching the "one NS run supplies the posterior samples"
design of the reference figure.

Likelihood-call accounting
--------------------------
NISMO requires posterior samples to construct its fixed Morph proposal. The raw
CSV therefore stores three call-count definitions:

* ncall_direct:
    Calls made by the sampler itself. This is the default plotted quantity.
* ncall_amortized:
    NISMO calls plus 1/N of the pilot Dynesty training cost.
* ncall_cold_start:
    NISMO calls plus the complete pilot Dynesty training cost.

Choose the plotted definition with ``--ncall-metric``. The high-accuracy reference
Dynesty run and classifier diagnostics are diagnostic-only and are not added to
benchmark likelihood-call or runtime statistics.

Example
-------
Install from the current NISMO repository and install Dynesty:

    pip install -e ".[morph,benchmark]" scikit-learn

Run a small test:

    python examples/benchmark_gshell_diagnostics.py \
        --nlive 50 100 \
        --repeats 2 \
        --progress

Run the full paper-style grid:

    python examples/benchmark_gshell_diagnostics.py \
        --nlive 50 100 200 300 400 500 \
        --repeats 100 \
        --ncall-metric direct \
        --progress

Regenerate the summaries and figure without rerunning samplers:

    python examples/benchmark_gshell_diagnostics.py \
        --output-dir gaussian_shell_benchmark \
        --plot-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from sys import version_info
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.special import logsumexp

RAW_FIELDS = [
    "method",
    "method_label",
    "nlive",
    "repeat",
    "seed",
    "status",
    "termination_reason",
    "logz",
    "logzerr",
    "true_logz",
    "error",
    "abs_error",
    "squared_error",
    "kl_posterior_prior",
    "kl_posterior_proposal",
    "jsd_to_reference",
    "jsd_reference_samples",
    "reference_nlive",
    "ncall_direct",
    "ncall_training",
    "ncall_amortized",
    "ncall_cold_start",
    "niter",
    "nproposals",
    "runtime_s",
    "proposal_fit_time_s",
    "n_training_samples",
    "training_pilot_seed",
    "training_pilot_repeat",
    "message",
    "timestamp_utc",
]

METHOD_ORDER = {
    "dynesty_rwalk": 0,
    "nismo": 1,
    "nismo_fixed_morph": 1,
    "nismo_adaptive_morph": 1,
    "nismo_s-rwalk": 1,
    "nismo_en-rwalk": 1,
}

TRUE_LOGZ_BY_DIMENSION = {
    10: -14.59,
    20: -36.09,
    30: -60.13,
    60: -139.95,
    100: -255.84,
}


class TwinGaussianShell:
    """Twin Gaussian-shell likelihood under a normalized uniform box prior."""

    def __init__(
        self,
        *,
        ndim: int,
        prior_half_width: float,
        shell_width: float,
        shell_radius: float,
        center_offset: float,
    ) -> None:
        if ndim < 1:
            raise ValueError("ndim must be positive")
        if prior_half_width <= 0.0:
            raise ValueError("prior_half_width must be positive")
        if shell_width <= 0.0:
            raise ValueError("shell_width must be positive")
        if shell_radius <= 0.0:
            raise ValueError("shell_radius must be positive")
        if center_offset < 0.0:
            raise ValueError("center_offset must be non-negative")

        self.ndim = int(ndim)
        self.prior_half_width = float(prior_half_width)
        self.shell_width = float(shell_width)
        self.shell_radius = float(shell_radius)
        self.center_offset = float(center_offset)

        self.center_1 = np.zeros(self.ndim, dtype=float)
        self.center_2 = np.zeros(self.ndim, dtype=float)
        self.center_1[0] = -self.center_offset
        self.center_2[0] = self.center_offset

        self._log_shell_norm = -0.5 * np.log(2.0 * np.pi * self.shell_width**2)
        self._log_prior_density = -self.ndim * np.log(2.0 * self.prior_half_width)

    def log_likelihood(self, theta: np.ndarray) -> float | np.ndarray:
        """Log likelihood for one point or a batch shaped ``(n, ndim)``."""
        point = np.asarray(theta, dtype=float)
        single_point = point.ndim == 1
        if single_point:
            point = point.reshape(1, -1)
        if point.ndim != 2 or point.shape[1] != self.ndim:
            raise ValueError(
                f"theta must have shape ({self.ndim},) or (n, {self.ndim})"
            )
        radius_1 = np.linalg.norm(point - self.center_1, axis=1)
        radius_2 = np.linalg.norm(point - self.center_2, axis=1)
        component_1 = (
            self._log_shell_norm
            - 0.5 * ((radius_1 - self.shell_radius) / self.shell_width) ** 2
        )
        component_2 = (
            self._log_shell_norm
            - 0.5 * ((radius_2 - self.shell_radius) / self.shell_width) ** 2
        )
        values = np.asarray(logsumexp((component_1, component_2), axis=0), dtype=float)
        return float(values[0]) if single_point else values

    def log_prior(self, theta: np.ndarray) -> float | np.ndarray:
        """Normalized log prior for one point or a batch on [-L, L]^D."""
        point = np.asarray(theta, dtype=float)
        single_point = point.ndim == 1
        if single_point:
            point = point.reshape(1, -1)
        if point.ndim != 2 or point.shape[1] != self.ndim:
            raise ValueError(
                f"theta must have shape ({self.ndim},) or (n, {self.ndim})"
            )
        values = np.where(
            np.all(np.abs(point) <= self.prior_half_width, axis=1),
            self._log_prior_density,
            -np.inf,
        )
        return float(values[0]) if single_point else np.asarray(values, dtype=float)

    def prior_transform(self, unit_cube: np.ndarray) -> np.ndarray:
        """Map [0, 1]^D to [-L, L]^D."""
        u = np.asarray(unit_cube, dtype=float)
        return -self.prior_half_width + 2.0 * self.prior_half_width * u


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(distribution_name: str) -> str:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def check_morph_environment() -> None:
    """Fail before expensive runs when the verified Morph backend is absent."""
    if version_info < (3, 10):
        # SciPy, already imported here, supplies the Python 3.9 Morph backend.
        return
    installed = package_version("morphZ")
    if installed != "0.4.4":
        raise ImportError(
            f"Morph fitting requires morphZ==0.4.4; found {installed}. "
            'In the job environment run: python -m pip install "morphZ==0.4.4"'
        )


def deterministic_seed(
    base_seed: int,
    *,
    method_code: int,
    nlive: int,
    repeat: int,
) -> int:
    """Generate stable, independent uint32 seeds from benchmark coordinates."""
    sequence = np.random.SeedSequence(
        [int(base_seed), int(method_code), int(nlive), int(repeat)]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def posterior_information_kl(
    *,
    posterior_log_likelihood: np.ndarray,
    posterior_weights: np.ndarray,
    logz: float,
) -> float:
    """Return KL(posterior || prior) in nats.

    For p(theta|D) = L(theta) pi(theta) / Z,

        KL(p || pi) = E_p[log L] - log Z.

    The input weights are normalized defensively, so this works for both the
    native Dynesty quadrature weights and NISMO posterior weights.
    """
    logl = np.asarray(posterior_log_likelihood, dtype=float)
    weights = np.asarray(posterior_weights, dtype=float)
    if logl.ndim != 1 or weights.ndim != 1 or logl.shape != weights.shape:
        raise ValueError(
            "posterior log-likelihoods and weights must be equal 1D arrays"
        )
    if not math.isfinite(logz):
        return math.nan

    mask = np.isfinite(logl) & np.isfinite(weights) & (weights >= 0.0)
    if not np.any(mask):
        return math.nan
    weights = weights[mask]
    norm = float(np.sum(weights))
    if not math.isfinite(norm) or norm <= 0.0:
        return math.nan
    weights = weights / norm
    return float(np.sum(weights * (logl[mask] - logz)))


def _deterministic_subsample(
    samples: np.ndarray,
    *,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Return a deterministic without-replacement subset of rows."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("posterior samples must be a 2D array with at least two rows")
    if not np.all(np.isfinite(values)):
        raise ValueError("posterior samples contain NaN or infinity")
    count = min(int(n_samples), len(values))
    rng = np.random.default_rng(seed)
    if count == len(values):
        return np.array(values, copy=True)
    indices = np.sort(rng.choice(len(values), size=count, replace=False))
    return np.array(values[indices], copy=True)


def classifier_jsd_to_reference(
    *,
    posterior_samples: np.ndarray,
    reference_samples: np.ndarray,
    seed: int,
    max_samples: int,
    cv_folds: int,
    classifier_max_iter: int,
) -> float:
    """Estimate JSD(posterior, reference) from held-out classification loss.

    With equal class priors, the Bayes-optimal binary log-loss obeys

        JSD(P, Q) = log(2) - L*.

    We approximate L* with cross-validated ``HistGradientBoostingClassifier``
    predictions on raw parameter vectors.  This avoids high-dimensional KDEs.
    Because a finite classifier may be sub-optimal, the returned value is best
    interpreted as a classifier-based JSD estimate/lower bound.  A value near
    zero means the benchmark posterior is difficult to distinguish from the
    reference posterior.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import log_loss
        from sklearn.model_selection import StratifiedKFold
    except ImportError as error:
        raise ImportError(
            "JSD-to-reference requires scikit-learn; install with "
            "`pip install scikit-learn`."
        ) from error

    posterior = np.asarray(posterior_samples, dtype=float)
    reference = np.asarray(reference_samples, dtype=float)
    if posterior.ndim != 2 or reference.ndim != 2:
        raise ValueError("posterior and reference samples must be 2D")
    if posterior.shape[1] != reference.shape[1]:
        raise ValueError("posterior and reference dimensionality must match")

    n = min(len(posterior), len(reference), int(max_samples))
    minimum = max(50, 10 * int(cv_folds))
    if n < minimum:
        raise ValueError(
            f"JSD classifier requires at least {minimum} samples from each posterior; "
            f"got {n}"
        )

    # Use independent deterministic RNG streams so both samplers at the same
    # (nlive, repeat) can use exactly the same reference subset.
    posterior_subset = _deterministic_subsample(
        posterior,
        n_samples=n,
        seed=seed ^ 0x13579BDF,
    )
    reference_subset = _deterministic_subsample(
        reference,
        n_samples=n,
        seed=seed ^ 0x2468ACE0,
    )

    x = np.concatenate((posterior_subset, reference_subset), axis=0)
    y = np.concatenate((np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)), axis=0)

    splitter = StratifiedKFold(
        n_splits=int(cv_folds),
        shuffle=True,
        random_state=int(seed),
    )
    losses: list[float] = []
    for fold, (train_index, test_index) in enumerate(splitter.split(x, y)):
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=int(classifier_max_iter),
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=int((seed + fold + 1) % (2**32 - 1)),
        )
        classifier.fit(x[train_index], y[train_index])
        probability = classifier.predict_proba(x[test_index])[:, 1]
        probability = np.clip(probability, 1.0e-12, 1.0 - 1.0e-12)
        losses.append(float(log_loss(y[test_index], probability, labels=[0, 1])))

    cross_entropy = float(np.mean(losses))
    estimate = float(np.log(2.0) - cross_entropy)
    # A finite/sub-optimal classifier can perform slightly worse than random,
    # which would give a negative plug-in estimate although true JSD >= 0.
    return max(0.0, estimate)


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def integer_or_zero(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def normalize_row(row: dict[str, Any]) -> dict[str, str]:
    normalized = {field: str(row.get(field, "")) for field in RAW_FIELDS}
    if normalized["method"] == "morphnis":
        normalized["method"] = "nismo"
    return normalized


def row_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(row["method"]),
        integer_or_zero(row["nlive"]),
        integer_or_zero(row["repeat"]),
    )


def read_raw_rows(path: Path) -> dict[tuple[str, int, int], dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            normalized = normalize_row(row)
            rows[row_key(normalized)] = normalized
        return rows


def write_raw_rows(
    path: Path,
    rows: dict[tuple[str, int, int], dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows.values(),
        key=lambda row: (
            integer_or_zero(row["nlive"]),
            METHOD_ORDER.get(row["method"], 99),
            integer_or_zero(row["repeat"]),
        ),
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(path)


def upsert_row(
    rows: dict[tuple[str, int, int], dict[str, str]],
    row: dict[str, Any],
    raw_path: Path,
) -> None:
    normalized = normalize_row(row)
    rows[row_key(normalized)] = normalized
    write_raw_rows(raw_path, rows)


def is_successful(
    rows: dict[tuple[str, int, int], dict[str, str]],
    method: str,
    nlive: int,
    repeat: int,
) -> bool:
    row = rows.get((method, nlive, repeat))
    return row is not None and row.get("status") == "success"


def make_success_row(
    *,
    method: str,
    method_label: str,
    nlive: int,
    repeat: int,
    seed: int,
    logz: float,
    logzerr: float,
    true_logz: float,
    ncall_direct: int,
    ncall_training: int,
    ncall_amortized: float,
    ncall_cold_start: int,
    niter: int,
    nproposals: int,
    runtime_s: float,
    proposal_fit_time_s: float = 0.0,
    n_training_samples: int = 0,
    training_pilot_seed: int | None = None,
    training_pilot_repeat: int | None = None,
    kl_posterior_prior: float = math.nan,
    kl_posterior_proposal: float = math.nan,
    jsd_to_reference: float = math.nan,
    jsd_reference_samples: int = 0,
    reference_nlive: int = 0,
    termination_reason: str = "",
    status: str = "success",
    message: str = "",
) -> dict[str, Any]:
    error = float(logz - true_logz)
    return {
        "method": method,
        "method_label": method_label,
        "nlive": nlive,
        "repeat": repeat,
        "seed": seed,
        "status": status,
        "termination_reason": termination_reason,
        "logz": logz,
        "logzerr": logzerr,
        "true_logz": true_logz,
        "error": error,
        "abs_error": abs(error),
        "squared_error": error**2,
        "kl_posterior_prior": kl_posterior_prior,
        "kl_posterior_proposal": kl_posterior_proposal,
        "jsd_to_reference": jsd_to_reference,
        "jsd_reference_samples": jsd_reference_samples,
        "reference_nlive": reference_nlive,
        "ncall_direct": ncall_direct,
        "ncall_training": ncall_training,
        "ncall_amortized": ncall_amortized,
        "ncall_cold_start": ncall_cold_start,
        "niter": niter,
        "nproposals": nproposals,
        "runtime_s": runtime_s,
        "proposal_fit_time_s": proposal_fit_time_s,
        "n_training_samples": n_training_samples,
        "training_pilot_seed": (
            "" if training_pilot_seed is None else training_pilot_seed
        ),
        "training_pilot_repeat": (
            "" if training_pilot_repeat is None else training_pilot_repeat
        ),
        "message": message,
        "timestamp_utc": utc_now(),
    }


def make_failure_row(
    *,
    method: str,
    method_label: str,
    nlive: int,
    repeat: int,
    seed: int,
    true_logz: float,
    error: BaseException | str,
    termination_reason: str = "exception",
) -> dict[str, Any]:
    message = str(error)
    if isinstance(error, BaseException):
        message = "".join(traceback.format_exception_only(type(error), error)).strip()
    return {
        "method": method,
        "method_label": method_label,
        "nlive": nlive,
        "repeat": repeat,
        "seed": seed,
        "status": "failed",
        "termination_reason": termination_reason,
        "logz": "",
        "logzerr": "",
        "true_logz": true_logz,
        "error": "",
        "abs_error": "",
        "squared_error": "",
        "kl_posterior_prior": "",
        "kl_posterior_proposal": "",
        "jsd_to_reference": "",
        "jsd_reference_samples": "",
        "reference_nlive": "",
        "ncall_direct": "",
        "ncall_training": "",
        "ncall_amortized": "",
        "ncall_cold_start": "",
        "niter": "",
        "nproposals": "",
        "runtime_s": "",
        "proposal_fit_time_s": "",
        "n_training_samples": "",
        "training_pilot_seed": "",
        "training_pilot_repeat": "",
        "message": message,
        "timestamp_utc": utc_now(),
    }


def run_dynesty(
    *,
    model: TwinGaussianShell,
    nlive: int,
    seed: int,
    dlogz: float,
    bound: str,
    walks: int | None,
    facc: float,
    progress: bool,
    collect_posterior: bool,
    result_dir: Path | None = None,
    collect_evidence_trace: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Run one static Dynesty rwalk calculation."""
    import dynesty
    from dynesty import utils as dyfunc

    sampler_kwargs: dict[str, Any] = {
        "nlive": nlive,
        "sample": "rwalk",
        "bound": bound,
        "rstate": np.random.default_rng(seed),
        "facc": facc,
    }
    if walks is not None:
        sampler_kwargs["walks"] = walks

    sampler = None
    calls_by_iteration: dict[int, int] = {}

    def counted_log_likelihood(theta: np.ndarray) -> float | np.ndarray:
        # Dynesty's iteration counter starts at one after live initialization.
        # Its own call counter can include rwalk proposals outside the cube.
        iteration = 0 if sampler is None else sampler.it
        calls_by_iteration[iteration] = calls_by_iteration.get(iteration, 0) + 1
        return model.log_likelihood(theta)

    start = time.perf_counter()
    sampler = dynesty.NestedSampler(
        counted_log_likelihood if collect_evidence_trace else model.log_likelihood,
        model.prior_transform,
        model.ndim,
        **sampler_kwargs,
    )
    sampler.run_nested(dlogz=dlogz, print_progress=progress)
    runtime_s = time.perf_counter() - start
    result = sampler.results

    logz = float(np.asarray(result.logz)[-1])
    logzerr = float(np.asarray(result.logzerr)[-1])
    ncall = int(np.sum(np.asarray(result.ncall, dtype=np.int64)))
    niter = int(getattr(result, "niter", len(result.logl)))

    samples = np.asarray(result.samples, dtype=float)
    log_weights = np.asarray(result.logwt, dtype=float)
    weights = np.exp(log_weights - logsumexp(log_weights))
    log_likelihood = np.asarray(result.logl, dtype=float)
    information_kl = posterior_information_kl(
        posterior_log_likelihood=log_likelihood,
        posterior_weights=weights,
        logz=logz,
    )

    posterior: np.ndarray | None = None
    if collect_posterior:
        posterior = np.asarray(
            dyfunc.resample_equal(
                samples,
                weights,
                rstate=np.random.default_rng(seed ^ 0xA5A5A5A5),
            ),
            dtype=float,
        )

    if result_dir is not None:
        result_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            result_dir / "posterior.npz",
            samples=samples,
            weights=weights,
            log_likelihood=log_likelihood,
            log_prior=np.full(len(samples), model._log_prior_density),
            log_weights=log_weights,
            logz=logz,
            logzerr=logzerr,
            equal_samples=posterior,
            seed=seed,
        )

    statistics = {
        "logz": logz,
        "logzerr": logzerr,
        "ncall": ncall,
        "niter": niter,
        "runtime_s": runtime_s,
        "kl_posterior_prior": information_kl,
    }
    if collect_evidence_trace:
        statistics["ncall"] = sum(calls_by_iteration.values())
        calls = np.cumsum(
            [calls_by_iteration.get(i, 0) for i in range(niter + 1)],
            dtype=np.int64,
        )
        statistics["evidence_trace"] = (
            calls[1:],
            np.asarray(result.logz[:niter]),
        )
    return statistics, posterior


def prepare_training_samples(
    posterior: np.ndarray,
    *,
    thin: int,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    """Apply notebook-style thinning and an optional deterministic cap."""
    if thin < 1:
        raise ValueError("training_thin must be at least one")
    samples = np.asarray(posterior, dtype=float)[::thin]
    if max_samples > 0 and len(samples) > max_samples:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(samples), size=max_samples, replace=False))
        samples = samples[indices]
    if samples.ndim != 2 or len(samples) < 3:
        raise ValueError(
            "Morph training requires at least three posterior samples after thinning"
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("Morph training samples contain NaN or infinity")
    return np.array(samples, copy=True)


def build_nismo_model(model: TwinGaussianShell) -> Any:
    from nismo import Model

    return Model(
        parameter_names=tuple(f"x{index + 1}" for index in range(model.ndim)),
        log_likelihood=model.log_likelihood,
        log_prior=model.log_prior,
    )


def fit_morph_proposal(
    *,
    nismo_model: Any,
    training_samples: np.ndarray,
    seed: int,
    bandwidth_scale: float,
    bw: float | None,
) -> tuple[Any, float]:
    from nismo import MorphImportance

    start = time.perf_counter()
    proposal = MorphImportance.fit(
        training_samples,
        parameter_names=nismo_model.parameter_names,
        seed=seed,
        bandwidth_scale=bandwidth_scale,
        bw=bw,
        thin=1,  # prepare_training_samples already thinned/capped these rows.
    )
    return proposal, time.perf_counter() - start


def run_nismo(
    *,
    nismo_model: Any,
    importance_proposal: Any,
    nlive: int,
    seed: int,
    dlogz: float,
    max_iterations: int,
    progress: bool,
    collect_posterior: bool,
    move_weights: dict[str, float],
    walk_n_steps: int | None,
    de_adapt: bool,
    move_adapt: bool,
    de_retries: int,
    stretch_scale: float,
    morph_phase: bool,
    morph_batch_size: int,
    posterior_samples: int,
    result_dir: Path | None = None,
    collect_evidence_trace: bool = False,
    morph_likelihood_map: Callable[[Iterable[np.ndarray]], Iterable[float]]
    | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Run fixed-q NIS; production jobs retain scalar diagnostics only."""
    from nismo import NestedImportanceSampler

    sampler = NestedImportanceSampler(
        model=nismo_model,
        importance=importance_proposal,
        nlive=nlive,
        seed=seed,
        move_weights=move_weights,
        walk_n_steps=walk_n_steps,
        de_adapt=de_adapt,
        move_adapt=move_adapt,
        de_retries=de_retries,
        stretch_scale=stretch_scale,
        morph_phase=morph_phase,
        morph_batch_size=morph_batch_size,
        morph_likelihood_map=morph_likelihood_map,
    )
    result = sampler.run(
        dlogz=dlogz,
        max_iterations=max_iterations,
        print_progress=progress,
    )
    if result_dir is not None:
        result.save(result_dir)
    information_kl = posterior_information_kl(
        posterior_log_likelihood=np.concatenate(
            (result.dead_log_likelihood, result.final_live_log_likelihood)
        ),
        posterior_weights=result.posterior_weights,
        logz=float(result.logz),
    )
    posterior = (
        result.resample_posterior(posterior_samples, seed=seed ^ 0x5A5A5A5A)
        if collect_posterior
        else None
    )
    success = result.termination_reason in ("dlogz", "flat_log_psi")
    statistics = {
        "logz": float(result.logz),
        "logzerr": float(result.logzerr),
        "ncall": int(result.n_likelihood_calls),
        "niter": int(result.niter),
        "nproposals": sum(int(row["n_proposed"]) for row in result.trace.replacements),
        "runtime_s": float(result.runtime_seconds),
        "kl_posterior_prior": information_kl,
        "kl_posterior_proposal": float(result.information),
        "success": success,
        "termination_reason": result.termination_reason,
        "warnings": () if success else (result.termination_reason,),
    }
    if collect_evidence_trace:
        calls = np.cumsum(
            [row["likelihood_calls"] for row in result.trace.replacements],
            dtype=np.int64,
        )
        initial_calls = result.n_likelihood_calls - (calls[-1] if len(calls) else 0)
        statistics["evidence_trace"] = (
            initial_calls + calls,
            np.asarray([row["logz_dead"] for row in result.trace.dead_points]),
        )
    return statistics, posterior


def sample_standard_deviation(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def summarize_rows(
    *,
    rows: dict[tuple[str, int, int], dict[str, str]],
    repeats: int,
    ncall_metric: str,
    summary_path: Path,
    requested_nlive: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate successful runs by method and n_live."""
    ncall_field = {
        "direct": "ncall_direct",
        "amortized": "ncall_amortized",
        "cold-start": "ncall_cold_start",
    }[ncall_metric]

    groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows.values():
        nlive = integer_or_zero(row["nlive"])
        repeat = integer_or_zero(row["repeat"])
        if requested_nlive is not None and nlive not in requested_nlive:
            continue
        if repeat < 0 or repeat >= repeats:
            continue
        if row.get("status") != "success":
            continue
        logz = finite_float(row.get("logz"))
        if not math.isfinite(logz):
            continue
        key = (row["method"], nlive)
        groups.setdefault(key, []).append(row)

    summaries: list[dict[str, Any]] = []
    for (method, nlive), group in sorted(
        groups.items(),
        key=lambda item: (
            item[0][1],
            METHOD_ORDER.get(item[0][0], 99),
        ),
    ):
        logz = np.asarray([float(row["logz"]) for row in group], dtype=float)
        logzerr = np.asarray(
            [finite_float(row["logzerr"]) for row in group],
            dtype=float,
        )
        true_logz = float(group[0]["true_logz"])
        errors = logz - true_logz
        kl = np.asarray(
            [finite_float(row.get("kl_posterior_prior")) for row in group],
            dtype=float,
        )
        kl_finite = kl[np.isfinite(kl)]
        kl_proposal = np.asarray(
            [finite_float(row.get("kl_posterior_proposal")) for row in group]
        )
        kl_proposal = kl_proposal[np.isfinite(kl_proposal)]
        jsd = np.asarray(
            [finite_float(row.get("jsd_to_reference")) for row in group],
            dtype=float,
        )
        jsd_finite = jsd[np.isfinite(jsd)]
        ncall_direct = np.asarray(
            [float(row["ncall_direct"]) for row in group],
            dtype=float,
        )
        ncall_training = np.asarray(
            [float(row["ncall_training"]) for row in group],
            dtype=float,
        )
        ncall_amortized = np.asarray(
            [float(row["ncall_amortized"]) for row in group],
            dtype=float,
        )
        ncall_cold_start = np.asarray(
            [float(row["ncall_cold_start"]) for row in group],
            dtype=float,
        )
        ncall_plot = np.asarray(
            [float(row[ncall_field]) for row in group],
            dtype=float,
        )
        runtime = np.asarray(
            [finite_float(row["runtime_s"]) for row in group],
            dtype=float,
        )
        fit_time = np.asarray(
            [finite_float(row["proposal_fit_time_s"], 0.0) for row in group],
            dtype=float,
        )
        n = len(group)

        summaries.append(
            {
                "method": method,
                "method_label": group[0]["method_label"],
                "nlive": nlive,
                "n_success": n,
                "n_requested": repeats,
                "true_logz": true_logz,
                "logz_mean": float(np.mean(logz)),
                "logz_std": sample_standard_deviation(logz),
                "logz_sem": (
                    sample_standard_deviation(logz) / math.sqrt(n)
                    if n > 0
                    else math.nan
                ),
                "logz_median": float(np.median(logz)),
                "logz_q16": float(np.quantile(logz, 0.16)),
                "logz_q84": float(np.quantile(logz, 0.84)),
                "logzerr_mean": float(np.nanmean(logzerr)),
                "bias": float(np.mean(errors)),
                "mean_abs_error": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "kl_mean": (float(np.mean(kl_finite)) if len(kl_finite) else math.nan),
                "kl_std": sample_standard_deviation(kl_finite),
                "kl_sem": (
                    sample_standard_deviation(kl_finite) / math.sqrt(len(kl_finite))
                    if len(kl_finite)
                    else math.nan
                ),
                "kl_n": len(kl_finite),
                "kl_proposal_mean": float(np.mean(kl_proposal))
                if len(kl_proposal)
                else math.nan,
                "kl_proposal_std": sample_standard_deviation(kl_proposal),
                "kl_proposal_sem": sample_standard_deviation(kl_proposal)
                / math.sqrt(len(kl_proposal))
                if len(kl_proposal)
                else math.nan,
                "kl_proposal_n": len(kl_proposal),
                "jsd_mean": (
                    float(np.mean(jsd_finite)) if len(jsd_finite) else math.nan
                ),
                "jsd_std": sample_standard_deviation(jsd_finite),
                "jsd_sem": (
                    sample_standard_deviation(jsd_finite) / math.sqrt(len(jsd_finite))
                    if len(jsd_finite)
                    else math.nan
                ),
                "jsd_n": len(jsd_finite),
                "ncall_direct_mean": float(np.mean(ncall_direct)),
                "ncall_direct_std": sample_standard_deviation(ncall_direct),
                "ncall_training_mean": float(np.mean(ncall_training)),
                "ncall_amortized_mean": float(np.mean(ncall_amortized)),
                "ncall_amortized_std": sample_standard_deviation(ncall_amortized),
                "ncall_cold_start_mean": float(np.mean(ncall_cold_start)),
                "ncall_cold_start_std": sample_standard_deviation(ncall_cold_start),
                "ncall_metric": ncall_metric,
                "ncall_plot_mean": float(np.mean(ncall_plot)),
                "ncall_plot_std": sample_standard_deviation(ncall_plot),
                "runtime_mean_s": float(np.nanmean(runtime)),
                "runtime_std_s": sample_standard_deviation(runtime),
                "proposal_fit_time_mean_s": float(np.nanmean(fit_time)),
            }
        )

    fields = [
        "method",
        "method_label",
        "nlive",
        "n_success",
        "n_requested",
        "true_logz",
        "logz_mean",
        "logz_std",
        "logz_sem",
        "logz_median",
        "logz_q16",
        "logz_q84",
        "logzerr_mean",
        "bias",
        "mean_abs_error",
        "rmse",
        "kl_mean",
        "kl_std",
        "kl_sem",
        "kl_n",
        "kl_proposal_mean",
        "kl_proposal_std",
        "kl_proposal_sem",
        "kl_proposal_n",
        "jsd_mean",
        "jsd_std",
        "jsd_sem",
        "jsd_n",
        "ncall_direct_mean",
        "ncall_direct_std",
        "ncall_training_mean",
        "ncall_amortized_mean",
        "ncall_amortized_std",
        "ncall_cold_start_mean",
        "ncall_cold_start_std",
        "ncall_metric",
        "ncall_plot_mean",
        "ncall_plot_std",
        "runtime_mean_s",
        "runtime_std_s",
        "proposal_fit_time_mean_s",
    ]
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    temporary.replace(summary_path)
    return summaries


def plot_summary(
    *,
    summaries: list[dict[str, Any]],
    true_logz: float,
    ncall_metric: str,
    logarithmic_ncall_axis: bool,
    output_dir: Path,
    show: bool,
) -> tuple[Path, Path]:
    """Create the requested logZ and likelihood-call comparison figure."""
    import matplotlib.pyplot as plt

    if not summaries:
        raise RuntimeError("No successful runs are available to plot")

    methods = sorted(
        {str(row["method"]) for row in summaries},
        key=lambda method: METHOD_ORDER.get(method, 99),
    )
    styles = {
        "dynesty_rwalk": {
            "color": "black",
            "marker": "o",
            "linestyle": "-",
        },
    }

    fig, (axis_logz, axis_calls) = plt.subplots(
        2,
        1,
        figsize=(7.2, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": (3.0, 1.15), "hspace": 0.06},
    )

    axis_logz.axhline(
        true_logz,
        color="black",
        linestyle=":",
        linewidth=1.1,
        label="Reference log(Z)",
        zorder=1,
    )

    for method_index, method in enumerate(methods):
        group = sorted(
            (row for row in summaries if row["method"] == method),
            key=lambda row: int(row["nlive"]),
        )
        x = np.asarray([row["nlive"] for row in group], dtype=float)
        logz_mean = np.asarray([row["logz_mean"] for row in group], dtype=float)
        logz_std = np.asarray([row["logz_std"] for row in group], dtype=float)
        ncall_mean = np.asarray([row["ncall_plot_mean"] for row in group], dtype=float)
        ncall_std = np.asarray([row["ncall_plot_std"] for row in group], dtype=float)

        style = styles.get(
            method,
            {
                "color": "tab:red" if method_index == 1 else f"C{method_index}",
                "marker": "o",
                "linestyle": "--",
            },
        )
        label = str(group[0]["method_label"])

        axis_logz.fill_between(
            x,
            logz_mean - logz_std,
            logz_mean + logz_std,
            color=style["color"],
            alpha=0.12,
            linewidth=0,
            zorder=2,
        )
        axis_logz.errorbar(
            x,
            logz_mean,
            yerr=logz_std,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.1,
            markersize=4.5,
            capsize=3,
            zorder=3,
        )

        lower_error = np.minimum(
            ncall_std,
            np.maximum(0.0, 0.95 * ncall_mean),
        )
        axis_calls.errorbar(
            x,
            ncall_mean,
            yerr=np.vstack((lower_error, ncall_std)),
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.1,
            markersize=4.5,
            capsize=3,
        )

    axis_logz.set_ylabel(r"$\log Z$")
    axis_calls.set_ylabel("Likelihood calls")
    axis_calls.set_xlabel(r"$n_{\rm live}$")

    if logarithmic_ncall_axis:
        axis_calls.set_yscale("log")

    metric_note = {
        "direct": "direct sampler calls",
        "amortized": "calls incl. amortized Morph training",
        "cold-start": "calls incl. full Morph training",
    }[ncall_metric]
    axis_calls.text(
        0.015,
        0.06,
        metric_note,
        transform=axis_calls.transAxes,
        fontsize=8,
        va="bottom",
    )

    for axis in (axis_logz, axis_calls):
        axis.grid(True, which="major", linestyle=":", alpha=0.35)
        axis.minorticks_on()
        axis.tick_params(direction="in", top=True, right=True)

    axis_logz.legend(loc="best", frameon=True)
    fig.align_ylabels((axis_logz, axis_calls))

    png_path = output_dir / "dynesty_rwalk_vs_nismo.png"
    pdf_path = output_dir / "dynesty_rwalk_vs_nismo.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return png_path, pdf_path


def plot_jsd_summary(
    *,
    summaries: list[dict[str, Any]],
    output_dir: Path,
    show: bool,
) -> tuple[Path, Path] | None:
    """Plot classifier-estimated JSD to the reference posterior versus n_live."""
    import matplotlib.pyplot as plt

    usable = [
        row for row in summaries if math.isfinite(finite_float(row.get("jsd_mean")))
    ]
    if not usable:
        return None

    methods = sorted(
        {str(row["method"]) for row in usable},
        key=lambda method: METHOD_ORDER.get(method, 99),
    )
    styles = {
        "dynesty_rwalk": {"color": "black", "marker": "o", "linestyle": "-"},
    }

    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    for method_index, method in enumerate(methods):
        group = sorted(
            (row for row in usable if row["method"] == method),
            key=lambda row: int(row["nlive"]),
        )
        x = np.asarray([row["nlive"] for row in group], dtype=float)
        mean = np.asarray([row["jsd_mean"] for row in group], dtype=float)
        std = np.asarray([row["jsd_std"] for row in group], dtype=float)
        style = styles.get(
            method,
            {
                "color": "tab:red" if method_index == 1 else f"C{method_index}",
                "marker": "o",
                "linestyle": "--",
            },
        )
        label = str(group[0]["method_label"])
        axis.fill_between(
            x,
            np.maximum(0.0, mean - std),
            mean + std,
            color=style["color"],
            alpha=0.12,
            linewidth=0,
        )
        axis.errorbar(
            x,
            mean,
            yerr=std,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.1,
            markersize=4.5,
            capsize=3,
        )

    axis.axhline(0.0, color="0.4", linestyle=":", linewidth=1.0)
    axis.set_xlabel(r"$n_{\rm live}$")
    axis.set_ylabel("Classifier JSD to reference [nats]")
    axis.grid(True, which="major", linestyle=":", alpha=0.35)
    axis.minorticks_on()
    axis.tick_params(direction="in", top=True, right=True)
    axis.legend(loc="best", frameon=True)

    png_path = output_dir / "posterior_jsd_to_reference_vs_nlive.png"
    pdf_path = output_dir / "posterior_jsd_to_reference_vs_nlive.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return png_path, pdf_path


def plot_kl_summary(
    *,
    summaries: list[dict[str, Any]],
    output_dir: Path,
    show: bool,
    reference: str = "prior",
) -> tuple[Path, Path] | None:
    """Plot physical posterior information relative to the prior or fitted q."""
    if reference not in ("prior", "proposal"):
        raise ValueError("reference must be prior or proposal")
    prefix = "kl" if reference == "prior" else "kl_proposal"
    import matplotlib.pyplot as plt

    usable = [
        row
        for row in summaries
        if math.isfinite(finite_float(row.get(f"{prefix}_mean")))
    ]
    if not usable:
        return None

    methods = sorted(
        {str(row["method"]) for row in usable},
        key=lambda method: METHOD_ORDER.get(method, 99),
    )
    styles = {
        "dynesty_rwalk": {"color": "black", "marker": "o", "linestyle": "-"},
    }

    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    for method_index, method in enumerate(methods):
        group = sorted(
            (row for row in usable if row["method"] == method),
            key=lambda row: int(row["nlive"]),
        )
        x = np.asarray([row["nlive"] for row in group], dtype=float)
        mean = np.asarray([row[f"{prefix}_mean"] for row in group], dtype=float)
        std = np.asarray([row[f"{prefix}_std"] for row in group], dtype=float)
        style = styles.get(
            method,
            {
                "color": "tab:red" if method_index == 1 else f"C{method_index}",
                "marker": "o",
                "linestyle": "--",
            },
        )
        label = str(group[0]["method_label"])
        axis.fill_between(
            x,
            mean - std,
            mean + std,
            color=style["color"],
            alpha=0.12,
            linewidth=0,
        )
        axis.errorbar(
            x,
            mean,
            yerr=std,
            label=label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.1,
            markersize=4.5,
            capsize=3,
        )

    axis.set_xlabel(r"$n_{\rm live}$")
    axis.set_ylabel(
        r"$D_{\rm KL}(p\Vert\pi)$ [nats]"
        if reference == "prior"
        else r"$D_{\rm KL}(p\Vert q)$ [nats]"
    )
    axis.grid(True, which="major", linestyle=":", alpha=0.35)
    axis.minorticks_on()
    axis.tick_params(direction="in", top=True, right=True)
    axis.legend(loc="best", frameon=True)

    png_path = output_dir / f"posterior_{reference}_kl_vs_nlive.png"
    pdf_path = output_dir / f"posterior_{reference}_kl_vs_nlive.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return png_path, pdf_path


def print_summary(summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        print("No successful runs were available for the summary.")
        return
    print("\nAggregate results")
    print("-" * 132)
    print(
        f"{'method':<22} {'nlive':>7} {'runs':>7} "
        f"{'mean logZ':>13} {'std':>10} {'bias':>10} "
        f"{'KL':>9} {'JSD-ref':>9} {'mean ncall':>15} {'runtime [s]':>14}"
    )
    print("-" * 132)
    for row in summaries:
        print(
            f"{row['method_label']:<22} "
            f"{int(row['nlive']):>7d} "
            f"{int(row['n_success']):>3d}/{int(row['n_requested']):<3d} "
            f"{float(row['logz_mean']):>13.5f} "
            f"{float(row['logz_std']):>10.5f} "
            f"{float(row['bias']):>10.5f} "
            f"{float(row['kl_mean']):>9.4f} "
            f"{float(row['jsd_mean']):>9.5f} "
            f"{float(row['ncall_plot_mean']):>15.1f} "
            f"{float(row['runtime_mean_s']):>14.1f}"
        )
    print("-" * 132)


def print_incomplete_summary(
    *,
    rows: dict[tuple[str, int, int], dict[str, str]],
    nlive_values: list[int],
    repeats: int,
) -> None:
    """Make excluded partial runs visible in terminal benchmark output."""
    incomplete: dict[tuple[str, int], list[str]] = {}
    labels: dict[tuple[str, int], str] = {}
    for row in rows.values():
        nlive = integer_or_zero(row["nlive"])
        repeat = integer_or_zero(row["repeat"])
        if nlive not in nlive_values or repeat < 0 or repeat >= repeats:
            continue
        if row.get("status") == "success":
            continue
        key = (row["method"], nlive)
        labels[key] = row["method_label"]
        reason = row.get("termination_reason") or row.get("message") or "unknown"
        incomplete.setdefault(key, []).append(reason)
    if not incomplete:
        return
    print("\nExcluded incomplete/failed runs")
    for key, reasons in sorted(
        incomplete.items(),
        key=lambda item: (item[0][1], METHOD_ORDER.get(item[0][0], 99)),
    ):
        counts: dict[str, int] = {}
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
        rendered_reasons = ", ".join(
            f"{reason} ({count})" for reason, count in sorted(counts.items())
        )
        print(f"  {labels[key]}, nlive={key[1]}: {rendered_reasons}")


_PRESENTATION_ARGUMENTS = frozenset(
    {
        "output_dir",
        "overwrite",
        "plot_only",
        "aggregate_from",
        "reference_only",
        "reference_cache_dir",
        "progress",
        "resume",
        "show",
        "linear_ncall_axis",
        "ncall_metric",
        "nlive",
    }
)


def source_digest() -> str:
    """Prevent resume from mixing results across changed benchmark/API code."""
    digest = hashlib.sha256()
    paths = [
        Path(__file__),
        *sorted((Path(__file__).resolve().parents[1] / "src" / "nismo").glob("*.py")),
    ]
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def reference_fingerprint(args: argparse.Namespace) -> str:
    keys = (
        "ndim",
        "prior_half_width",
        "shell_width",
        "shell_radius",
        "center_offset",
        "seed",
        "reference_nlive",
        "reference_dlogz",
        "dynesty_bound",
        "dynesty_walks",
        "dynesty_facc",
    )
    payload = {key: getattr(args, key) for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def benchmark_fingerprint(args: argparse.Namespace) -> str:
    """Return a stable identity for raw samples and training caches.

    Grid and presentation arguments are deliberately omitted so a compatible
    campaign can add live-point values without mixing numerical
    settings from another experiment.
    """
    payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in _PRESENTATION_ARGUMENTS
    }
    payload["source_digest"] = source_digest()
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_resume_config(
    *,
    output_dir: Path,
    fingerprint: str,
) -> None:
    """Report changed settings while allowing resume with the current inputs."""
    config_path = output_dir / "benchmark_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            "cannot safely resume without benchmark_config.json; use a new "
            "output directory or --overwrite"
        )
    with config_path.open(encoding="utf-8") as stream:
        previous = json.load(stream)
    if previous.get("run_fingerprint") != fingerprint:
        print(
            "WARNING: benchmark configuration does not match this output directory; "
            "bypassing the fingerprint check and resuming with the current inputs. "
            "Existing successful runs will be retained, so results may combine "
            "different configurations.",
            file=sys.stderr,
        )


def save_config(
    *,
    args: argparse.Namespace,
    true_logz: float,
    output_dir: Path,
    fingerprint: str,
) -> None:
    config = {
        "created_utc": utc_now(),
        "command": " ".join(sys.argv),
        "run_fingerprint": fingerprint,
        "true_logz": true_logz,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "source_digest": source_digest(),
        "sampler_source": str(Path(__file__).resolve().parents[1] / "src" / "nismo"),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "matplotlib": package_version("matplotlib"),
            "dynesty": package_version("dynesty"),
            "nismo": package_version("nismo"),
            "morphZ": package_version("morphZ"),
            "scikit-learn": package_version("scikit-learn"),
        },
        "design": {
            "proposal_training": (
                "One pilot Dynesty rwalk posterior per nlive; the pilot is also "
                "Dynesty repeat 0. Only this one Dynesty seed supplies training; "
                "all NISMO repeats at that nlive reuse one fixed Morph proposal "
                "fitted once from its thinned equal-weight posterior, with distinct "
                "NISMO sampling seeds. Other Dynesty repeats and the diagnostic "
                "reference are never used for proposal training."
            ),
            "logz_error_bars": "Empirical sample standard deviation across repeats.",
            "ncall_error_bars": "Empirical sample standard deviation across repeats.",
            "ncall_default": args.ncall_metric,
            "posterior_prior_kl": (
                "KL(posterior || prior) = E_p[log L] - log Z, computed from "
                "each sampler's native posterior quadrature weights."
            ),
            "posterior_storage": (
                "Only Dynesty pilot repeat 0 is exported per nlive. Repeated Dynesty "
                "and NISMO posteriors are used in memory for diagnostics and discarded. "
                "One shared diagnostic reference posterior is cached separately."
            ),
            "posterior_proposal_kl": "NIS physical posterior || fitted proposal q; NISResult.information.",
            "posterior_reference_jsd": (
                "Classifier-estimated JSD in nats between each run posterior and "
                "a cached high-accuracy Dynesty reference posterior. Equal class "
                "sizes and cross-validated held-out log-loss are used."
            ),
            "reference_nlive": args.reference_nlive,
            "reference_dlogz": args.reference_dlogz,
            "jsd_reference_samples": args.jsd_samples,
            "jsd_cv_folds": args.jsd_cv_folds,
        },
    }
    path = output_dir / "benchmark_config.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, sort_keys=True)


def cache_paths(output_dir: Path, nlive: int) -> tuple[Path, Path]:
    return (
        output_dir / f"training_posterior_nlive_{nlive}.npz",
        output_dir / f"training_posterior_nlive_{nlive}.json",
    )


def load_training_cache(
    output_dir: Path,
    nlive: int,
    fingerprint: str,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    samples_path, metadata_path = cache_paths(output_dir, nlive)
    if not samples_path.exists() or not metadata_path.exists():
        return None
    with np.load(samples_path) as data:
        posterior = np.asarray(data["posterior_samples"], dtype=float)
    with metadata_path.open("r", encoding="utf-8") as stream:
        cache_metadata = json.load(stream)
    if cache_metadata.get("run_fingerprint") != fingerprint:
        return None
    return posterior, cache_metadata


def save_training_cache(
    *,
    output_dir: Path,
    nlive: int,
    posterior: np.ndarray,
    pilot_row: dict[str, Any],
    fingerprint: str,
) -> None:
    samples_path, metadata_path = cache_paths(output_dir, nlive)
    np.savez_compressed(
        samples_path,
        posterior_samples=np.asarray(posterior, dtype=float),
    )
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "nlive": nlive,
                "created_utc": utc_now(),
                "run_fingerprint": fingerprint,
                "pilot_row": normalize_row(pilot_row),
                "posterior_shape": list(posterior.shape),
            },
            stream,
            indent=2,
            sort_keys=True,
        )


def reference_cache_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "reference_posterior_dynesty.npz",
        output_dir / "reference_posterior_dynesty.json",
    )


def load_reference_cache(
    output_dir: Path,
    fingerprint: str,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    samples_path, metadata_path = reference_cache_paths(output_dir)
    if not samples_path.exists() or not metadata_path.exists():
        return None
    with np.load(samples_path) as data:
        posterior = np.asarray(data["posterior_samples"], dtype=float)
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata_payload = json.load(stream)
    if metadata_payload.get("run_fingerprint") != fingerprint:
        return None
    return posterior, metadata_payload


def save_reference_cache(
    *,
    output_dir: Path,
    posterior: np.ndarray,
    statistics: dict[str, Any],
    reference_nlive: int,
    reference_dlogz: float,
    reference_seed: int,
    fingerprint: str,
) -> None:
    samples_path, metadata_path = reference_cache_paths(output_dir)
    np.savez_compressed(
        samples_path,
        posterior_samples=np.asarray(posterior, dtype=float),
    )
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "created_utc": utc_now(),
                "run_fingerprint": fingerprint,
                "nlive": int(reference_nlive),
                "dlogz": float(reference_dlogz),
                "seed": int(reference_seed),
                "posterior_shape": list(np.asarray(posterior).shape),
                "logz": float(statistics["logz"]),
                "logzerr": float(statistics["logzerr"]),
                "kl_posterior_prior": float(statistics["kl_posterior_prior"]),
                "ncall": int(statistics["ncall"]),
                "runtime_s": float(statistics["runtime_s"]),
            },
            stream,
            indent=2,
            sort_keys=True,
        )


def resolve_true_logz(args: argparse.Namespace) -> float:
    if args.true_logz is not None:
        if not math.isfinite(args.true_logz):
            raise ValueError("--true-logz must be finite")
        return float(args.true_logz)
    geometry = (
        args.prior_half_width,
        args.shell_width,
        args.shell_radius,
        args.center_offset,
    )
    if geometry != (6.0, 0.1, 2.0, 3.5):
        raise ValueError("nondefault shell geometry requires --true-logz")
    if args.ndim in TRUE_LOGZ_BY_DIMENSION:
        return TRUE_LOGZ_BY_DIMENSION[args.ndim]
    raise ValueError(
        f"No built-in reference logZ is available for ndim={args.ndim}. "
        "Pass --true-logz explicitly."
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.repeats < 1:
        raise ValueError("--repeats must be at least one")
    if not args.nlive or any(value < 4 for value in args.nlive):
        raise ValueError("all --nlive values must be integers >= 4")
    if len(set(args.nlive)) != len(args.nlive):
        raise ValueError("--nlive values must be unique")
    if args.dlogz <= 0.0:
        raise ValueError("--dlogz must be positive")
    if args.training_thin < 1:
        raise ValueError("--training-thin must be at least one")
    if args.max_training_samples < 0:
        raise ValueError("--max-training-samples cannot be negative")
    if args.reference_nlive < 2:
        raise ValueError("--reference-nlive must be at least two")
    if args.reference_dlogz <= 0.0:
        raise ValueError("--reference-dlogz must be positive")
    if args.jsd_samples < 50:
        raise ValueError("--jsd-samples must be at least 50")
    if args.jsd_cv_folds < 2:
        raise ValueError("--jsd-cv-folds must be at least two")
    if args.jsd_classifier_max_iter < 1:
        raise ValueError("--jsd-classifier-max-iter must be positive")
    if args.ndim < 1 or args.seed < 0:
        raise ValueError("ndim must be positive and seed nonnegative")
    if args.max_iterations < 1 or args.de_retries < 0:
        raise ValueError("max-iterations must be positive; de-retries nonnegative")
    if args.walk_n_steps is not None and args.walk_n_steps < 1:
        raise ValueError("walk-n-steps must be positive")
    from nismo.moves import MoveWeights, validate_stretch_scale

    weights = MoveWeights.resolve(
        dict(zip(("de", "stretch", "rwalk"), args.move_weights))
    )
    validate_stretch_scale(args.stretch_scale)
    if (
        weights.stretch
        and not weights.de
        and not weights.rwalk
        and min(args.nlive) < args.ndim + 3
    ):
        raise ValueError("stretch-only requires nlive >= ndim + 3")
    if not math.isfinite(args.bandwidth_scale) or args.bandwidth_scale <= 0:
        raise ValueError("bandwidth-scale must be finite and positive")
    if args.bw is not None and (
        not math.isfinite(args.bw) or args.bw <= 0 or args.bandwidth_scale != 1.0
    ):
        raise ValueError("bw must be positive and cannot combine with bandwidth-scale")
    if args.morph_batch_size < 1 or (
        args.morph_phase and args.morph_batch_size < max(args.nlive)
    ):
        raise ValueError(
            "morph-batch-size must be positive and >= nlive in morph phase"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Repeated Dynesty rwalk versus NISMO benchmark on the "
            "twin Gaussian-shell problem."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--nlive",
        type=int,
        nargs="+",
        default=[50, 100, 200, 300, 400, 500],
        help="Live-point values to benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=100,
        help="Independent runs of each method per nlive.",
    )
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--ndim", type=int, default=30)
    parser.add_argument("--prior-half-width", type=float, default=6.0)
    parser.add_argument("--shell-width", type=float, default=0.1)
    parser.add_argument("--shell-radius", type=float, default=2.0)
    parser.add_argument("--center-offset", type=float, default=3.5)
    parser.add_argument(
        "--true-logz",
        type=float,
        default=None,
        help=(
            "Reference log evidence. If omitted, the built-in literature value "
            "for ndim=10, 20, or 30 is used."
        ),
    )
    parser.add_argument(
        "--dlogz",
        type=float,
        default=0.1,
        help="Common stopping tolerance passed to both samplers.",
    )

    parser.add_argument(
        "--dynesty-bound",
        choices=("none", "single", "multi", "balls", "cubes"),
        default="multi",
    )
    parser.add_argument(
        "--dynesty-walks",
        type=int,
        default=None,
        help="Optional explicit Dynesty rwalk length.",
    )
    parser.add_argument("--dynesty-facc", type=float, default=0.5)

    parser.add_argument("--bandwidth-scale", type=float, default=1.0)
    parser.add_argument(
        "--bw",
        type=float,
        default=None,
        help="Fixed positive KDE factor; otherwise Silverman bandwidth.",
    )
    parser.add_argument(
        "--training-thin",
        type=int,
        default=5,
        help="Use posterior_samples[::training_thin], as in the notebook.",
    )
    parser.add_argument(
        "--max-training-samples",
        type=int,
        default=0,
        help="Optional cap after thinning; zero means no cap.",
    )

    parser.add_argument(
        "--move-weights",
        nargs=3,
        type=float,
        default=[0.7, 0.0, 0.3],
        metavar=("DE", "STRETCH", "RWALK"),
    )
    parser.add_argument("--walk-n-steps", type=int, default=None)
    parser.add_argument(
        "--de-adapt", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--move-adapt", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--de-retries", type=int, default=3)
    parser.add_argument("--stretch-scale", type=float, default=1.3)
    parser.add_argument(
        "--morph-phase", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--morph-batch-size", type=int, default=300_000)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Build/cache the reference posterior, then stop.",
    )
    parser.add_argument(
        "--reference-cache-dir",
        type=Path,
        help="Read-only reference prepared with --reference-only.",
    )

    parser.add_argument(
        "--reference-nlive",
        type=int,
        default=1000,
        help="Live points for the cached high-accuracy Dynesty reference posterior.",
    )
    parser.add_argument(
        "--reference-dlogz",
        type=float,
        default=0.01,
        help="Stopping tolerance for the Dynesty reference posterior.",
    )
    parser.add_argument(
        "--jsd-samples",
        type=int,
        default=3000,
        help="Maximum samples from each posterior used in classifier JSD.",
    )
    parser.add_argument(
        "--jsd-cv-folds",
        type=int,
        default=3,
        help="Stratified cross-validation folds for classifier JSD.",
    )
    parser.add_argument(
        "--jsd-classifier-max-iter",
        type=int,
        default=100,
        help="Maximum HistGradientBoosting iterations per JSD CV fold.",
    )

    parser.add_argument(
        "--ncall-metric",
        choices=("direct", "amortized", "cold-start"),
        default="direct",
        help="Call-count definition used in the lower panel.",
    )
    parser.add_argument(
        "--linear-ncall-axis",
        action="store_true",
        help="Use a linear rather than logarithmic likelihood-call axis.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gaussian_shell_benchmark"),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse successful rows and compatible cached pilot posterior samples. "
            "Configuration fingerprint mismatches warn and continue with current inputs."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory before starting.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Read the existing raw CSV and regenerate summary/plots only.",
    )
    parser.add_argument(
        "--aggregate-from",
        type=Path,
        help="Read per-nlive job folders for --ndim and plot without sampling.",
    )
    parser.add_argument("--show", action="store_true")
    return parser


def load_job_rows(
    root: Path, *, ndim: int, repeats: int, true_logz: float, requested_nlive: set[int]
) -> dict:
    dimension_dir = root / f"d{ndim}"
    if not dimension_dir.is_dir():
        raise FileNotFoundError(f"missing dimension directory: {dimension_dir}")
    merged = {}
    fingerprint = None
    for nlive in sorted(requested_nlive):
        directory = dimension_dir / f"n{nlive}"
        with (directory / "benchmark_config.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        settings = config["arguments"]
        if (
            settings["ndim"] != ndim
            or settings["repeats"] != repeats
            or config["true_logz"] != true_logz
            or settings["nlive"] != [nlive]
        ):
            raise ValueError(
                f"incompatible dimension/repeats/evidence/nlive in {directory}"
            )
        current = config["run_fingerprint"]
        if fingerprint is not None and fingerprint != current:
            raise ValueError(
                "cannot aggregate jobs with different numerical settings or source"
            )
        fingerprint = current
        rows = read_raw_rows(directory / "raw_runs.csv")
        if not rows:
            raise ValueError(f"no saved rows in {directory}")
        for key, row in rows.items():
            if key in merged or key[1] != nlive:
                raise ValueError(f"duplicate or misplaced row in {directory}: {key}")
            merged[key] = row
    return merged


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    true_logz = resolve_true_logz(args)

    output_dir = args.output_dir.expanduser().resolve()
    fingerprint = benchmark_fingerprint(args)
    if (
        args.overwrite
        and output_dir.exists()
        and not (args.plot_only or args.aggregate_from)
    ):
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_path = output_dir / "raw_runs.csv"
    summary_path = output_dir / "summary.csv"
    rows = read_raw_rows(raw_path)

    if args.aggregate_from:
        source_root = args.aggregate_from.expanduser().resolve()
        job_dirs = [
            (source_root / f"d{args.ndim}" / f"n{n}").resolve() for n in args.nlive
        ]
        if output_dir == source_root or any(
            output_dir == job or job in output_dir.parents for job in job_dirs
        ):
            raise ValueError("use a separate summary output directory")
        rows = load_job_rows(
            source_root,
            ndim=args.ndim,
            repeats=args.repeats,
            true_logz=true_logz,
            requested_nlive=set(args.nlive),
        )
        write_raw_rows(raw_path, rows)
        (output_dir / "aggregation.json").write_text(
            json.dumps(
                {
                    "source": str(source_root),
                    "ndim": args.ndim,
                    "repeats": args.repeats,
                    "nlive": args.nlive,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.plot_only or args.aggregate_from:
        if not raw_path.exists():
            raise FileNotFoundError(
                f"--plot-only requested, but {raw_path} does not exist"
            )
        summaries = summarize_rows(
            rows=rows,
            repeats=args.repeats,
            ncall_metric=args.ncall_metric,
            summary_path=summary_path,
            requested_nlive=set(args.nlive),
        )
        png_path, pdf_path = plot_summary(
            summaries=summaries,
            true_logz=true_logz,
            ncall_metric=args.ncall_metric,
            logarithmic_ncall_axis=not args.linear_ncall_axis,
            output_dir=output_dir,
            show=args.show,
        )
        jsd_paths = plot_jsd_summary(
            summaries=summaries,
            output_dir=output_dir,
            show=args.show,
        )
        kl_paths = plot_kl_summary(
            summaries=summaries,
            output_dir=output_dir,
            show=args.show,
        )
        plot_kl_summary(
            summaries=summaries,
            output_dir=output_dir,
            show=args.show,
            reference="proposal",
        )
        print_summary(summaries)
        print_incomplete_summary(
            rows=rows,
            nlive_values=args.nlive,
            repeats=args.repeats,
        )
        print(f"\nSaved summary: {summary_path}")
        print(f"Saved plots:   {png_path} and {pdf_path}")
        if jsd_paths is not None:
            print(f"Saved JSD-ref: {jsd_paths[0]} and {jsd_paths[1]}")
        else:
            print("Saved JSD-ref: unavailable (raw rows do not contain JSD values)")
        if kl_paths is not None:
            print(f"Saved KL:      {kl_paths[0]} and {kl_paths[1]}")
        return 0

    if not args.reference_only:
        check_morph_environment()

    if raw_path.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"{raw_path} already exists. Use --resume or --overwrite."
        )
    if raw_path.exists() and args.resume:
        validate_resume_config(output_dir=output_dir, fingerprint=fingerprint)

    save_config(
        args=args,
        true_logz=true_logz,
        output_dir=output_dir,
        fingerprint=fingerprint,
    )

    model = TwinGaussianShell(
        ndim=args.ndim,
        prior_half_width=args.prior_half_width,
        shell_width=args.shell_width,
        shell_radius=args.shell_radius,
        center_offset=args.center_offset,
    )
    nismo_model = build_nismo_model(model)
    nismo_method = "nismo"
    nismo_label = "nismo (fixed Morph, mixed walk)"

    print(f"Twin Gaussian shell: ndim={args.ndim}, reference logZ={true_logz:.3f}")
    print(
        f"Grid: nlive={args.nlive}, repeats={args.repeats}; "
        f"nismo move weights={args.move_weights}"
    )
    print(f"Incremental results: {raw_path}")
    reference_seed = deterministic_seed(
        args.seed,
        method_code=9,
        nlive=args.reference_nlive,
        repeat=0,
    )
    reference_dir = args.reference_cache_dir or output_dir
    reference_id = reference_fingerprint(args)
    cached_reference = (
        load_reference_cache(reference_dir, reference_id)
        if args.resume or args.reference_cache_dir
        else None
    )
    if args.reference_cache_dir and cached_reference is None:
        raise ValueError(
            "shared reference cache missing or incompatible; prepare it first"
        )
    if cached_reference is not None:
        reference_posterior, reference_metadata = cached_reference
        print(
            "Loaded cached Dynesty reference posterior: "
            f"nlive={reference_metadata['nlive']}, "
            f"shape={tuple(reference_posterior.shape)}"
        )
    else:
        print(
            "Building Dynesty reference posterior: "
            f"nlive={args.reference_nlive}, dlogz={args.reference_dlogz}, "
            f"seed={reference_seed}"
        )
        reference_statistics, reference_posterior = run_dynesty(
            model=model,
            nlive=args.reference_nlive,
            seed=reference_seed,
            dlogz=args.reference_dlogz,
            bound=args.dynesty_bound,
            walks=args.dynesty_walks,
            facc=args.dynesty_facc,
            progress=args.progress,
            collect_posterior=True,
        )
        if reference_posterior is None:
            raise RuntimeError("reference Dynesty run did not return posterior samples")
        save_reference_cache(
            output_dir=output_dir,
            posterior=reference_posterior,
            statistics=reference_statistics,
            reference_nlive=args.reference_nlive,
            reference_dlogz=args.reference_dlogz,
            reference_seed=reference_seed,
            fingerprint=reference_id,
        )
        print(
            f"  reference logZ={reference_statistics['logz']:.5f} ± "
            f"{reference_statistics['logzerr']:.5f}; "
            f"KL={reference_statistics['kl_posterior_prior']:.4f}; "
            f"ncall={reference_statistics['ncall']:,}"
        )

    if args.reference_only:
        return 0

    def diagnostic_jsd(
        samples: np.ndarray,
        nlive_value: int,
        repeat_value: int,
    ) -> tuple[float, int]:
        diagnostic_seed = deterministic_seed(
            args.seed,
            method_code=7,
            nlive=nlive_value,
            repeat=repeat_value,
        )
        sample_count = min(
            len(samples),
            len(reference_posterior),
            args.jsd_samples,
        )
        value = classifier_jsd_to_reference(
            posterior_samples=samples,
            reference_samples=reference_posterior,
            seed=diagnostic_seed,
            max_samples=args.jsd_samples,
            cv_folds=args.jsd_cv_folds,
            classifier_max_iter=args.jsd_classifier_max_iter,
        )
        return value, int(sample_count)

    for nlive in args.nlive:
        print(f"\n{'=' * 72}\nnlive = {nlive}\n{'=' * 72}")

        cached = load_training_cache(output_dir, nlive, fingerprint)
        posterior: np.ndarray | None = None
        cache_metadata: dict[str, Any] | None = None

        if cached is not None:
            posterior, cache_metadata = cached
            pilot_row = cache_metadata.get("pilot_row")
            if pilot_row and not is_successful(rows, "dynesty_rwalk", nlive, 0):
                upsert_row(rows, pilot_row, raw_path)
            print(f"Loaded cached pilot posterior with shape {tuple(posterior.shape)}")

        if posterior is None:
            pilot_seed = deterministic_seed(
                args.seed,
                method_code=1,
                nlive=nlive,
                repeat=0,
            )
            print(
                f"[Dynesty rwalk] nlive={nlive}, repeat=1/{args.repeats}, "
                f"seed={pilot_seed} (pilot for Morph)"
            )
            try:
                statistics, posterior = run_dynesty(
                    model=model,
                    nlive=nlive,
                    seed=pilot_seed,
                    dlogz=args.dlogz,
                    bound=args.dynesty_bound,
                    walks=args.dynesty_walks,
                    facc=args.dynesty_facc,
                    progress=args.progress,
                    collect_posterior=True,
                    result_dir=output_dir / f"nlive_{nlive}" / "repeat_0" / "dynesty",
                )
                if posterior is None:
                    raise RuntimeError("Dynesty pilot did not return posterior samples")
                jsd_to_reference, jsd_sample_count = diagnostic_jsd(posterior, nlive, 0)
                pilot_row = make_success_row(
                    method="dynesty_rwalk",
                    method_label="Dynesty (rwalk)",
                    nlive=nlive,
                    repeat=0,
                    seed=pilot_seed,
                    logz=statistics["logz"],
                    logzerr=statistics["logzerr"],
                    true_logz=true_logz,
                    ncall_direct=statistics["ncall"],
                    ncall_training=0,
                    ncall_amortized=statistics["ncall"],
                    ncall_cold_start=statistics["ncall"],
                    niter=statistics["niter"],
                    nproposals=0,
                    runtime_s=statistics["runtime_s"],
                    kl_posterior_prior=statistics["kl_posterior_prior"],
                    jsd_to_reference=jsd_to_reference,
                    jsd_reference_samples=jsd_sample_count,
                    reference_nlive=args.reference_nlive,
                    termination_reason="dlogz",
                )
                upsert_row(rows, pilot_row, raw_path)
                save_training_cache(
                    output_dir=output_dir,
                    nlive=nlive,
                    posterior=posterior,
                    pilot_row=pilot_row,
                    fingerprint=fingerprint,
                )
                cache_metadata = {"pilot_row": normalize_row(pilot_row)}
                print(
                    f"  logZ={statistics['logz']:.5f} ± "
                    f"{statistics['logzerr']:.5f}; "
                    f"KL={statistics['kl_posterior_prior']:.4f}; "
                    f"JSD-ref={jsd_to_reference:.5f}; "
                    f"ncall={statistics['ncall']:,}"
                )
            except Exception as error:
                failure = make_failure_row(
                    method="dynesty_rwalk",
                    method_label="Dynesty (rwalk)",
                    nlive=nlive,
                    repeat=0,
                    seed=pilot_seed,
                    true_logz=true_logz,
                    error=error,
                )
                upsert_row(rows, failure, raw_path)
                print(f"  FAILED: {failure['message']}", file=sys.stderr)
                posterior = None

        # Complete the remaining independent Dynesty repeats.
        for repeat in range(1, args.repeats):
            if args.resume and is_successful(rows, "dynesty_rwalk", nlive, repeat):
                print(
                    f"[Dynesty rwalk] nlive={nlive}, "
                    f"repeat={repeat + 1}/{args.repeats}: cached"
                )
                continue
            seed = deterministic_seed(
                args.seed,
                method_code=1,
                nlive=nlive,
                repeat=repeat,
            )
            print(
                f"[Dynesty rwalk] nlive={nlive}, "
                f"repeat={repeat + 1}/{args.repeats}, seed={seed}"
            )
            try:
                statistics, run_posterior = run_dynesty(
                    model=model,
                    nlive=nlive,
                    seed=seed,
                    dlogz=args.dlogz,
                    bound=args.dynesty_bound,
                    walks=args.dynesty_walks,
                    facc=args.dynesty_facc,
                    progress=args.progress,
                    collect_posterior=True,
                )
                if run_posterior is None:
                    raise RuntimeError("Dynesty run did not return posterior samples")
                jsd_to_reference, jsd_sample_count = diagnostic_jsd(
                    run_posterior, nlive, repeat
                )
                row = make_success_row(
                    method="dynesty_rwalk",
                    method_label="Dynesty (rwalk)",
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    logz=statistics["logz"],
                    logzerr=statistics["logzerr"],
                    true_logz=true_logz,
                    ncall_direct=statistics["ncall"],
                    ncall_training=0,
                    ncall_amortized=statistics["ncall"],
                    ncall_cold_start=statistics["ncall"],
                    niter=statistics["niter"],
                    nproposals=0,
                    runtime_s=statistics["runtime_s"],
                    kl_posterior_prior=statistics["kl_posterior_prior"],
                    jsd_to_reference=jsd_to_reference,
                    jsd_reference_samples=jsd_sample_count,
                    reference_nlive=args.reference_nlive,
                    termination_reason="dlogz",
                )
                upsert_row(rows, row, raw_path)
                print(
                    f"  logZ={statistics['logz']:.5f} ± "
                    f"{statistics['logzerr']:.5f}; "
                    f"KL={statistics['kl_posterior_prior']:.4f}; "
                    f"JSD-ref={jsd_to_reference:.5f}; "
                    f"ncall={statistics['ncall']:,}"
                )
            except Exception as error:
                failure = make_failure_row(
                    method="dynesty_rwalk",
                    method_label="Dynesty (rwalk)",
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    true_logz=true_logz,
                    error=error,
                )
                upsert_row(rows, failure, raw_path)
                print(f"  FAILED: {failure['message']}", file=sys.stderr)

        if posterior is None or cache_metadata is None:
            reason = "NISMO skipped because the pilot Dynesty posterior was unavailable"
            print(reason, file=sys.stderr)
            for repeat in range(args.repeats):
                seed = deterministic_seed(
                    args.seed,
                    method_code=2,
                    nlive=nlive,
                    repeat=repeat,
                )
                failure = make_failure_row(
                    method=nismo_method,
                    method_label=nismo_label,
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    true_logz=true_logz,
                    error=reason,
                    termination_reason="missing_training_posterior",
                )
                upsert_row(rows, failure, raw_path)
            continue

        pilot_row = cache_metadata["pilot_row"]
        pilot_ncall = integer_or_zero(pilot_row["ncall_direct"])
        pilot_seed = integer_or_zero(pilot_row["seed"])

        try:
            training_seed = deterministic_seed(
                args.seed,
                method_code=3,
                nlive=nlive,
                repeat=0,
            )
            training_samples = prepare_training_samples(
                posterior,
                thin=args.training_thin,
                max_samples=args.max_training_samples,
                seed=training_seed,
            )
            print(
                f"Fitting Morph proposal from {len(training_samples):,} "
                f"training samples..."
            )
            importance_proposal, proposal_fit_time_s = fit_morph_proposal(
                nismo_model=nismo_model,
                training_samples=training_samples,
                seed=training_seed,
                bandwidth_scale=args.bandwidth_scale,
                bw=args.bw,
            )
            print(f"  Morph fit completed in {proposal_fit_time_s:.1f} s")
        except Exception as error:
            reason = "".join(
                traceback.format_exception_only(type(error), error)
            ).strip()
            print(f"Morph fitting FAILED: {reason}", file=sys.stderr)
            for repeat in range(args.repeats):
                seed = deterministic_seed(
                    args.seed,
                    method_code=2,
                    nlive=nlive,
                    repeat=repeat,
                )
                failure = make_failure_row(
                    method=nismo_method,
                    method_label=nismo_label,
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    true_logz=true_logz,
                    error=error,
                    termination_reason="morph_fit_failed",
                )
                upsert_row(rows, failure, raw_path)
            continue

        for repeat in range(args.repeats):
            if args.resume and is_successful(rows, nismo_method, nlive, repeat):
                print(
                    f"[{nismo_label}] nlive={nlive}, "
                    f"repeat={repeat + 1}/{args.repeats}: cached"
                )
                continue

            seed = deterministic_seed(
                args.seed,
                method_code=2,
                nlive=nlive,
                repeat=repeat,
            )
            print(
                f"[{nismo_label}] nlive={nlive}, "
                f"repeat={repeat + 1}/{args.repeats}, seed={seed}"
            )
            try:
                statistics, run_posterior = run_nismo(
                    nismo_model=nismo_model,
                    importance_proposal=importance_proposal,
                    nlive=nlive,
                    seed=seed,
                    dlogz=args.dlogz,
                    max_iterations=args.max_iterations,
                    progress=args.progress,
                    move_weights=dict(
                        zip(("de", "stretch", "rwalk"), args.move_weights)
                    ),
                    walk_n_steps=args.walk_n_steps,
                    de_adapt=args.de_adapt,
                    move_adapt=args.move_adapt,
                    de_retries=args.de_retries,
                    stretch_scale=args.stretch_scale,
                    morph_phase=args.morph_phase,
                    morph_batch_size=args.morph_batch_size,
                    posterior_samples=max(5000, args.jsd_samples),
                    collect_posterior=True,
                )
                if run_posterior is None:
                    raise RuntimeError("NISMO run did not return posterior samples")
                jsd_to_reference, jsd_sample_count = diagnostic_jsd(
                    run_posterior, nlive, repeat
                )
                direct = int(statistics["ncall"])
                status = "success" if statistics["success"] else "incomplete"
                warning_message = " | ".join(statistics["warnings"])
                row = make_success_row(
                    method=nismo_method,
                    method_label=nismo_label,
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    logz=statistics["logz"],
                    logzerr=statistics["logzerr"],
                    true_logz=true_logz,
                    ncall_direct=direct,
                    ncall_training=pilot_ncall,
                    ncall_amortized=direct + pilot_ncall / args.repeats,
                    ncall_cold_start=direct + pilot_ncall,
                    niter=statistics["niter"],
                    nproposals=statistics["nproposals"],
                    runtime_s=statistics["runtime_s"],
                    proposal_fit_time_s=proposal_fit_time_s,
                    n_training_samples=len(training_samples),
                    training_pilot_seed=pilot_seed,
                    training_pilot_repeat=0,
                    kl_posterior_prior=statistics["kl_posterior_prior"],
                    kl_posterior_proposal=statistics["kl_posterior_proposal"],
                    jsd_to_reference=jsd_to_reference,
                    jsd_reference_samples=jsd_sample_count,
                    reference_nlive=args.reference_nlive,
                    termination_reason=statistics["termination_reason"],
                    status=status,
                    message=warning_message,
                )
                upsert_row(rows, row, raw_path)
                print(
                    f"  logZ={statistics['logz']:.5f} ± "
                    f"{statistics['logzerr']:.5f}; "
                    f"KL={statistics['kl_posterior_prior']:.4f}; "
                    f"JSD-ref={jsd_to_reference:.5f}; "
                    f"ncall={direct:,}; "
                    f"termination={statistics['termination_reason']}"
                )
                if not statistics["success"]:
                    print(
                        "  Result saved as incomplete and excluded from "
                        "aggregate statistics.",
                        file=sys.stderr,
                    )
            except Exception as error:
                failure = make_failure_row(
                    method=nismo_method,
                    method_label=nismo_label,
                    nlive=nlive,
                    repeat=repeat,
                    seed=seed,
                    true_logz=true_logz,
                    error=error,
                )
                upsert_row(rows, failure, raw_path)
                print(f"  FAILED: {failure['message']}", file=sys.stderr)

        # Refresh intermediate summaries after every nlive value.
        summarize_rows(
            rows=rows,
            repeats=args.repeats,
            ncall_metric=args.ncall_metric,
            summary_path=summary_path,
            requested_nlive=set(args.nlive),
        )

    summaries = summarize_rows(
        rows=rows,
        repeats=args.repeats,
        ncall_metric=args.ncall_metric,
        summary_path=summary_path,
        requested_nlive=set(args.nlive),
    )
    png_path, pdf_path = plot_summary(
        summaries=summaries,
        true_logz=true_logz,
        ncall_metric=args.ncall_metric,
        logarithmic_ncall_axis=not args.linear_ncall_axis,
        output_dir=output_dir,
        show=args.show,
    )
    jsd_paths = plot_jsd_summary(
        summaries=summaries,
        output_dir=output_dir,
        show=args.show,
    )
    kl_paths = plot_kl_summary(
        summaries=summaries,
        output_dir=output_dir,
        show=args.show,
    )
    plot_kl_summary(
        summaries=summaries, output_dir=output_dir, show=args.show, reference="proposal"
    )
    print_summary(summaries)
    print_incomplete_summary(
        rows=rows,
        nlive_values=args.nlive,
        repeats=args.repeats,
    )
    print(f"\nSaved raw runs: {raw_path}")
    print(f"Saved summary:  {summary_path}")
    print(f"Saved plots:    {png_path} and {pdf_path}")
    if jsd_paths is not None:
        print(f"Saved JSD-ref:  {jsd_paths[0]} and {jsd_paths[1]}")
    if kl_paths is not None:
        print(f"Saved KL:       {kl_paths[0]} and {kl_paths[1]}")
    return (
        0
        if all(
            is_successful(rows, method, nlive, repeat)
            for method in ("dynesty_rwalk", nismo_method)
            for nlive in args.nlive
            for repeat in range(args.repeats)
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
