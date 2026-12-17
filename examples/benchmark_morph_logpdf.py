"""Time Morph density evaluations as dimension and training size change.

Run with the Morph extra installed, for example::

    python examples/benchmark_morph_logpdf.py --output out/morph_logpdf_15d.json

The same independent evaluation points are used for every fit. Reported times
exclude fitting and use the mean across repeated full passes over the points.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from nismo import MorphImportance


def timed_passes(function, repeats):
    function()  # Warm the exact path being measured.
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        durations.append(time.perf_counter() - start)
        if not np.all(np.isfinite(result)):
            raise RuntimeError("nonfinite density in benchmark")
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[100, 300, 1000, 3000, 5000, 10000]
    )
    parser.add_argument("--eval-points", type=int, default=100)
    parser.add_argument("--ndim", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--thin", type=int, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        min(args.sizes) < 3
        or args.eval_points < 1
        or args.repeats < 1
        or args.ndim < 1
        or (args.thin is not None and args.thin < 1)
    ):
        parser.error(
            "sizes must be >= 3; eval-points, repeats, and thin must be positive"
        )

    ndim = args.ndim
    indices = np.arange(ndim)
    covariance = 0.6 ** np.abs(indices[:, None] - indices[None, :])
    rng = np.random.default_rng(args.seed)
    training = rng.multivariate_normal(np.zeros(ndim), covariance, size=max(args.sizes))
    evaluation = rng.multivariate_normal(
        np.zeros(ndim), covariance, size=args.eval_points
    )
    names = tuple(f"x{i}" for i in range(ndim))
    rows = []
    for size in args.sizes:
        start = time.perf_counter()
        importance = MorphImportance.fit(
            training[:size], parameter_names=names, seed=7, thin=args.thin
        )
        fit_seconds = time.perf_counter() - start
        batch = timed_passes(
            lambda importance=importance: importance.log_prob(evaluation), args.repeats
        )
        scalar = timed_passes(
            lambda importance=importance: np.array(
                [importance.log_prob(point) for point in evaluation]
            ),
            args.repeats,
        )
        np.testing.assert_allclose(
            importance.log_prob(evaluation),
            [importance.log_prob(point) for point in evaluation],
            rtol=1e-12,
            atol=1e-12,
        )
        row = {
            "training_samples": size,
            "fitted_samples": importance.metadata["n_training_samples"],
            "fit_seconds": fit_seconds,
            "batch_mean_ms_per_array": 1000 * float(np.mean(batch)),
            "batch_mean_ms_per_point": 1000 * float(np.mean(batch)) / args.eval_points,
            "batch_sd_ms_per_point": 1000
            * float(np.std(batch, ddof=1))
            / args.eval_points
            if args.repeats > 1
            else 0.0,
            "scalar_mean_ms_per_point": 1000
            * float(np.mean(scalar))
            / args.eval_points,
            "scalar_sd_ms_per_point": 1000
            * float(np.std(scalar, ddof=1))
            / args.eval_points
            if args.repeats > 1
            else 0.0,
            "selected_groups": importance.metadata["selected_groups"],
        }
        rows.append(row)
        print(
            json.dumps(
                {key: value for key, value in row.items() if key != "selected_groups"}
            ),
            flush=True,
        )

    result = {
        "description": f"{ndim}D zero-mean Gaussian, AR(1) covariance rho=0.6",
        "ndim": ndim,
        "evaluation_points": args.eval_points,
        "repeats": args.repeats,
        "seed": args.seed,
        "thin": args.thin,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "morph_version": importance.metadata["morph_version"],
        "timing": "perf_counter; mean of repeated passes; fit and warmup excluded",
        "results": rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
