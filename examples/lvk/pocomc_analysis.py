#!/usr/bin/env python3
"""Sample one PP injection with pocoMC using the rslice demo's LVK model.

Run from the repository root after installing ``pocomc`` and the LVK extras::

    python examples/lvk/pocomc_analysis.py 48

The output is written to ``outdir/seed_<index>/pocomc/`` by default.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DEFAULT_SAMPLES = 3000


class BilbyPrior:
    """Expose the sampled Bilby prior to pocoMC without changing its density."""

    def __init__(self, priors, model, seed: int):
        self.priors = priors
        self.model = model
        self.names = tuple(model.parameter_names)
        self.dim = len(self.names)
        self.bounds = np.array(
            [[priors[name].minimum, priors[name].maximum] for name in self.names],
            dtype=float,
        )
        self.rng = np.random.default_rng(seed)

    def rvs(self, size: int = 1) -> np.ndarray:
        uniforms = self.rng.random((size, self.dim))
        return np.array(
            [self.priors.rescale(self.names, row) for row in uniforms],
            dtype=float,
        )

    def logpdf(self, x: np.ndarray) -> float | np.ndarray:
        points = np.asarray(x, dtype=float)
        if points.ndim == 1:
            return float(self.model.log_prior(points))
        if points.ndim == 2 and points.shape[1] == self.dim:
            return np.array([self.model.log_prior(row) for row in points])
        raise ValueError(f"Expected ({self.dim},) or (n, {self.dim}) prior points")


def write_text_results(
    run_dir: Path,
    names,
    samples,
    weights,
    log_likelihood,
    log_prior,
    logz: float,
    logz_err: float,
    n_samples: int = DEFAULT_SAMPLES,
    seed: int = 1234,
) -> None:
    """Write equal-weight posterior rows and evidence from a completed run."""
    samples = np.asarray(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)
    log_likelihood = np.asarray(log_likelihood, dtype=float)
    log_prior = np.asarray(log_prior, dtype=float)
    names = tuple(str(name) for name in names)
    if samples.ndim != 2 or samples.shape[1] != len(names) or not len(samples):
        raise ValueError("posterior samples do not match parameter names")
    arrays = (weights, log_likelihood, log_prior)
    if any(array.shape != (len(samples),) for array in arrays):
        raise ValueError("posterior arrays have inconsistent lengths")
    if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(log_likelihood)):
        raise ValueError("posterior samples or likelihoods are not finite")
    if not np.all(np.isfinite(log_prior)) or not np.isfinite(logz):
        raise ValueError("posterior priors or log evidence are not finite")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("posterior weights must be finite and non-negative")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    # Systematic resampling produces exactly n_samples equally weighted rows.
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    positions = (np.arange(n_samples) + rng.random()) / n_samples
    indices = np.searchsorted(cdf, positions, side="right")
    rng.shuffle(indices)
    log_pdf = log_likelihood[indices] + log_prior[indices] - logz
    table = np.column_stack(
        (samples[indices], log_likelihood[indices], log_prior[indices], log_pdf)
    )
    np.savetxt(
        run_dir / "posterior_samples.txt",
        table,
        fmt="%.17g",
        header=(
            "Equal-weight posterior; "
            "log_pdf = log_likelihood + log_prior - log_evidence\n"
            + " ".join((*names, "log_likelihood", "log_prior", "log_pdf"))
        ),
    )
    np.savetxt(
        run_dir / "evidence.txt",
        np.array([[logz, logz_err]]),
        fmt="%.17g",
        header="log_evidence log_evidence_error",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, help="row in injections.csv")
    parser.add_argument("--sampler-seed", type=int, default=1234)
    parser.add_argument("--n-effective", type=int, default=512)
    parser.add_argument("--n-active", type=int, default=256)
    parser.add_argument("--n-total", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--n-evidence", type=int, default=4096)
    parser.add_argument("--text-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="root containing seed_<index> folders (default: examples/lvk/outdir)",
    )
    parser.add_argument("--label", default="pocomc", help="new run subfolder name")
    args = parser.parse_args(argv)
    if args.index < 0:
        parser.error("index must be non-negative")
    if not 0 <= args.sampler_seed < 2**32:
        parser.error("--sampler-seed must be in [0, 2**32)")
    for key in ("n_effective", "n_active", "n_total", "text_samples"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.n_evidence < 0:
        parser.error("--n-evidence must be non-negative")
    if args.n_active >= args.n_effective:
        parser.error("--n-active must be smaller than --n-effective")
    if (
        not args.label
        or Path(args.label).name != args.label
        or args.label in (".", "..")
    ):
        parser.error("--label must be one directory name")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import pocomc
    except ImportError as exc:
        raise RuntimeError("Install pocomc in this Python environment first") from exc

    from nismo_computation import build_model, fixed_parameter_values
    from pp_setup import load_simulation
    from rslice_morph_demo import validate_mass_constraints

    analysis_dir = Path(__file__).resolve().parent
    for name in ("injections.csv", "pp.prior"):
        if not (analysis_dir / name).is_file():
            raise FileNotFoundError(analysis_dir / name)

    likelihood, priors, seed_dir, _, _ = load_simulation(
        args.index, output_root=args.output_root, plot_data=False
    )
    # The shared model omits the component-mass constraints, so verify that
    # they exclude no points in the sampled chirp-mass/mass-ratio prior.
    validate_mass_constraints(priors)
    names = tuple(priors.non_fixed_keys)
    model = build_model(
        likelihood=likelihood,
        priors=priors,
        names=names,
        fixed_values=fixed_parameter_values(priors),
    )
    prior = BilbyPrior(priors, model, args.sampler_seed)
    periodic = [
        i for i, name in enumerate(names) if priors[name].boundary == "periodic"
    ]
    run_dir = seed_dir / args.label
    run_dir.mkdir(exist_ok=False)

    sampler = pocomc.Sampler(
        prior=prior,
        likelihood=lambda x: model.log_likelihood(np.asarray(x, dtype=float)),
        n_effective=args.n_effective,
        n_active=args.n_active,
        periodic=periodic,
        random_state=args.sampler_seed,
        output_dir=str(run_dir / "states"),
    )
    started = time.perf_counter()
    sampler.run(n_total=args.n_total, n_evidence=args.n_evidence)
    samples, weights, log_likelihood, log_prior = sampler.posterior()
    logz, logz_err = sampler.evidence()
    write_text_results(
        run_dir,
        names,
        samples,
        weights,
        log_likelihood,
        log_prior,
        logz,
        logz_err,
        n_samples=args.text_samples,
        seed=args.sampler_seed,
    )
    summary = {
        "index": args.index,
        "sampler_seed": args.sampler_seed,
        "parameter_names": names,
        "n_effective": args.n_effective,
        "n_active": args.n_active,
        "n_total": args.n_total,
        "n_evidence": args.n_evidence,
        "n_posterior_samples": len(samples),
        "n_text_samples": args.text_samples,
        "log_evidence": float(logz),
        "log_evidence_error": float(logz_err),
        "runtime_seconds": time.perf_counter() - started,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved seed {args.index} pocoMC result to {run_dir}")
    print(f"Saved {args.text_samples} posterior rows to posterior_samples.txt")
    print(f"log(Z) = {logz:.6f} +/- {logz_err:.6f}")


if __name__ == "__main__":
    main()
