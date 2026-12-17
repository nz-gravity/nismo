#!/usr/bin/env python3
"""Compare stored Dynesty and MorphZ evidences with a fresh nismo PP run.

Put ``pp_setup.py``, ``injections.csv``, and ``pp.prior`` beside this file, and
put the Dynesty results under ``outdir/seed_<index>/``. A different input
directory can be selected with ``--analysis-dir``.

From the neo-nismo repository root on Linux or macOS::

    uv run --locked --extra lvk --extra morph \
        python examples/lvk/nismo_computation.py 48

The Dynesty posterior trains a fixed Morph importance density. The likelihood
and prior are reconstructed from the injection, then evaluated afresh by
nismo. Dynesty checkpoints and resume pickles are never loaded.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from nismo import Model, MorphImportance, NestedImportanceSampler

NISMO_DLOGZ = 0.1
NISMO_DEFAULT_SEED = 20260811
MOVE_WEIGHTS = {"de": 0.8, "stretch": 0.2}
POSTERIOR_AUDIT_POINTS = 32
POSTERIOR_AUDIT_TOLERANCE = 1.0e-6


def posterior_parameter_names(result: Any) -> tuple[str, ...]:
    """Return Bilby's sampled coordinates in their stored order."""
    names = tuple(str(name) for name in result.search_parameter_keys)
    if not names or len(set(names)) != len(names):
        raise ValueError("Bilby result has no unique search_parameter_keys")
    missing = [name for name in names if name not in result.posterior]
    if missing:
        raise ValueError(f"posterior is missing sampled parameters: {missing}")
    return names


def training_samples(result: Any, names: Sequence[str]) -> np.ndarray:
    """Use every finite equal-weight posterior row, without thinning."""
    samples = result.posterior[list(names)].to_numpy(dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(names) or len(samples) < 3:
        raise ValueError("Morph fitting needs at least three posterior rows")
    if not np.all(np.isfinite(samples)):
        raise ValueError("posterior training samples contain NaN or infinity")
    return samples


def default_max_iterations(nlive: int) -> int:
    if nlive <= 0:
        raise ValueError("nlive must be positive")
    return max(10_000, 25 * nlive)


def dynesty_result_path(result_root: Path, lvk_seed: int, dynesty_nlive: int) -> Path:
    """Locate the matching Dynesty result without reading its checkpoint."""
    if dynesty_nlive <= 0:
        raise ValueError("--dynesty-nlive must be positive")
    seed_dir = result_root / f"seed_{lvk_seed}"
    if dynesty_nlive == 2_000:
        return seed_dir / "dynesty_result.json"
    label = f"dynesty_nlive{dynesty_nlive}"
    return seed_dir / label / f"{label}_result.json"


def load_existing_morphz(result_path: Path, index: int) -> dict[str, Any] | None:
    """Read a previous Dynesty-trained MorphZ estimate when present."""
    comparison_path = result_path.parent / f"seed_{index}_lnz_comparison.csv"
    if not comparison_path.is_file():
        return None
    with comparison_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("method") == "dynesty_morphz":
                return {
                    "lnz_mean": float(row["lnz"]),
                    "lnz_err": float(row["lnz_err"]),
                    "source": str(comparison_path.resolve()),
                }
    return None


def fixed_parameter_values(priors: Any) -> dict[str, float]:
    """Extract the values Bilby treats as fixed in this PP analysis."""
    fixed = {}
    for name in priors.fixed_keys:
        value = priors[name]
        fixed[str(name)] = float(value.peak if hasattr(value, "peak") else value)
    return fixed


def build_model(
    *,
    likelihood: Any,
    priors: Any,
    names: Sequence[str],
    fixed_values: dict[str, float],
) -> Model:
    """Wrap Bilby's lower-dimensional prior and full likelihood for nismo."""
    from bilby.core.prior import PriorDict

    parameter_names = tuple(names)
    sampled_priors = PriorDict(
        dictionary={name: priors[name] for name in parameter_names}
    )

    def parameters(theta: np.ndarray) -> dict[str, float]:
        sampled = dict(zip(parameter_names, map(float, theta), strict=True))
        return sampled | fixed_values

    def log_prior(theta: np.ndarray) -> float:
        sampled = dict(zip(parameter_names, map(float, theta), strict=True))
        value = float(sampled_priors.ln_prob(sampled))
        # Bilby compound priors can return NaN outside support. The sampler
        # needs zero target density there and must skip the waveform call.
        return value if np.isfinite(value) else -np.inf

    def log_likelihood(theta: np.ndarray) -> float:
        return float(likelihood.log_likelihood(parameters(theta)))

    return Model(parameter_names, log_likelihood, log_prior)


def audit_posterior_contract(
    *, model: Model, result: Any, samples: np.ndarray, n_points: int
) -> dict[str, float | int]:
    """Check reconstructed densities against a spread of saved posterior rows."""
    if n_points < 1:
        raise ValueError("audit_points must be positive")
    indices = np.unique(
        np.linspace(0, len(samples) - 1, min(n_points, len(samples)), dtype=int)
    )
    evaluated_prior = np.array([model.log_prior(samples[i]) for i in indices])
    evaluated_likelihood = np.array([model.log_likelihood(samples[i]) for i in indices])
    stored_prior = result.posterior["log_prior"].to_numpy(dtype=float)[indices]
    stored_likelihood = result.posterior["log_likelihood"].to_numpy(dtype=float)[
        indices
    ]
    prior_difference = evaluated_prior - stored_prior
    likelihood_difference = evaluated_likelihood - stored_likelihood
    if not np.all(np.isfinite(prior_difference)) or not np.all(
        np.isfinite(likelihood_difference)
    ):
        raise RuntimeError("reconstructed posterior audit produced non-finite values")
    # Older Bilby files can store a likelihood ratio; its constant offset is
    # harmless, but point-to-point disagreement is not.
    likelihood_offset = float(np.median(likelihood_difference))
    likelihood_residual = likelihood_difference - likelihood_offset
    return {
        "n_points": len(indices),
        "max_abs_log_prior_difference": float(np.max(np.abs(prior_difference))),
        "log_likelihood_offset": likelihood_offset,
        "max_abs_log_likelihood_residual": float(np.max(np.abs(likelihood_residual))),
    }


def run_nismo(
    *,
    model: Model,
    samples: np.ndarray,
    nlive: int,
    dlogz: float,
    seed: int,
    max_iterations: int,
    print_progress: bool = True,
) -> tuple[Any, MorphImportance]:
    """Fit a fixed Morph density and run DE/stretch with adaptive DE."""
    importance = MorphImportance.fit(
        samples, parameter_names=model.parameter_names, seed=seed
    )
    sampler = NestedImportanceSampler(
        model=model,
        importance=importance,
        nlive=nlive,
        seed=seed,
        move_weights=MOVE_WEIGHTS,
        de_adapt=True,
    )
    result = sampler.run(
        dlogz=dlogz,
        max_iterations=max_iterations,
        print_progress=print_progress,
    )
    return result, importance


def result_payload(
    *,
    dynesty_result: Any,
    nismo_result: Any,
    importance: MorphImportance,
    result_path: Path,
    audit: dict[str, float | int],
    morphz: dict[str, Any] | None,
    dynesty_nlive: int,
    seed: int,
    dlogz: float,
    max_iterations: int,
    runtime_seconds: float,
) -> dict[str, Any]:
    metadata = importance.metadata
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dynesty_result": str(result_path.resolve()),
        "dynesty_nlive": dynesty_nlive,
        "parameter_names": list(nismo_result.parameter_names),
        "n_training_samples": metadata["n_training_samples"],
        "nlive": nismo_result.nlive,
        "dlogz": dlogz,
        "max_iterations": max_iterations,
        "seed": seed,
        "move_weights": MOVE_WEIGHTS,
        "de_adapt": True,
        "morph_metadata": {
            "selected_groups": metadata["selected_groups"],
            "single_parameters": metadata["single_parameters"],
            "morph_version": metadata["morph_version"],
        },
        "posterior_audit": audit,
        "dynesty": {
            "lnz": float(dynesty_result.log_evidence),
            "lnz_err": float(dynesty_result.log_evidence_err),
        },
        "morphz": morphz,
        "nismo": {
            "lnz": float(nismo_result.logz),
            "lnz_err": float(nismo_result.logzerr),
            "termination_reason": str(nismo_result.termination_reason),
            "converged": nismo_result.termination_reason in ("dlogz", "flat_log_psi"),
            "n_likelihood_calls": int(nismo_result.n_likelihood_calls),
            "n_iterations": int(nismo_result.niter),
            "n_proposals": sum(
                int(row["n_proposed"]) for row in nismo_result.trace.replacements
            ),
            "runtime_seconds": runtime_seconds,
        },
    }


def load_pp_setup(analysis_dir: Path):
    """Load the sibling PP setup without importing the old NISMO package."""
    path = analysis_dir / "pp_setup.py"
    if not path.is_file():
        raise FileNotFoundError(f"PP setup is missing: {path}")
    spec = importlib.util.spec_from_file_location("pp_setup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_simulation


def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lvk_seed", type=int, help="row in injections.csv")
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="folder containing pp_setup.py, injections.csv, and pp.prior",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        help="Dynesty result root; defaults to ANALYSIS_DIR/outdir",
    )
    parser.add_argument("--dynesty-nlive", type=int, default=1_000)
    parser.add_argument("--nismo-seed", type=int, default=NISMO_DEFAULT_SEED)
    parser.add_argument("--audit-points", type=int, default=POSTERIOR_AUDIT_POINTS)
    parser.add_argument("--max-iterations", type=int)
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    args = parse_args(arguments)
    if not 0 <= args.nismo_seed < 2**32:
        raise ValueError("--nismo-seed must be in [0, 2**32)")
    if args.audit_points < 1:
        raise ValueError("--audit-points must be positive")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError("--max-iterations must be positive")

    analysis_dir = args.analysis_dir.resolve()
    result_root = (args.result_root or analysis_dir / "outdir").resolve()
    required = ("pp_setup.py", "injections.csv", "pp.prior")
    missing = [
        str(analysis_dir / name)
        for name in required
        if not (analysis_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError("LVK input files are missing: " + ", ".join(missing))
    result_path = dynesty_result_path(result_root, args.lvk_seed, args.dynesty_nlive)
    if not result_path.is_file():
        raise FileNotFoundError(f"Dynesty result is missing: {result_path}")

    from bilby.core.result import read_in_result

    dynesty_result = read_in_result(filename=str(result_path))
    load_simulation = load_pp_setup(analysis_dir)
    likelihood, priors, _, _, _ = load_simulation(
        args.lvk_seed, output_root=result_root, plot_data=False
    )
    names = posterior_parameter_names(dynesty_result)
    samples = training_samples(dynesty_result, names)
    model = build_model(
        likelihood=likelihood,
        priors=priors,
        names=names,
        fixed_values=fixed_parameter_values(priors),
    )
    audit = audit_posterior_contract(
        model=model,
        result=dynesty_result,
        samples=samples,
        n_points=args.audit_points,
    )
    print("Posterior reconstruction audit:", json.dumps(audit, indent=2))
    discrepancy = max(
        audit["max_abs_log_prior_difference"],
        audit["max_abs_log_likelihood_residual"],
    )
    if discrepancy > POSTERIOR_AUDIT_TOLERANCE:
        raise RuntimeError(
            "reconstructed Bilby model disagrees with Dynesty: "
            f"discrepancy {discrepancy:.3e} exceeds "
            f"{POSTERIOR_AUDIT_TOLERANCE:.3e}"
        )

    max_iterations = args.max_iterations or default_max_iterations(args.dynesty_nlive)
    started = time.perf_counter()
    nismo_result, importance = run_nismo(
        model=model,
        samples=samples,
        nlive=args.dynesty_nlive,
        dlogz=NISMO_DLOGZ,
        seed=args.nismo_seed,
        max_iterations=max_iterations,
    )
    runtime_seconds = time.perf_counter() - started

    training_name = (
        "dynesty"
        if args.dynesty_nlive == 2_000
        else f"dynesty_nlive{args.dynesty_nlive}"
    )
    output_dir = (
        result_root
        / f"seed_{args.lvk_seed}"
        / f"nismo_from_{training_name}_de08_stretch02_adapt_seed_{args.nismo_seed}"
    )
    nismo_result.save(output_dir)
    payload = result_payload(
        dynesty_result=dynesty_result,
        nismo_result=nismo_result,
        importance=importance,
        result_path=result_path,
        audit=audit,
        morphz=load_existing_morphz(result_path, args.lvk_seed),
        dynesty_nlive=args.dynesty_nlive,
        seed=args.nismo_seed,
        dlogz=NISMO_DLOGZ,
        max_iterations=max_iterations,
        runtime_seconds=runtime_seconds,
    )
    target = output_dir / "nismo_dynesty_comparison.json"
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["dynesty"], indent=2))
    print(json.dumps(payload["morphz"], indent=2))
    print(json.dumps(payload["nismo"], indent=2))
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
