"""Benchmark initialization on saved LVK training and the real Bilby likelihood.

This standalone experiment does not change the sampler. It compares the current
per-sample Evaluator with prior screening, one Morph density batch, a separate
likelihood pass, vectorized log_psi assembly, and identical EvaluatedPoint output.
Bilby's scalar likelihood is called once per supported sample in that pass.

Example (from the repository root, with the LVK and Morph extras installed)::

    python examples/lvk/benchmark_batch_evaluation.py \
        --run-dir examples/lvk/out/seed_30/pocomc_MDE_100_2
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rslice_morph_demo import load_lvk_helpers, model_fingerprint  # noqa: E402

from nismo import EvaluatedPoint, MorphImportance, NestedImportanceSampler  # noqa: E402
from nismo.progress import RunProgress  # noqa: E402


def evaluate_split(samples, model, importance, *, batch_density=True):
    """Experimental batch assembly, preserving prior-first short circuiting."""
    timings = {}
    start = perf_counter()
    log_prior = np.array([model.log_prior(theta) for theta in samples])
    supported = np.isfinite(log_prior)
    valid_samples = samples[supported]
    timings["prior_seconds"] = perf_counter() - start

    log_q = np.full(len(samples), np.nan)
    start = perf_counter()
    log_q[supported] = (
        importance.log_prob(valid_samples)
        if batch_density
        else np.array([importance.log_prob(theta) for theta in valid_samples])
    )
    timings["density_seconds"] = perf_counter() - start

    log_likelihood = np.full(len(samples), np.nan)
    start = perf_counter()
    log_likelihood[supported] = [model.log_likelihood(theta) for theta in valid_samples]
    timings["likelihood_seconds"] = perf_counter() - start

    start = perf_counter()
    log_psi = np.full(len(samples), -np.inf)
    log_psi[supported] = (
        log_likelihood[supported] + log_prior[supported] - log_q[supported]
    )
    timings["psi_seconds"] = perf_counter() - start
    start = perf_counter()
    points = [
        EvaluatedPoint(theta, ll, lp, lq, psi)
        for theta, ll, lp, lq, psi in zip(
            samples, log_likelihood, log_prior, log_q, log_psi, strict=True
        )
    ]
    timings["point_assembly_seconds"] = perf_counter() - start
    return points, timings


def compare_points(reference, candidate):
    """Assert agreement of every cached value, including rejected samples."""
    errors = {}
    np.testing.assert_array_equal(
        np.stack([p.theta for p in reference]),
        np.stack([p.theta for p in candidate]),
    )
    for name in (
        "log_prior",
        "log_likelihood",
        "log_q",
        "log_psi",
        "log_importance_ratio",
    ):
        expected = np.array([getattr(p, name) for p in reference])
        actual = np.array([getattr(p, name) for p in candidate])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
        finite = np.isfinite(expected)
        errors[name] = (
            float(np.max(np.abs(actual[finite] - expected[finite])))
            if finite.any()
            else 0.0
        )
    return errors


def probe_likelihood_batch(likelihood, samples, names, fixed_values):
    parameters = dict(zip(names, samples[:2].T, strict=True)) | fixed_values
    try:
        result = np.asarray(likelihood.log_likelihood(parameters))
    except Exception as exc:
        return {"supported": False, "exception": type(exc).__name__, "reason": str(exc)}
    # Shape alone is insufficient: batch values must match scalar calls.
    scalar = np.array(
        [
            likelihood.log_likelihood(
                dict(zip(names, map(float, theta), strict=True)) | fixed_values
            )
            for theta in samples[:2]
        ]
    )
    supported = result.shape == (2,) and np.allclose(result, scalar, rtol=1e-12)
    return {"supported": bool(supported), "returned_shape": list(result.shape)}


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "out/lvk_batch_evaluation/report.json",
    )
    args = parser.parse_args(argv)
    if min(args.sizes) < 2 or args.repeats < 1 or args.seed < 0:
        parser.error("sizes must be >= 2, repeats positive, and seed nonnegative")
    run_dir = args.run_dir.resolve()
    settings = json.loads((run_dir / "settings.json").read_text())
    metadata = json.loads((run_dir / "proposal.json").read_text())
    training_name = (
        "training.npz" if (run_dir / "training.npz").exists() else "rough.npz"
    )
    with np.load(run_dir / training_name, allow_pickle=False) as archive:
        training = archive["training"].copy()
        names = tuple(archive["parameter_names"].tolist())

    import bilby

    bilby.core.utils.logger.setLevel("WARNING")
    load_simulation, helpers = load_lvk_helpers(args.analysis_dir.resolve())
    setup_started = perf_counter()
    likelihood, priors, *_ = load_simulation(
        settings["index"], output_root=args.output.parent / "setup", plot_data=False
    )
    fixed_values = helpers.fixed_parameter_values(priors)
    if names != tuple(priors.non_fixed_keys):
        raise ValueError("saved training parameter order does not match the LVK model")
    model = helpers.build_model(
        likelihood=likelihood, priors=priors, names=names, fixed_values=fixed_values
    )
    fingerprint = model_fingerprint(likelihood, priors)
    info_path = run_dir / (
        "training.json" if training_name == "training.npz" else "rough.json"
    )
    saved_info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if saved_info.get("fingerprint", fingerprint) != fingerprint:
        raise ValueError("reconstructed LVK model differs from the saved training run")

    with threadpool_limits(limits=1):
        importance = MorphImportance.fit(
            training,
            parameter_names=names,
            seed=metadata["fit_seed"],
            bandwidth_scale=metadata.get("bandwidth_scale", 1.0),
            bw=metadata.get("bw"),
            thin=metadata.get("thin"),
        )
        setup_seconds = perf_counter() - setup_started
        probe = probe_likelihood_batch(likelihood, training, names, fixed_values)
        report = {
            "run_dir": str(run_dir),
            "index": settings["index"],
            "model_fingerprint": fingerprint,
            "saved_fingerprint_matches": bool(
                saved_info.get("fingerprint") == fingerprint
            ),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                n: version(n) for n in ("numpy", "scipy", "morphZ", "bilby", "lalsuite")
            },
            "threadpools": threadpool_info(),
            "requested_thread_limit": 1,
            "importance": importance.metadata,
            "setup_seconds": setup_seconds,
            "seed": args.seed,
            "repeats": args.repeats,
            "likelihood_batch_probe": probe,
            "timing_scope": "evaluation and EvaluatedPoint assembly; fitting, sampling, "
            "progress I/O, correctness checks and warmup excluded",
            "methods": {
                "current": "actual sampler._evaluate_draws with progress disabled",
                "split_scalar": "separate prior, scalar q, scalar likelihood and psi passes",
                "split_batch": "separate prior, batch q, scalar likelihood and psi passes",
            },
            "results": [],
        }
        write_report(args.output, report)
        print(
            f"LVK seed {settings['index']}; {len(names)} parameters; "
            f"{importance.metadata['n_training_samples']} fitted rows; "
            f"likelihood batch probe: {probe}",
            flush=True,
        )
        rng = np.random.default_rng(args.seed)
        all_samples = importance.sample(max(args.sizes), rng)
        warmup = all_samples[: min(100, len(all_samples))]

        def current(samples):
            sampler = NestedImportanceSampler(
                model=model, importance=importance, nlive=8, seed=args.seed
            )
            progress = RunProgress(False)
            start = perf_counter()
            points = sampler._evaluate_draws(samples, progress=progress, batch="morph")
            return points, {
                "total_seconds": perf_counter() - start,
                "likelihood_calls": sampler.evaluate.n_likelihood_calls,
                "prior_rejected": sampler.evaluate.n_prior_rejected,
            }

        methods = {
            "current": current,
            "split_scalar": lambda x: evaluate_split(
                x, model, importance, batch_density=False
            ),
            "split_batch": lambda x: evaluate_split(x, model, importance),
        }
        reference, _ = current(warmup)
        for function in methods.values():
            points, _ = function(warmup)
            compare_points(reference, points)

        for size in args.sizes:
            samples = all_samples[:size]
            row = {"samples": size, "trials": [], "max_abs_error": {}}
            for repeat in range(args.repeats):
                # Randomize each trial's order to reduce order/cache/drift bias.
                order = rng.permutation(list(methods)).tolist()
                outputs = {}
                for name in order:
                    start = perf_counter()
                    points, stages = methods[name](samples)
                    elapsed = perf_counter() - start
                    total = stages.get("total_seconds", elapsed)
                    outputs[name] = points
                    row["trials"].append(
                        {
                            "repeat": repeat,
                            "method": name,
                            "total_seconds": total,
                            "stages": stages,
                        }
                    )
                    print(
                        f"N={size} repeat={repeat + 1} method={name} "
                        f"seconds={total:.4f}",
                        flush=True,
                    )
                for name in ("split_scalar", "split_batch"):
                    errors = compare_points(outputs["current"], outputs[name])
                    for field, error in errors.items():
                        row["max_abs_error"][field] = max(
                            row["max_abs_error"].get(field, 0.0), error
                        )
                row["likelihood_calls"] = sum(
                    p.log_prior != -np.inf for p in outputs["current"]
                )
                row["prior_rejected"] = size - row["likelihood_calls"]
            medians = {
                name: float(
                    np.median(
                        [
                            t["total_seconds"]
                            for t in row["trials"]
                            if t["method"] == name
                        ]
                    )
                )
                for name in methods
            }
            row["median_seconds"] = medians
            row["speedup"] = {
                name: medians["current"] / medians[name]
                for name in ("split_scalar", "split_batch")
            }
            report["results"].append(row)
            write_report(args.output, report)
            print(
                json.dumps({k: v for k, v in row.items() if k != "trials"}), flush=True
            )
    print(f"Saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
