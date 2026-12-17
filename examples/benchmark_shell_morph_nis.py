"""Run the public Morph-NIS driver on the 30D twin Gaussian shell.

Reuses saved Dynesty pilots from benchmark_gaussian_shell.py in the original
physical coordinates, with the original uniform prior and shell likelihood.
Failed walks and incompatible proposal support are reported without retrying.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark_gaussian_shell import (
    TwinGaussianShell,
    posterior_metrics,
    reference_logz,
    save_rows,
    seed_for,
)

from nismo import (
    ConstrainedSamplingError,
    Model,
    MorphImportance,
    NestedImportanceSampler,
    NISResult,
    SupportMismatchError,
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, default=lambda x: x.tolist()) + "\n",
        encoding="utf-8",
    )


def save_corner_check(
    *, importance, physical_training, nlive, seed, n_draws, output_dir
):
    """Compare the fitted q with its posterior training rows in physical space."""
    import corner
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import ks_2samp

    dimensions = np.arange(5)
    rng = np.random.default_rng(seed)
    physical_draws = importance.sample(n_draws, rng)
    selected_training = physical_training[:, dimensions]
    selected_draws = physical_draws[:, dimensions]
    limits = []
    for index in range(len(dimensions)):
        combined = np.concatenate(
            (selected_training[:, index], selected_draws[:, index])
        )
        lower, upper = np.quantile(combined, [0.002, 0.998])
        padding = 0.05 * max(upper - lower, np.finfo(float).eps)
        limits.append((float(lower - padding), float(upper + padding)))
    common = {
        "bins": 30,
        "labels": [rf"$x_{{{index}}}$" for index in dimensions],
        "range": limits,
        "smooth": 1.0,
        "smooth1d": 1.0,
        "plot_density": True,
        "plot_contours": True,
        "levels": (0.5, 0.9),
        "show_titles": False,
    }
    fig = corner.corner(
        selected_training,
        weights=np.full(len(selected_training), 1 / len(selected_training)),
        color="#3975a5",
        plot_datapoints=True,
        data_kwargs={"alpha": 0.35, "ms": 2.0},
        hist_kwargs={"linewidth": 1.5},
        contour_kwargs={"linewidths": 1.2},
        **common,
    )
    corner.corner(
        selected_draws,
        weights=np.full(len(selected_draws), 1 / len(selected_draws)),
        fig=fig,
        color="#c25732",
        plot_datapoints=True,
        data_kwargs={"alpha": 0.08, "ms": 1.0},
        hist_kwargs={"linewidth": 1.5},
        contour_kwargs={"linewidths": 1.2},
        **common,
    )
    legend = [
        Line2D([0], [0], color="#3975a5", lw=2, label="Posterior training rows"),
        Line2D([0], [0], color="#c25732", lw=2, label="Morph resample"),
    ]
    fig.legend(handles=legend, loc="upper right", frameon=False)
    fig.suptitle(
        f"30D twin shell: posterior samples vs Morph resample (nlive={nlive})",
        y=1.01,
    )
    fig.savefig(output_dir / f"corner_check_{nlive}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(
        output_dir / f"corner_check_{nlive}.npz",
        dimensions=dimensions,
        parameter_names=np.array([f"x{index}" for index in dimensions]),
        posterior_samples=selected_training,
        morph_samples=selected_draws,
    )
    ks_results = {
        f"x{index}": ks_2samp(selected_training[:, local], selected_draws[:, local])
        for local, index in enumerate(dimensions)
    }
    metrics = {
        "seed": seed,
        "dimensions": dimensions.tolist(),
        "parameter_names": [f"x{index}" for index in dimensions],
        "n_posterior_samples": len(selected_training),
        "n_morph_samples": len(selected_draws),
        "posterior_positive_mode_fraction": float(np.mean(physical_training[:, 0] > 0)),
        "morph_positive_mode_fraction": float(np.mean(physical_draws[:, 0] > 0)),
        "univariate_ks": {
            name: {"statistic": float(value.statistic), "pvalue": float(value.pvalue)}
            for name, value in ks_results.items()
        },
    }
    write_json(output_dir / f"corner_check_{nlive}.json", metrics)
    return metrics


def run_one(importance, nlive, seed, args, directory):
    shell = TwinGaussianShell(ndim=importance.ndim)
    sampler = NestedImportanceSampler(
        model=Model(importance.parameter_names, shell.log_likelihood, shell.log_prior),
        importance=importance,
        nlive=nlive,
        seed=seed,
    )
    started = time.perf_counter()
    row = dict(method="nismo_morph_de", nlive=nlive, seed=seed)
    try:
        result = sampler.run(
            dlogz=args.dlogz, max_iterations=args.max_iterations, print_progress=True
        )
    except (ConstrainedSamplingError, SupportMismatchError) as error:
        failure = {
            "message": str(error),
            "replacement": (
                asdict(error.replacement)
                if isinstance(error, ConstrainedSamplingError) and error.replacement
                else None
            ),
            "n_likelihood_calls": sampler.evaluate.n_likelihood_calls,
            "runtime_seconds": time.perf_counter() - started,
        }
        write_json(directory / "failure.json", failure)
        row.update(
            status="failed",
            termination_reason=(
                "support_mismatch"
                if isinstance(error, SupportMismatchError)
                else "constrained_sampling_failed"
            ),
            message=str(error),
            ncall_direct=sampler.evaluate.n_likelihood_calls,
            runtime_s=failure["runtime_seconds"],
            logz=None,
            logzerr=None,
        )
        # The public driver returns no result on failure. Do not invent a
        # partial evidence estimate or retry a walk selected for low movement.
        return row
    result.save(directory / "nismo")
    restored = NISResult.load(directory / "nismo")
    assert restored.recompute().logz == result.logz
    physical = result.samples
    logl = np.concatenate(
        (result.dead_log_likelihood, result.final_live_log_likelihood)
    )
    np.savez_compressed(
        directory / "physical_posterior.npz",
        samples=physical,
        weights=result.posterior_weights,
        parameter_names=np.array(importance.parameter_names),
    )
    row.update(
        status="success"
        if result.termination_reason in ("dlogz", "flat_log_psi")
        else "incomplete",
        termination_reason=result.termination_reason,
        message="",
        logz=result.logz,
        logzerr=result.logzerr,
        ncall_direct=result.n_likelihood_calls,
        niter=result.niter,
        runtime_s=result.runtime_seconds,
        information_relative_q=result.information,
        observed_support_leaks=result.importance_diagnostics["n_support_leaks"],
    )
    row.update(posterior_metrics(physical, logl, result.posterior_weights, result.logz))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-dir", type=Path, default=Path("out/gaussian_shell_30d")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("out/gaussian_shell_morph_30d")
    )
    parser.add_argument("--nlive", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--corner-draws", type=int, default=5000)
    parser.add_argument("--dlogz", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=10000)
    args = parser.parse_args()
    if (
        min(args.nlive) < 3
        or args.repeats < 1
        or args.thin < 1
        or args.corner_draws < 1
    ):
        parser.error("require nlive >= 3, repeats >= 1, thin >= 1, corner-draws >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    truth, bound = reference_logz(30)
    with (args.pilot_dir / "runs.csv").open(newline="", encoding="utf-8") as stream:
        pilots = {
            int(r["nlive"]): r
            for r in csv.DictReader(stream)
            if r["method"] == "dynesty_rwalk" and int(r["repeat"]) == 0
        }
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "ndim": 30,
        "reference_logz": truth,
        "box_truncation_logz_bound": bound,
        "coordinates": "physical x (identity)",
        "log_prior": "-30*log(12) inside [-6,6]^30; -inf outside",
        "sampler": "public NestedImportanceSampler.run; unchanged DE settings",
        "training": "saved Dynesty repeat 0 equal-weight posterior, thinned",
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in ["numpy", "scipy", "morphZ", "dynesty", "matplotlib", "corner"]
        },
        "source_sha256": {
            str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in [
                Path(__file__).resolve(),
                *sorted(
                    (Path(__file__).resolve().parents[1] / "src/nismo").glob("*.py")
                ),
            ]
        },
    }
    write_json(args.output_dir / "config.json", config)
    rows = []
    print(f"30D shell reference logZ={truth:.8f}", flush=True)
    for nlive in args.nlive:
        pilot = pilots[nlive]
        source = args.pilot_dir / f"nlive_{nlive}_repeat_0" / "dynesty.npz"
        with np.load(source, allow_pickle=False) as archive:
            physical_training = archive["posterior"][:: args.thin].copy()
        training = physical_training
        print(f"Fit Morph: nlive={nlive}, training rows={len(training)}", flush=True)
        started = time.perf_counter()
        importance = MorphImportance.fit(
            training,
            parameter_names=tuple(f"x{i}" for i in range(30)),
            seed=seed_for(args.seed, 3, nlive, 0),
        )
        fit_time = time.perf_counter() - started
        np.savez_compressed(
            args.output_dir / f"training_{nlive}.npz",
            physical=physical_training,
        )
        write_json(
            args.output_dir / f"fit_{nlive}.json",
            {
                "metadata": importance.metadata,
                "diagnostics": importance.diagnostics,
                "fit_time_s": fit_time,
                "pilot": pilot,
                "pilot_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            },
        )
        print(f"Morph fit finished in {fit_time:.1f}s", flush=True)
        corner_metrics = save_corner_check(
            importance=importance,
            physical_training=physical_training,
            nlive=nlive,
            seed=seed_for(args.seed, 4, nlive, 0),
            n_draws=args.corner_draws,
            output_dir=args.output_dir,
        )
        print(
            f"Corner check saved: posterior positive-mode fraction="
            f"{corner_metrics['posterior_positive_mode_fraction']:.3f}, "
            f"Morph={corner_metrics['morph_positive_mode_fraction']:.3f}",
            flush=True,
        )
        for repeat in range(args.repeats):
            directory = args.output_dir / f"nlive_{nlive}_repeat_{repeat}"
            directory.mkdir()
            print(f"Run public Morph-NIS: nlive={nlive}, repeat={repeat}", flush=True)
            row = run_one(
                importance,
                nlive,
                seed_for(args.seed, 2, nlive, repeat),
                args,
                directory,
            )
            row.update(
                repeat=repeat,
                reference_logz=truth,
                error=None if row["logz"] is None else row["logz"] - truth,
                ncall_training=int(pilot["ncall_direct"]),
                ncall_cold_start=row["ncall_direct"] + int(pilot["ncall_direct"]),
                proposal_fit_time_s=fit_time,
            )
            rows.append(row)
            save_rows(rows, args.output_dir)
            write_json(directory / "comparison.json", row)
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
