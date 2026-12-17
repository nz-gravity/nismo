"""Twin-shell smoke benchmark with a Gaussian proposal fit to a Dynesty pilot.

The standalone loop exercises the DE kernel independently of the Morph fitter
and sampler driver. Run with python examples/benchmark_gaussian_shell.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nismo import (
    ConstrainedSamplingError,
    Evaluator,
    GaussianProposal,
    Model,
    NISResult,
    Replacement,
    RunTrace,
    draw_constrained_de,
)


class TwinGaussianShell:
    """Exactly the example's physical model: box +/-6, r=2, w=.1, c=+/-3.5."""

    def __init__(self, ndim=30):
        self.ndim = ndim
        self.centers = np.zeros((2, ndim))
        self.centers[:, 0] = [-3.5, 3.5]

    def log_likelihood(self, theta):
        radii = np.linalg.norm(np.asarray(theta) - self.centers, axis=1)
        components = -0.5 * ((radii - 2.0) / 0.1) ** 2
        return float(np.logaddexp(*components) - np.log(0.1 * np.sqrt(2 * np.pi)))

    def log_prior(self, theta):
        return float(-self.ndim * np.log(12)) if np.all(np.abs(theta) <= 6) else -np.inf

    def prior_transform(self, u):
        return 12 * np.asarray(u) - 6


def seed_for(base, method, nlive, repeat):
    return int(
        np.random.SeedSequence([base, method, nlive, repeat]).generate_state(1)[0]
    )


def reference_logz(ndim):
    """Radial integral over R^D; box truncation is negligible for this model.

    The closest box face is 2.5 from a shell center. Bounding the omitted mass
    by *all* radii >2.5 provides a conservative log-evidence error bound.
    """
    from math import lgamma

    from scipy.integrate import quad

    mode = (2 + np.sqrt(4 + 4 * (ndim - 1) * 0.01)) / 2

    def exponent(r):
        return (ndim - 1) * np.log(r) - 0.5 * ((r - 2) / 0.1) ** 2

    scale = exponent(mode)
    integral = quad(lambda r: np.exp(exponent(r) - scale), 0, 4, epsabs=1e-12)[0]
    tail = quad(lambda r: np.exp(exponent(r) - scale), 2.5, 4, epsabs=1e-12)[0]
    logz = (
        np.log(2)
        + np.log(2)
        + ndim / 2 * np.log(np.pi)
        - lgamma(ndim / 2)
        - np.log(0.1 * np.sqrt(2 * np.pi))
        + scale
        + np.log(integral)
        - ndim * np.log(12)
    )
    return float(logz), float(-np.log1p(-tail / integral))


def posterior_metrics(theta, logl, weights, logz):
    weights = weights / weights.sum()
    positive = weights > 0
    return {
        "kl_posterior_prior": float(np.sum(weights[positive] * logl[positive]) - logz),
        "positive_mode_mass": float(weights[theta[:, 0] > 0].sum()),
    }


def run_dynesty(shell, nlive, seed, dlogz, directory):
    import dynesty
    from dynesty.utils import resample_equal

    start = time.perf_counter()
    sampler = dynesty.NestedSampler(
        shell.log_likelihood,
        shell.prior_transform,
        shell.ndim,
        nlive=nlive,
        sample="rwalk",
        bound="multi",
        facc=0.5,
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(dlogz=dlogz, print_progress=False)
    result = sampler.results
    runtime = time.perf_counter() - start
    weights = np.exp(result.logwt - np.logaddexp.reduce(result.logwt))
    posterior = resample_equal(
        result.samples, weights, rstate=np.random.default_rng(seed ^ 0xA5A5A5A5)
    )
    np.savez_compressed(
        directory / "dynesty.npz",
        samples=result.samples,
        logl=result.logl,
        logwt=result.logwt,
        posterior=posterior,
    )
    row = dict(
        method="dynesty_rwalk",
        status="success",
        termination_reason="dlogz",
        seed=seed,
        logz=float(result.logz[-1]),
        logzerr=float(result.logzerr[-1]),
        ncall_direct=int(np.sum(result.ncall)),
        niter=int(result.niter),
        runtime_s=runtime,
        ncall_training=0,
        proposal_fit_time_s=0.0,
        message="",
    )
    row.update(posterior_metrics(result.samples, result.logl, weights, row["logz"]))
    return row, posterior


def replace_zero(live, worst, evaluate, rng):
    """Remove zero-target q draws with exact rejection, without conditioning X0.

    Gaussian q extends outside the box. Keep those initial draws as zero-weight
    dead points; discarding them before starting at X=1 would bias evidence.
    The core DE kernel requires finite survivors, so it starts after this phase.
    """
    before = evaluate.n_likelihood_calls
    rejected_before = evaluate.n_prior_rejected
    for count in range(1, 100001):
        point = evaluate(evaluate.proposal.sample(1, rng)[0])
        if np.isfinite(point.log_psi):
            delta = point.theta - live[worst].theta
            return Replacement(
                point,
                worst,
                live[worst].theta,
                count,
                evaluate.n_prior_rejected - rejected_before,
                1,
                1,
                float(delta @ delta),
                0.0,
                evaluate.n_likelihood_calls - before,
            )
    raise ConstrainedSamplingError("zero-level rejection budget exhausted")


def run_current(shell, proposal, nlive, seed, args, directory):
    names = tuple(f"x{i}" for i in range(shell.ndim))
    evaluate = Evaluator(Model(names, shell.log_likelihood, shell.log_prior), proposal)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    live = [evaluate(theta) for theta in proposal.sample(nlive, rng)]
    dead, trace = [], RunTrace(names)
    termination, message = "max_iterations", ""
    failed = None
    for _ in range(args.max_iterations):
        if time.perf_counter() - start >= args.max_wall_time:
            termination = "max_wall_time"
            break
        worst = int(np.argmin([point.log_psi for point in live]))
        discarded = live[worst]
        try:
            if discarded.log_psi == -np.inf:
                replacement = replace_zero(live, worst, evaluate, rng)
            else:
                replacement = draw_constrained_de(
                    live=live,
                    worst=worst,
                    threshold=discarded.log_psi,
                    evaluate=evaluate,
                    rng=rng,
                )
        except ConstrainedSamplingError as error:
            termination, message = "constrained_sampling_failed", str(error)
            failed = error.replacement
            break  # Never retry/select on a failed walk.
        live[worst] = replacement.point
        dead.append(discarded)
        trace.record(dead=discarded, replacement=replacement, live=live)
        if len(dead) % 100 == 0:
            print(
                f"  nismo nlive={nlive}: iter={len(dead)}, "
                f"calls={evaluate.n_likelihood_calls:,}, "
                f"remaining={trace.dead_points[-1]['remaining_dlogz']:.3f}",
                flush=True,
            )
        if trace.dead_points[-1]["remaining_dlogz"] < args.dlogz:
            termination = "dlogz"
            break
    result = NISResult.from_points(
        parameter_names=names,
        dead=dead,
        final_live=live,
        trace=trace,
        seed=seed,
        dlogz=args.dlogz,
        n_likelihood_calls=evaluate.n_likelihood_calls,
        n_prior_calls=evaluate.n_prior_calls,
        n_prior_rejected=evaluate.n_prior_rejected,
        runtime_seconds=time.perf_counter() - start,
        morph_description="fixed full-covariance Gaussian fitted to Dynesty pilot",
        termination_reason=termination,
    )
    result.save(directory / "nismo")
    if failed is not None:
        diagnostics = asdict(failed)
        (directory / "failed_replacement.json").write_text(
            json.dumps(diagnostics, indent=2, default=lambda x: x.tolist()),
            encoding="utf-8",
        )
    theta = np.concatenate((result.dead_theta, result.final_live_theta))
    logl = np.concatenate(
        (result.dead_log_likelihood, result.final_live_log_likelihood)
    )
    row = dict(
        method="nismo_fixed_gaussian_de",
        status="success" if termination == "dlogz" else "incomplete",
        termination_reason=termination,
        seed=seed,
        logz=result.logz,
        logzerr=result.logzerr,
        ncall_direct=result.n_likelihood_calls,
        niter=result.niter,
        runtime_s=result.runtime_seconds,
        message=message,
        information_relative_q=result.information,
    )
    row.update(
        posterior_metrics(
            theta, logl, np.exp(result.log_posterior_weights), result.logz
        )
    )
    if failed is not None:
        row.update(
            failed_walk_accepted=failed.n_mh_accepted,
            failed_walk_proposals=failed.n_proposed,
        )
    return row


def save_rows(rows, output):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(rows, truth, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, color in [
        ("dynesty_rwalk", "#2574a9"),
        ("nismo_fixed_gaussian_de", "#d46721"),
    ]:
        for success in [True, False]:
            selected = [
                r
                for r in rows
                if r["method"] == method and (r["status"] == "success") == success
            ]
            if not selected:
                continue
            label = method.replace("_", " ") + ("" if success else " (INCOMPLETE)")
            x = [r["nlive"] for r in selected]
            axes[0].errorbar(
                x,
                [r["logz"] for r in selected],
                yerr=[r["logzerr"] for r in selected],
                fmt="o" if success else "x",
                color=color,
                label=label,
            )
            axes[1].scatter(
                x,
                [r["ncall_direct"] for r in selected],
                marker="o" if success else "x",
                color=color,
                label=label,
            )
    axes[0].axhline(truth, color="black", linestyle="--", label="Radial reference")
    axes[0].set_ylabel("log evidence (incomplete values are provisional)")
    axes[1].set_ylabel("Direct likelihood calls (excludes pilot for nismo)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Live points")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("30D twin Gaussian shells — one run per setting")
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nlive", nargs="+", type=int, default=[50, 100])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--dlogz", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=10000)
    parser.add_argument("--max-wall-time", type=float, default=1800)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("out/gaussian_shell_30d")
    )
    args = parser.parse_args()
    if min(args.nlive) < 3 or args.repeats < 1 or args.dlogz <= 0:
        parser.error("need nlive >=3, repeats >=1 and dlogz >0")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "runs.csv").exists():
        parser.error(
            "output already contains runs.csv; choose a fresh output directory"
        )
    shell = TwinGaussianShell()
    truth, bound = reference_logz(30)
    config = {
        **vars(args),
        "ndim": 30,
        "reference_logz": truth,
        "box_truncation_logz_bound": bound,
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ["numpy", "scipy", "dynesty", "matplotlib"]
        },
        "proposal": "fixed Gaussian fit to equal-weight pilot samples, thin=10",
        "covariance_ridge": 1e-6,
        "reference_jsd": "not computed",
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )
    rows = []
    print(f"30D reference logZ={truth:.8f}; box-tail bound={bound:.3g}", flush=True)
    for nlive in args.nlive:
        proposal, pilot_calls, fit_time = None, 0, 0.0
        for repeat in range(args.repeats):
            directory = output / f"nlive_{nlive}_repeat_{repeat}"
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Dynesty nlive={nlive}, repeat={repeat + 1}", flush=True)
            baseline, posterior = run_dynesty(
                shell,
                nlive,
                seed_for(args.seed, 1, nlive, repeat),
                args.dlogz,
                directory,
            )
            baseline.update(
                nlive=nlive,
                repeat=repeat,
                reference_logz=truth,
                error=baseline["logz"] - truth,
                ncall_cold_start=baseline["ncall_direct"],
            )
            rows.append(baseline)
            save_rows(rows, output)
            print(json.dumps(baseline), flush=True)
            if proposal is None:
                start = time.perf_counter()
                training = posterior[::10]
                covariance = np.cov(training, rowvar=False) + 1e-6 * np.eye(30)
                proposal = GaussianProposal(training.mean(axis=0), covariance)
                fit_time = time.perf_counter() - start
                pilot_calls = baseline["ncall_direct"]
                np.savez_compressed(
                    output / f"proposal_{nlive}.npz",
                    mean=proposal.mean,
                    covariance=proposal.covariance,
                    training=training,
                )
            print(f"nismo nlive={nlive}, repeat={repeat + 1}", flush=True)
            row = run_current(
                shell,
                proposal,
                nlive,
                seed_for(args.seed, 2, nlive, repeat),
                args,
                directory,
            )
            row.update(
                nlive=nlive,
                repeat=repeat,
                reference_logz=truth,
                error=row["logz"] - truth,
                ncall_training=pilot_calls,
                ncall_cold_start=row["ncall_direct"] + pilot_calls,
                ncall_amortized=row["ncall_direct"] + pilot_calls / args.repeats,
                proposal_fit_time_s=fit_time,
            )
            rows.append(row)
            save_rows(rows, output)
            print(json.dumps(row), flush=True)
    plot_rows(rows, truth, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
