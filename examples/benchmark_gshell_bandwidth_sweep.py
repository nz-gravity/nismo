"""Compare Dynesty rwalk with a NISMO KDE bandwidth sweep on twin Gaussian shells.

Run from the repository with the morph and benchmark extras installed:

    python examples/benchmark_gshell_bandwidth_sweep.py

Both samplers use 100 live points. Each NISMO proposal uses the same thinned
Dynesty posterior, fit seed, and sampler seed. A scale of 1 uses Silverman's
bandwidth; larger values multiply it. The work axis counts each sampler's
likelihood evaluations, excluding Dynesty training from the NISMO counts.
Histories accumulate dead-point evidence, then add the final live contribution.
The first two NISMO posterior coordinates are saved for an overlay corner plot.
Use --plot-only to redraw the figures from the saved results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from benchmark_gaussian_shell import reference_logz
from benchmark_gshell_diagnostics import (
    TwinGaussianShell,
    build_nismo_model,
    check_morph_environment,
    deterministic_seed,
    fit_morph_proposal,
    package_version,
    prepare_training_samples,
    run_dynesty,
    run_nismo,
)

NLIVE = 100
POSTERIOR_DRAWS = 10_000
MOVE_WEIGHTS = {"de": 0.8, "stretch": 0.0, "rwalk": 0.2}
TRACE_FIELDS = ("method", "bandwidth_scale", "iteration", "ncall", "logz", "stage")
SUMMARY_FIELDS = (
    "method",
    "bandwidth_scale",
    "seed",
    "status",
    "termination_reason",
    "logz",
    "logzerr",
    "logz_minus_reference",
    "ncall",
    "niter",
    "runtime_s",
    "proposal_fit_time_s",
    "message",
)


def append_rows(path, fields, rows):
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def save_run(output_dir, run, statistics, true_logz):
    identity = {key: run[key] for key in ("method", "bandwidth_scale")}
    calls, logz = statistics["evidence_trace"]
    trace = [
        dict(identity, iteration=i, ncall=int(ncall), logz=value, stage="dead")
        for i, (ncall, value) in enumerate(zip(calls, logz, strict=True), start=1)
    ]
    trace.append(
        dict(
            identity,
            iteration=statistics["niter"],
            ncall=statistics["ncall"],
            logz=statistics["logz"],
            stage="final",
        )
    )
    append_rows(output_dir / "evidence_trace.csv", TRACE_FIELDS, trace)

    for key in ("logz", "logzerr", "ncall", "niter", "runtime_s"):
        run[key] = statistics[key]
    run["logz_minus_reference"] = run["logz"] - true_logz
    append_rows(output_dir / "summary.csv", SUMMARY_FIELDS, [run])
    print(
        f"  logZ={run['logz']:.5f}; error={run['logz_minus_reference']:+.5f}; "
        f"calls={run['ncall']:,}; {run['termination_reason']}",
        flush=True,
    )


def plot_sweep(output_dir: Path, show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    traces = {}
    with (output_dir / "evidence_trace.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for row in csv.DictReader(stream):
            key = row["method"], row["bandwidth_scale"]
            traces.setdefault(key, []).append((int(row["ncall"]), float(row["logz"])))

    scales = config["bandwidth_scales"]
    reference = config["reference_logz"]
    palette = plt.colormaps["viridis"](np.linspace(0.12, 0.82, len(scales)))
    colors = dict(zip(scales, palette, strict=True))
    fig, (history_ax, scale_ax) = plt.subplots(
        1,
        2,
        figsize=(12, 5.2),
        width_ratios=(1.6, 1),
        layout="constrained",
    )
    fig.suptitle(
        f"{config['ndim']}D twin Gaussian shells · {config['nlive']} live points"
    )
    for ax in (history_ax, scale_ax):
        ax.axhline(0, color="0.6", linewidth=1, linestyle=":", label="Radial reference")
        ax.grid(alpha=0.15)
        ax.set_ylabel(r"$\log Z - \log Z_{\mathrm{ref}}$")

    for row in summaries:
        key = row["method"], row["bandwidth_scale"]
        is_dynesty = row["method"] == "dynesty"
        scale = None if is_dynesty else float(row["bandwidth_scale"])
        color = "#333333" if is_dynesty else colors[scale]
        label = "Dynesty rwalk" if is_dynesty else f"NISMO {scale:g}×"
        if row["status"] == "failed":
            scale_ax.scatter(
                scale,
                0.06,
                transform=scale_ax.get_xaxis_transform(),
                marker="x",
                color=color,
            )
            scale_ax.annotate(
                "Failed",
                (scale, 0.06),
                xycoords=scale_ax.get_xaxis_transform(),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=8,
            )
            continue

        ncall, logz = np.asarray(traces[key]).T
        error = logz - reference
        valid = np.isfinite(error) & (ncall > 0)
        complete = row["status"] == "success"
        style = "-" if complete else "--"
        marker = "o" if complete else "x"
        if not complete:
            label += " (incomplete)"
        uncertainty = float(row["logzerr"])
        history_ax.plot(
            ncall[valid],
            error[valid],
            color=color,
            linestyle=style,
            label=label,
        )
        history_ax.scatter(ncall[-1], error[-1], color=color, marker=marker, zorder=3)
        if not is_dynesty:
            scale_ax.errorbar(
                scale,
                error[-1],
                color=color,
                fmt=marker,
                capsize=3,
                zorder=3,
                yerr=uncertainty if complete and math.isfinite(uncertainty) else None,
            )

    history_ax.set(
        title="Accumulated evidence and final estimates",
        xlabel="Likelihood calls during sampling",
        xscale="log",
    )
    history_ax.set_yscale("symlog", linthresh=1)
    history_ax.margins(y=0.02)
    history_ax.legend(loc="lower right", fontsize=8)
    scale_ax.set(
        title="NISMO final evidence by bandwidth",
        xlabel="Silverman bandwidth multiplier",
    )
    scale_ax.set_xscale("log")
    scale_ax.set_xticks(scales, [f"{scale:g}×" for scale in scales])
    scale_ax.xaxis.set_minor_formatter(NullFormatter())
    scale_ax.legend(fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"evidence_convergence.{extension}", dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def plot_posterior_corner(output_dir: Path, show: bool) -> None:
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    scales = config["bandwidth_scales"]
    palette = np.linspace(0.12, 0.82, len(scales))
    series = []
    for scale, shade in zip(scales, palette, strict=True):
        path = output_dir / f"posterior_scale_{scale}.npy"
        if path.is_file():
            series.append((scale, shade, np.load(path)[:, :2]))
    if not series:
        print("Corner plot unavailable: no saved two-coordinate NISMO posteriors.")
        return

    import corner
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    combined = np.concatenate([samples for _, _, samples in series])
    lower, upper = combined.min(axis=0), combined.max(axis=0)
    padding = np.maximum(0.03 * (upper - lower), 1e-6)
    limits = list(zip(lower - padding, upper + padding, strict=True))
    fig = plt.figure(figsize=(6, 6))
    handles = []
    for scale, shade, samples in series:
        color = plt.colormaps["viridis"](shade)
        corner.corner(
            samples,
            fig=fig,
            color=color,
            range=limits,
            bins=40,
            labels=[r"$x_1$", r"$x_2$"],
            levels=(0.5, 0.9),
            smooth=1,
            plot_datapoints=False,
            plot_density=False,
            no_fill_contours=True,
            hist_kwargs={"density": True, "linewidth": 1.4},
        )
        handles.append(Line2D([], [], color=color, label=f"{scale:g}×"))
    fig.suptitle(f"{config['ndim']}D twin-shell posterior")
    fig.legend(
        handles=handles,
        title="Bandwidth",
        loc="upper right",
        bbox_to_anchor=(0.94, 0.86),
        frameon=False,
    )
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"posterior_bandwidth_corner.{extension}", dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def run_bandwidth(
    *,
    scale,
    model,
    training,
    fit_seed,
    seed,
    dlogz,
    max_iterations,
    progress,
    morph_phase=False,
    morph_batch_size=300_000,
    save_posterior=True,
):
    proposal, fit_time = fit_morph_proposal(
        nismo_model=model,
        training_samples=training,
        seed=fit_seed,
        bandwidth_scale=scale,
        bw=None,
    )
    collect_posterior = save_posterior and len(model.parameter_names) >= 2
    statistics, posterior = run_nismo(
        nismo_model=model,
        importance_proposal=proposal,
        nlive=NLIVE,
        seed=seed,
        dlogz=dlogz,
        max_iterations=max_iterations,
        progress=progress,
        collect_posterior=collect_posterior,
        posterior_samples=POSTERIOR_DRAWS,
        move_weights=MOVE_WEIGHTS,
        walk_n_steps=None,
        de_adapt=True,
        move_adapt=True,
        de_retries=3,
        stretch_scale=1.3,
        morph_phase=morph_phase,
        morph_batch_size=morph_batch_size,
        collect_evidence_trace=True,
    )
    return statistics, fit_time, posterior


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bandwidth-scales",
        nargs="+",
        type=float,
        default=[1.0, 1.25, 1.5, 2.0, 3.0],
        help="NISMO multipliers on the fitted Silverman bandwidths.",
    )
    parser.add_argument("--ndim", type=int, default=30, help="Twin-shell dimension.")
    parser.add_argument("--seed", type=int, default=20260805, help="Base seed.")
    parser.add_argument(
        "--dlogz", type=float, default=0.1, help="Evidence stopping tolerance."
    )
    parser.add_argument(
        "--training-thin", type=int, default=5, help="Dynesty posterior thinning."
    )
    parser.add_argument(
        "--max-iterations", type=int, default=100_000, help="NISMO iteration limit."
    )
    parser.add_argument(
        "--morph-phase", action="store_true", help="Enable the initial Morph pool."
    )
    parser.add_argument(
        "--morph-batch-size",
        type=int,
        default=300_000,
        help="Number of proposals generated for the Morph pool.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("out/gshell_bandwidth_sweep"),
        help="Results directory. Use an empty directory for a new run.",
    )
    parser.add_argument(
        "--progress", action="store_true", help="Show sampler progress."
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="Plot the saved results."
    )
    parser.add_argument(
        "--show", action="store_true", help="Display the plot interactively."
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    if args.plot_only:
        plot_sweep(output_dir, args.show)
        plot_posterior_corner(output_dir, args.show)
        return 0

    scales = sorted(args.bandwidth_scales)
    if any(not math.isfinite(s) or s <= 0 for s in scales) or len(set(scales)) != len(
        scales
    ):
        parser.error("--bandwidth-scales must contain distinct, finite positive values")
    if not math.isfinite(args.dlogz) or args.dlogz <= 0:
        parser.error("--dlogz must be finite and positive")
    if args.seed < 0 or min(args.ndim, args.training_thin, args.max_iterations) < 1:
        parser.error(
            "seed must be nonnegative and dimension, thinning, and iteration limit positive"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            f"choose an empty output directory or use --plot-only: {output_dir}"
        )
    check_morph_environment()
    if args.morph_batch_size < (NLIVE if args.morph_phase else 1):
        parser.error(
            "--morph-batch-size must be positive and at least 100 with --morph-phase"
        )

    shell = TwinGaussianShell(
        ndim=args.ndim,
        prior_half_width=6.0,
        shell_width=0.1,
        shell_radius=2.0,
        center_offset=3.5,
    )
    true_logz, truncation_bound = reference_logz(args.ndim)
    pilot_seed, nismo_seed, fit_seed = (
        deterministic_seed(args.seed, method_code=code, nlive=NLIVE, repeat=0)
        for code in (1, 2, 3)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "nlive": NLIVE,
        "ndim": args.ndim,
        "bandwidth_scales": scales,
        "seed": args.seed,
        "pilot_seed": pilot_seed,
        "nismo_seed": nismo_seed,
        "fit_seed": fit_seed,
        "dlogz": args.dlogz,
        "training_thin": args.training_thin,
        "max_iterations": args.max_iterations,
        "move_weights": MOVE_WEIGHTS,
        "morph_phase": args.morph_phase,
        "morph_batch_size": args.morph_batch_size,
        "reference_logz": true_logz,
        "reference_box_truncation_bound": truncation_bound,
        "versions": {
            name: package_version(name)
            for name in ("dynesty", "morphZ", "numpy", "scipy")
        },
    }
    with (output_dir / "config.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(f"Dynesty rwalk pilot with {NLIVE} live points", flush=True)
    pilot, posterior = run_dynesty(
        model=shell,
        nlive=NLIVE,
        seed=pilot_seed,
        dlogz=args.dlogz,
        bound="multi",
        walks=None,
        facc=0.5,
        progress=args.progress,
        collect_posterior=True,
        collect_evidence_trace=True,
    )
    save_run(
        output_dir,
        {
            "method": "dynesty",
            "bandwidth_scale": "",
            "seed": pilot_seed,
            "status": "success",
            "termination_reason": "dlogz",
        },
        pilot,
        true_logz,
    )
    training = prepare_training_samples(
        posterior,
        thin=args.training_thin,
        max_samples=0,
        seed=fit_seed,
    )
    model = build_nismo_model(shell)

    all_complete = True
    for scale in scales:
        print(f"NISMO with {NLIVE} live points and {scale:g}× bandwidth", flush=True)
        run = {"method": "nismo", "bandwidth_scale": scale, "seed": nismo_seed}
        try:
            stats, run["proposal_fit_time_s"], samples = run_bandwidth(
                scale=scale,
                model=model,
                training=training,
                fit_seed=fit_seed,
                seed=nismo_seed,
                dlogz=args.dlogz,
                max_iterations=args.max_iterations,
                progress=args.progress,
                morph_phase=args.morph_phase,
                morph_batch_size=args.morph_batch_size,
            )
        except Exception as error:
            all_complete = False
            message = f"{type(error).__name__}: {error}"
            print(f"  {message}", file=sys.stderr, flush=True)
            append_rows(
                output_dir / "summary.csv",
                SUMMARY_FIELDS,
                [
                    dict(run, status="failed", message=message),
                ],
            )
            continue
        all_complete &= stats["success"]
        run.update(
            status="success" if stats["success"] else "incomplete",
            termination_reason=stats["termination_reason"],
        )
        if stats["success"] and samples is not None:
            np.save(output_dir / f"posterior_scale_{scale}.npy", samples[:, :2])
        save_run(output_dir, run, stats, true_logz)

    plot_sweep(output_dir, args.show)
    plot_posterior_corner(output_dir, args.show)
    print(f"Results saved to {output_dir}", flush=True)
    return 0 if all_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
