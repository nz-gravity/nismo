#!/usr/bin/env python3
"""Train fixed Morph importance on an rwalk/act-walk or pocoMC posterior and run NIS.

Use --sample act-walk --act-nact 10 --nact 2 for a shorter ACT-tracked
chain (standard target: 50 ACTs; nact controls thinning, not chain length).

Uses the eight sampled PP coordinates and the injection, waveform, noise and
priors from this folder's pp_setup.py. Run from the repository root with
``uv run --locked --extra lvk --extra benchmark --extra morph python
examples/lvk/rwalk_morph_demo.py 48 --output-dir /tmp/lvk-rwalk``.
This is a pilot comparison; agreement with the training run is not validation.
The run saves posterior and importance-distribution comparison plots (PNG by default).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from nismo import MorphImportance, NestedImportanceSampler, NISResult
from nismo.moves import MoveWeights

LOCAL_MOVE_WEIGHTS = {"de": 0.8, "stretch": 0.20, "rwalk": 0.0}
PLOT_LABELS = {
    "chirp_mass": r"$\mathcal{M}\ [M_\odot]$",
    "mass_ratio": r"$q$",
    "a_1": r"$a_1$",
    "a_2": r"$a_2$",
    "tilt_1": r"$\theta_1\ [\mathrm{rad}]$",
    "tilt_2": r"$\theta_2\ [\mathrm{rad}]$",
    "phi_12": r"$\phi_{12}\ [\mathrm{rad}]$",
    "phi_jl": r"$\phi_{JL}\ [\mathrm{rad}]$",
}


def load_truth(analysis_dir: Path, index: int, names) -> dict[str, float]:
    import pandas as pd

    injections = pd.read_csv(analysis_dir / "injections.csv", index_col=0)
    row = injections.iloc[index]
    return {name: float(row[name]) for name in names}


def load_lvk_helpers(analysis_dir: Path):
    """Load sibling files without relying on the caller's working directory."""

    def load(name: str):
        path = analysis_dir / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"LVK helper is missing: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("pp_setup").load_simulation, load("nismo_computation")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def model_fingerprint(likelihood, priors) -> str:
    """Identify priors, waveform and the actual detector noise realization."""
    digest = hashlib.sha256(repr(priors).encode())
    digest.update(repr(likelihood.waveform_generator.waveform_arguments).encode())
    for ifo in likelihood.interferometers:
        digest.update(ifo.name.encode())
        digest.update(str(ifo.strain_data.start_time).encode())
        for values in (
            ifo.frequency_array,
            ifo.frequency_domain_strain,
            ifo.power_spectral_density_array,
            ifo.frequency_mask,
        ):
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def validate_mass_constraints(priors) -> None:
    """Ensure omitted component-mass constraints are redundant over Mc/q."""
    if set(priors.constraint_keys) != {"mass_1", "mass_2"}:
        raise ValueError("this demo requires only component-mass constraints")
    mc, q = priors["chirp_mass"], priors["mass_ratio"]
    for chirp_mass in (mc.minimum, mc.maximum):
        for mass_ratio in (q.minimum, q.maximum):
            mass_1 = chirp_mass * (1 + mass_ratio) ** 0.2 / mass_ratio**0.6
            for key, mass in (("mass_1", mass_1), ("mass_2", mass_1 * mass_ratio)):
                if not priors[key].minimum <= mass <= priors[key].maximum:
                    raise ValueError(
                        "non-redundant mass constraints need normalization"
                    )


def make_rough_sampling_method(args):
    """Keep Bilby's walk semantics while using Dynesty's public v3 interface."""
    if args.sample == "rwalk_dynesty":
        from dynesty.internal_samplers import RWalkSampler

        return RWalkSampler(walks=args.walks)
    try:
        from bilby.core.sampler.dynesty3_utils import AcceptanceTrackingRWalk
    except ImportError as exc:
        raise ImportError(
            "Bilby walk modes require Bilby >= 2.8 with Dynesty >= 3; "
            "install this repository's locked LVK/benchmark dependencies"
        ) from exc
    if args.sample == "rwalk":
        return AcceptanceTrackingRWalk(
            nact=args.nact,
            maxmcmc=args.maxmcmc,
            proposals=["diff"],
        )
    path = Path(__file__).with_name("lvk_act_walk.py")
    spec = importlib.util.spec_from_file_location("lvk_act_walk", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ConfigurableACTWalk(
        nact=args.nact,
        act_nact=args.act_nact,
        maxmcmc=args.maxmcmc,
        proposals=["diff"],
    )


def run_rough(model, priors, args, outdir: Path, fingerprint: str):
    import dynesty
    from dynesty.utils import resample_equal

    started = time.perf_counter()
    verbose = not args.no_verbose
    last_update = started
    ncall = args.nlive
    niter = 0
    if verbose:
        print(f"{args.sample} | initializing", file=sys.stderr, flush=True)
    rng = np.random.default_rng(args.rough_seed)
    names = model.parameter_names
    sampler = dynesty.NestedSampler(
        lambda x: model.log_likelihood(np.asarray(x)),
        lambda u: np.asarray(priors.rescale(names, u)),
        model.ndim,
        nlive=args.nlive,
        sample=make_rough_sampling_method(args),
        bound="multi",
        rstate=rng,
        periodic=[
            i for i, name in enumerate(names) if priors[name].boundary == "periodic"
        ]
        or None,
    )
    # Inspect the dead-point estimate before adding final live points: a call
    # cap must not be mistaken for reaching the requested stopping tolerance.
    for step in sampler.sample(dlogz=args.rough_dlogz, maxcall=args.rough_maxcall):
        niter += 1
        ncall += step.nc
        now = time.perf_counter()
        if verbose and now - last_update >= 0.5:
            print(
                f"\r{args.sample} | iter={niter} | calls={ncall} | logZ={step.logz:.6f}"
                f" | dlogZ={step.delta_logz:.4f}/{args.rough_dlogz:g}"
                f" | {now - started:.1f}s",
                end="",
                file=sys.stderr,
                flush=True,
            )
            last_update = now
    dead = sampler.results
    remaining_dlogz = float(
        np.logaddexp(0, np.max(sampler.live_logl) + dead.logvol[-1] - dead.logz[-1])
    )
    reached_target = remaining_dlogz < args.rough_dlogz
    for _ in sampler.add_live_points():
        pass
    result = sampler.results
    if verbose:
        print(
            f"\r{args.sample} | iter={niter} | calls={int(np.sum(result.ncall))}"
            f" | logZ={result.logz[-1]:.6f}"
            f" | dlogZ={remaining_dlogz:.4f}/{args.rough_dlogz:g}"
            f" | {time.perf_counter() - started:.1f}s"
            f" | {'target reached' if reached_target else 'stopped early'}",
            file=sys.stderr,
            flush=True,
        )
    weights = np.exp(result.logwt - result.logz[-1])
    weights /= weights.sum()
    training = resample_equal(result.samples, weights, rstate=rng)
    log_prior = np.array([model.log_prior(sample) for sample in result.samples])
    np.savez_compressed(
        outdir / "rough.npz",
        samples=result.samples,
        log_likelihood=result.logl,
        log_prior=log_prior,
        weights=weights,
        training=training,
        parameter_names=names,
    )
    info = dict(
        index=args.index,
        fingerprint=fingerprint,
        nlive=args.nlive,
        seed=args.rough_seed,
        sample=args.sample,
        nact=args.nact,
        act_nact=args.act_nact,
        walks=args.walks,
        maxmcmc=args.maxmcmc,
        dlogz=args.rough_dlogz,
        maxcall=args.rough_maxcall,
        final_remaining_dlogz=remaining_dlogz,
        reached_target=reached_target,
        logz=float(result.logz[-1]),
        logzerr=float(result.logzerr[-1]),
        n_likelihood_calls=int(np.sum(result.ncall)),
        seconds=time.perf_counter() - started,
        posterior_ess=float(1 / np.sum(weights**2)),
        n_training=len(training),
        n_unique_training=len(np.unique(training, axis=0)),
    )
    write_json(outdir / "rough.json", info)
    return training, info


def load_saved_rough(source: Path, index: int, fingerprint: str, names, nlive: int):
    """Validate and reuse a finished rough stage without sampling again."""
    rough = json.loads((source / "rough.json").read_text(encoding="utf-8"))
    if (rough["index"], rough["fingerprint"], rough["nlive"]) != (
        index,
        fingerprint,
        nlive,
    ):
        raise ValueError("reused rough run does not match model/index/nlive")
    with np.load(source / "rough.npz", allow_pickle=False) as archive:
        if tuple(str(name) for name in archive["parameter_names"]) != tuple(names):
            raise ValueError("reused rough coordinate order differs")
        training = archive["training"].copy()
    if (
        training.ndim != 2
        or training.shape[1] != len(names)
        or len(training) == 0
        or not np.all(np.isfinite(training))
    ):
        raise ValueError("invalid saved rough training samples")
    return training, rough


RESUME_OPTIONS = (
    "nis_samps",
    "nis_nlive",
    "pocomc_dir",
    "nlive",
    "rough_seed",
    "nismo_seed",
    "posterior_seed",
    "rough_dlogz",
    "sample",
    "nact",
    "act_nact",
    "walks",
    "maxmcmc",
    "rough_maxcall",
    "bandwidth_scale",
    "bw",
    "morph_phase",
    "morph_batch_size",
    "move_weights",
    "move_adapt",
    "dlogz",
    "max_iterations",
)


def restore_resume_settings(outdir: Path, args) -> None:
    """Keep the original run settings and guard against overwriting results."""
    if not outdir.is_dir():
        raise FileNotFoundError(f"resume output directory is missing: {outdir}")
    if not (outdir / "settings.json").is_file():
        raise FileNotFoundError(f"cannot resume without {outdir / 'settings.json'}")
    saved = json.loads((outdir / "settings.json").read_text(encoding="utf-8"))
    stem = "training" if saved.get("nis_samps", "rwalk") == "pocomc" else "rough"
    for name in (f"{stem}.json", f"{stem}.npz"):
        if not (outdir / name).is_file():
            raise FileNotFoundError(f"cannot resume without {outdir / name}")
    if (outdir / "summary.json").exists() or (outdir / "nismo/result.npz").exists():
        raise FileExistsError(
            "NISMO result already exists; use --plots-only to redraw it"
        )
    if saved.get("nis_samps", "rwalk") not in ("rwalk", "pocomc"):
        raise ValueError("resume requires settings from rwalk_morph_demo.py")
    if saved["index"] != args.index:
        raise ValueError("resume index differs from the saved run")
    for name in RESUME_OPTIONS:
        if name in saved:
            setattr(args, name, saved[name])
    if args.sample == "act-walk" and args.nact >= args.act_nact:
        raise ValueError(
            "saved act-walk thinning must be smaller than the chain target"
        )
    if args.pocomc_dir is not None:
        args.pocomc_dir = Path(args.pocomc_dir)


def training_paths(source: Path):
    """Use the saved training snapshot, falling back to older rwalk archives."""
    stem = "training" if (source / "training.npz").is_file() else "rough"
    return source / f"{stem}.npz", source / f"{stem}.json"


def prepare_pocomc_training(
    source: Path,
    outdir: Path,
    model,
    index: int,
    fingerprint: str,
):
    """Validate cached target evaluations and snapshot equal-weight training."""
    samples, logz, logzerr, _ = load_pocomc_posterior(
        source,
        index,
        model.parameter_names,
        required=True,
    )
    table = np.loadtxt(source / "posterior_samples.txt", ndmin=2)
    indices = np.linspace(0, len(samples) - 1, min(5, len(samples)), dtype=int)
    for column, evaluate in ((-3, model.log_likelihood), (-2, model.log_prior)):
        actual = np.array([evaluate(samples[i]) for i in indices])
        if not np.allclose(actual, table[indices, column], rtol=0, atol=1e-5):
            raise ValueError(
                "pocoMC cached likelihood/prior differs from the current model"
            )
    summary_path = source / "summary.json"
    original = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    info = dict(
        source="pocomc",
        source_dir=str(source),
        index=index,
        fingerprint=fingerprint,
        logz=logz,
        logzerr=logzerr,
        reached_target=True,
        seconds=original.get("runtime_seconds", 0.0),
        n_likelihood_calls=original.get("n_likelihood_calls"),
        n_training=len(samples),
        n_unique_training=len(np.unique(samples, axis=0)),
        model_check_samples=len(indices),
    )
    np.savez_compressed(
        outdir / "training.npz",
        samples=samples,
        training=samples,
        weights=np.full(len(samples), 1 / len(samples)),
        log_likelihood=table[:, -3],
        log_prior=table[:, -2],
        parameter_names=model.parameter_names,
    )
    write_json(outdir / "training.json", info)
    return samples, info


def load_saved_pocomc_training(outdir: Path, index: int, fingerprint: str, names):
    info = json.loads((outdir / "training.json").read_text(encoding="utf-8"))
    if (info["index"], info["fingerprint"], info["source"]) != (
        index,
        fingerprint,
        "pocomc",
    ):
        raise ValueError("saved pocoMC training does not match model/index/source")
    with np.load(outdir / "training.npz", allow_pickle=False) as archive:
        if tuple(archive["parameter_names"]) != tuple(names):
            raise ValueError("saved pocoMC training coordinate order differs")
        samples = archive["training"].copy()
    if (
        samples.ndim != 2
        or samples.shape[1] != len(names)
        or not len(samples)
        or not np.all(np.isfinite(samples))
    ):
        raise ValueError("invalid saved pocoMC training samples")
    return samples, info


def save_equal_weight_posterior(result: NISResult, path: Path, seed: int):
    """Save a reproducible resample of the current weighted posterior."""
    equal = result.resample_posterior(len(result.samples), seed=seed)
    np.savez_compressed(
        path,
        samples=equal,
        weights=np.full(len(equal), 1 / len(equal)),
        parameter_names=result.parameter_names,
        seed=seed,
        method="NISResult.resample_posterior",
    )
    return equal


def save_importance_samples(importance, path: Path, n: int, seed: int):
    """Save unconditioned draws from the fitted importance distribution."""
    samples = importance.sample(n, np.random.default_rng(seed))
    np.savez_compressed(
        path,
        samples=samples,
        parameter_names=importance.parameter_names,
        seed=seed,
    )
    return samples


def load_reference_posterior(reference_dir: Path, index: int, names):
    """Read the equal-weight Bilby posterior, evidence, and target log PDF."""
    path = reference_dir / f"seed_{index}_dynesty_result.json"
    if not path.is_file():
        print(f"No reference posterior for injection {index}: {path}", flush=True)
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if tuple(data.get("search_parameter_keys", ())) != tuple(names):
        raise ValueError(f"reference coordinate order differs: {path}")
    columns = data["posterior"]["content"]
    samples = np.column_stack([columns[name] for name in names]).astype(float)
    if samples.ndim != 2 or samples.shape[0] == 0 or not np.all(np.isfinite(samples)):
        raise ValueError(f"invalid reference posterior samples: {path}")
    logz = float(data["log_evidence"])
    logzerr = float(data["log_evidence_err"])
    if not np.isfinite(logz) or not np.isfinite(logzerr) or logzerr < 0:
        raise ValueError(f"invalid reference evidence: {path}")
    log_pdf = None
    if {"log_likelihood", "log_prior"} <= columns.keys():
        # Bilby's stored posterior likelihood is noise-relative. Its evidence
        # is absolute, so restore the noise term before normalizing.
        log_noise = float(data.get("log_noise_evidence", 0.0))
        log_pdf = (
            np.asarray(columns["log_likelihood"], dtype=float)
            + np.asarray(columns["log_prior"], dtype=float)
            + log_noise
            - logz
        )
        if log_pdf.shape != (len(samples),) or not np.all(np.isfinite(log_pdf)):
            raise ValueError(f"invalid reference posterior log PDF: {path}")
    return samples, logz, logzerr, log_pdf


def load_pocomc_posterior(run_dir: Path, index: int, names, *, required=False):
    """Read the equal-weight pocoMC text export for this injection."""
    sample_path = run_dir / "posterior_samples.txt"
    evidence_path = run_dir / "evidence.txt"
    if not sample_path.is_file() and not evidence_path.is_file() and not required:
        return None
    for path in (sample_path, evidence_path):
        if not path.is_file():
            raise FileNotFoundError(f"incomplete pocoMC result: {path}")
    with sample_path.open(encoding="utf-8") as stream:
        stream.readline()  # Definition of log_pdf from pocomc_analysis.py.
        columns = stream.readline().removeprefix("#").split()
    expected = [*names, "log_likelihood", "log_prior", "log_pdf"]
    if columns != expected:
        raise ValueError(f"pocoMC coordinate order or columns differ: {sample_path}")
    table = np.loadtxt(sample_path, ndmin=2)
    if (
        table.shape[1] != len(expected)
        or not len(table)
        or not np.all(np.isfinite(table))
    ):
        raise ValueError(f"invalid pocoMC posterior samples: {sample_path}")
    evidence = np.asarray(np.loadtxt(evidence_path), dtype=float)
    if evidence.shape != (2,) or not np.all(np.isfinite(evidence)) or evidence[1] < 0:
        raise ValueError(f"invalid pocoMC evidence: {evidence_path}")
    logz, logzerr = map(float, evidence)
    if not np.allclose(
        table[:, -3] + table[:, -2] - logz,
        table[:, -1],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            f"pocoMC log PDF differs from likelihood/prior/evidence: {sample_path}"
        )
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("index") != index or tuple(
            summary.get("parameter_names", ())
        ) != tuple(names):
            raise ValueError(
                f"pocoMC summary is for another injection or model: {summary_path}"
            )
    return table[:, : len(names)], logz, logzerr, table[:, -1]


def save_posterior_overlay(
    plots, names, truth, datasets, log_pdf_data, suffixes, stem, title
):
    """Draw one posterior comparison with a shared corner and log PDF layout."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, NullLocator
    from scipy.ndimage import gaussian_filter

    for label, points, weights, _ in datasets:
        if (
            points.ndim != 2
            or points.shape[1] != len(names)
            or not np.all(np.isfinite(points))
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1)
        ):
            raise ValueError(f"invalid {label} plotting samples or weights")

    ranges = []
    for i in range(len(names)):
        ends = [truth[i]]
        for _, points, _, _ in datasets:
            ends.extend(np.quantile(points[:, i], [0.001, 0.999]))
        lo, hi = min(ends), max(ends)
        if hi <= lo:
            delta = max(abs(lo) * 1e-6, 1e-12)
            lo, hi = lo - delta, hi + delta
        pad = 0.08 * (hi - lo)
        ranges.append((lo - pad, hi + pad))
    bins = [np.linspace(lo, hi, 37) for lo, hi in ranges]

    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(15, 15), squeeze=False)
    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            if row < col:
                ax.set_visible(False)
                continue
            for _label, points, weights, color in datasets:
                if row == col:
                    ax.hist(
                        points[:, col],
                        bins=bins[col],
                        weights=weights,
                        density=True,
                        histtype="stepfilled",
                        color=color,
                        alpha=0.14,
                        linewidth=0,
                    )
                    ax.hist(
                        points[:, col],
                        bins=bins[col],
                        weights=weights,
                        density=True,
                        histtype="step",
                        color=color,
                        lw=1.6,
                    )
                else:
                    hist, xedges, yedges = np.histogram2d(
                        points[:, col],
                        points[:, row],
                        bins=(bins[col], bins[row]),
                        weights=weights,
                    )
                    hist = gaussian_filter(hist, sigma=1.0, mode="constant")
                    levels = density_levels(hist)
                    if levels:
                        xcentres = (xedges[:-1] + xedges[1:]) / 2
                        ycentres = (yedges[:-1] + yedges[1:]) / 2
                        upper = np.nextafter(hist.max(), np.inf)
                        fill_colors = (
                            [to_rgba(color, 0.28)]
                            if len(levels) == 1
                            else [to_rgba(color, 0.14), to_rgba(color, 0.38)]
                        )
                        ax.contourf(
                            xcentres,
                            ycentres,
                            hist.T,
                            levels=[*levels, upper],
                            colors=fill_colors,
                        )
                        ax.contour(
                            xcentres,
                            ycentres,
                            hist.T,
                            levels=levels,
                            colors=[color],
                            linewidths=1.3,
                        )
            ax.axvline(truth[col], color="#111111", ls="--", lw=0.8)
            if row == col:
                ax.set_yticks([])
            else:
                ax.axhline(truth[row], color="#111111", ls="--", lw=0.8)
                ax.plot(truth[col], truth[row], "+", color="#111111", ms=7)
                ax.set_ylim(ranges[row])
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.set_xlim(ranges[col])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelsize=9, length=3)
            if row == n - 1:
                ax.set_xlabel(PLOT_LABELS.get(names[col], names[col]), fontsize=12)
            else:
                ax.set_xticklabels([])
            if col == 0 and row != col:
                ax.set_ylabel(PLOT_LABELS.get(names[row], names[row]), fontsize=12)
            elif col:
                ax.set_yticklabels([])
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=17, y=0.985)
    # The upper triangle is empty in a corner plot; use it for the common
    # target-density comparison without creating a second figure.
    log_ax = fig.add_axes((0.59, 0.61, 0.32, 0.23))

    def weighted_quantiles(values, weights):
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order])
        return np.interp((0.005, 0.995), cumulative, values[order])

    limits = [
        weighted_quantiles(values, weights) for values, weights, _, _ in log_pdf_data
    ]
    log_bins = np.linspace(
        min(limit[0] for limit in limits), max(limit[1] for limit in limits), 50
    )
    if log_bins[0] == log_bins[-1]:
        log_bins = np.linspace(log_bins[0] - 0.5, log_bins[0] + 0.5, 50)
    for values, weights, color, label in log_pdf_data:
        log_ax.hist(
            values,
            bins=log_bins,
            weights=weights,
            density=True,
            histtype="step",
            lw=1.8,
            color=color,
            label=label,
        )
    log_ax.set_title("Posterior log PDF", fontsize=12)
    log_ax.set_xlabel(r"$\log p(\theta\mid d)$")
    log_ax.set_ylabel("Weighted density")
    log_ax.legend(frameon=False, fontsize=10)
    log_ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Patch(facecolor=to_rgba(color, 0.38), edgecolor=color, label=label)
        for label, _, _, color in datasets
    ]
    handles.append(
        Line2D([], [], color="#111111", ls="--", lw=1.2, label="Injected truth")
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        bbox_to_anchor=(0.985, 0.965),
        fontsize=13,
    )
    fig.subplots_adjust(
        left=0.085,
        bottom=0.08,
        right=0.985,
        top=0.91,
        wspace=0.06,
        hspace=0.06,
    )
    for suffix in suffixes:
        fig.savefig(plots / f"{stem}.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_corner_plots(
    outdir: Path,
    index: int,
    analysis_dir: Path,
    rough_dir=None,
    *,
    reference_dir: Path | None = None,
    pocomc_dir: Path | None = None,
    plot_format: str = "png",
    show_rwalk: bool = False,
):
    """Save separate NISMO comparisons against Dynesty and PocoMC."""
    import matplotlib

    matplotlib.use("Agg")

    report = json.loads((outdir / "summary.json").read_text(encoding="utf-8"))
    result_dir = outdir / "nismo"
    if "nismo" not in report and "morphnis" in report:
        report["nismo"] = report["morphnis"]
        result_dir = outdir / "morphnis"
    training_info = report.get("training", report.get("rough"))
    is_rwalk = training_info.get("source", "rwalk") == "rwalk"
    pilot_label = training_info.get("sample", "rwalk")
    if training_info["index"] != index:
        raise ValueError("plot index differs from the saved injection index")
    if rough_dir is None:
        rough_dir = (
            outdir
            if any((outdir / name).is_file() for name in ("training.npz", "rough.npz"))
            else Path(report["rough_source"])
        )
    training_path, training_info_path = training_paths(rough_dir)
    with np.load(training_path, allow_pickle=False) as archive:
        rough = archive["samples"].copy()
        rough_weights = archive["weights"].copy()
        rough_log_likelihood = archive["log_likelihood"].copy()
        rough_log_prior = (
            archive["log_prior"].copy() if "log_prior" in archive else None
        )
        names = tuple(str(name) for name in archive["parameter_names"])
    if rough_log_prior is None:
        # Older rough archives saved likelihoods but not priors. Reconstruct
        # the sampled-coordinate prior without evaluating the waveform.
        from bilby.core.prior import PriorDict
        from bilby.gw.prior import BBHPriorDict

        priors = BBHPriorDict(str(analysis_dir / "pp.prior"))
        sampled_priors = PriorDict(dictionary={name: priors[name] for name in names})
        rough_log_prior = np.array(
            [
                sampled_priors.ln_prob(dict(zip(names, map(float, point), strict=True)))
                for point in rough
            ],
            dtype=float,
        )
    rough_info = json.loads(training_info_path.read_text(encoding="utf-8"))
    if rough_info["fingerprint"] != report["fingerprint"]:
        raise ValueError("rough and nismo model fingerprints differ")

    result = NISResult.load(result_dir)
    if tuple(result.parameter_names) != names:
        raise ValueError("rough and nismo coordinate orders differ")
    equal_path = result_dir / "equal_weight_posterior.npz"
    if not equal_path.is_file():
        seed = report["nismo"].get("posterior_resample_seed", 91023)
        save_equal_weight_posterior(result, equal_path, seed)
    with np.load(equal_path, allow_pickle=False) as archive:
        if tuple(str(name) for name in archive["parameter_names"]) != names:
            raise ValueError("equal-weight nismo coordinate order differs")
        equal = archive["samples"].copy()

    importance_path = outdir / "importance_samples.npz"
    if not importance_path.is_file():
        # Older runs predate saved proposal draws. Recreate the fixed fit from
        # its original training rows and recorded fit settings.
        proposal = json.loads((outdir / "proposal.json").read_text(encoding="utf-8"))
        if tuple(proposal["parameter_names"]) != names:
            raise ValueError("importance coordinate order differs")
        with np.load(training_path, allow_pickle=False) as archive:
            training = archive["training"].copy()
        importance = MorphImportance.fit(
            training,
            parameter_names=names,
            seed=proposal["fit_seed"],
            bandwidth_scale=proposal["bandwidth_scale"],
            bw=proposal.get("bw"),
        )
        save_importance_samples(
            importance,
            importance_path,
            max(5000, len(training)),
            proposal["fit_seed"],
        )
    with np.load(importance_path, allow_pickle=False) as archive:
        if tuple(str(name) for name in archive["parameter_names"]) != names:
            raise ValueError("importance sample coordinate order differs")
        importance_samples = archive["samples"].copy()
    if (
        importance_samples.ndim != 2
        or importance_samples.shape[1] != len(names)
        or len(importance_samples) == 0
        or not np.all(np.isfinite(importance_samples))
    ):
        raise ValueError("invalid importance samples")

    reference_dir = reference_dir or analysis_dir / "post_comp"
    if reference_dir.is_dir():
        reference = load_reference_posterior(reference_dir, index, names)
    else:
        print(f"No reference posterior directory: {reference_dir}", flush=True)
        reference = None
    if not is_rwalk and pocomc_dir is None:
        # The snapshot keeps plots reproducible even if the original export moves.
        pocomc = (
            rough,
            rough_info["logz"],
            rough_info["logzerr"],
            rough_log_likelihood + rough_log_prior - rough_info["logz"],
        )
    else:
        pocomc_required = pocomc_dir is not None
        pocomc_dir = pocomc_dir or analysis_dir / "outdir" / f"seed_{index}" / "pocomc"
        pocomc = load_pocomc_posterior(
            pocomc_dir, index, names, required=pocomc_required
        )
    truth_map = load_truth(analysis_dir, index, names)
    truth = np.asarray([truth_map[name] for name in names])
    rough_weights = np.asarray(rough_weights, dtype=float)
    rough_weights /= rough_weights.sum()
    morph_weights = result.posterior_weights
    rough_log_pdf = rough_log_likelihood + rough_log_prior - rough_info["logz"]
    morph_log_pdf = (
        np.concatenate(
            (
                result.dead_log_likelihood + result.dead_log_prior,
                result.final_live_log_likelihood + result.final_live_log_prior,
            )
        )
        - report["nismo"]["logz"]
    )
    log_pdf_data = []
    for label, values, weights, color in (
        (f"Training {pilot_label}", rough_log_pdf, rough_weights, "#0072B2"),
        ("NISMO", morph_log_pdf, morph_weights, "#D55E00"),
    ):
        if (
            values.shape != weights.shape
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1)
            or not np.all(np.isfinite(values[weights > 0]))
        ):
            raise ValueError(f"invalid {label} posterior log PDF or weights")
        positive = weights > 0
        if label != f"Training {pilot_label}" or (show_rwalk and is_rwalk):
            log_pdf_data.append((values[positive], weights[positive], color, label))

    def evidence_label(name, logz, logzerr, *, complete=True):
        status = " (incomplete)" if not complete else ""
        return f"{name}{status}: ln Z = {logz:.2f} ± {logzerr:.2f}"

    datasets = []
    if show_rwalk and is_rwalk:
        datasets.append(
            (
                evidence_label(
                    f"Rough {pilot_label}",
                    rough_info["logz"],
                    rough_info["logzerr"],
                    complete=rough_info["reached_target"],
                ),
                rough,
                rough_weights,
                "#0072B2",
            )
        )
    datasets.append(
        (
            evidence_label(
                "NISMO equal-weight",
                report["nismo"]["logz"],
                report["nismo"]["logzerr"],
                complete=report["nismo"]["converged"],
            ),
            equal,
            np.full(len(equal), 1 / len(equal)),
            "#D55E00",
        )
    )
    nis_dataset = datasets[-1]
    if reference is not None:
        reference_samples, reference_logz, reference_logzerr, reference_log_pdf = (
            reference
        )
        datasets.append(
            (
                evidence_label("Dynesty reference", reference_logz, reference_logzerr),
                reference_samples,
                np.full(len(reference_samples), 1 / len(reference_samples)),
                "#7B2CBF",
            )
        )
        if reference_log_pdf is not None:
            log_pdf_data.append(
                (
                    reference_log_pdf,
                    np.full(len(reference_log_pdf), 1 / len(reference_log_pdf)),
                    "#7B2CBF",
                    "Dynesty reference",
                )
            )
    plots = outdir / "plots"
    plots.mkdir(exist_ok=True)
    suffixes = ("png", "pdf") if plot_format == "both" else (plot_format,)
    save_posterior_overlay(
        plots,
        names,
        truth,
        datasets,
        log_pdf_data,
        suffixes,
        "corner_comparison",
        f"Injection {index} — posterior comparison",
    )
    if pocomc is not None:
        pocomc_samples, pocomc_logz, pocomc_logzerr, pocomc_log_pdf = pocomc
        pocomc_weights = np.full(len(pocomc_samples), 1 / len(pocomc_samples))
        pocomc_dataset = (
            evidence_label("PocoMC", pocomc_logz, pocomc_logzerr),
            pocomc_samples,
            pocomc_weights,
            "#009E73",
        )
        nis_log_pdf = next(entry for entry in log_pdf_data if entry[3] == "NISMO")
        save_posterior_overlay(
            plots,
            names,
            truth,
            [nis_dataset, pocomc_dataset],
            [nis_log_pdf, (pocomc_log_pdf, pocomc_weights, "#009E73", "PocoMC")],
            suffixes,
            "corner_pocomc_comparison",
            f"Injection {index} — NISMO vs PocoMC",
        )
    else:
        for suffix in ("png", "pdf"):
            (plots / f"corner_pocomc_comparison.{suffix}").unlink(missing_ok=True)

    save_importance_comparison(
        plots,
        names,
        rough,
        rough_weights,
        importance_samples,
        truth,
        suffixes,
        training_label=(
            f"Rough {pilot_label} posterior"
            if is_rwalk
            else "PocoMC training posterior"
        ),
    )

    # Remove only files made by earlier versions of this demo.
    obsolete = (
        "corner_before",
        "corner_after",
        "corner_nismo_equal",
        "corner_nismo_resampling_check",
        "corner_threeway_overlay",
        "morph_fit_check",
        "walk_move_weights",
    )
    for stem in obsolete:
        for suffix in ("png", "pdf"):
            (plots / f"{stem}.{suffix}").unlink(missing_ok=True)
    for suffix in {"png", "pdf"} - set(suffixes):
        (plots / f"corner_comparison.{suffix}").unlink(missing_ok=True)
        (plots / f"corner_importance_comparison.{suffix}").unlink(missing_ok=True)
        (plots / f"corner_pocomc_comparison.{suffix}").unlink(missing_ok=True)
    (plots / "weighted_marginals.csv").unlink(missing_ok=True)
    print(f"Saved posterior comparison to {plots}", flush=True)


def save_importance_comparison(
    plots: Path,
    names,
    rough,
    rough_weights,
    importance_samples,
    truth,
    suffixes,
    *,
    training_label="Rough rwalk posterior",
):
    """Overlay the selected training posterior and raw draws from q."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, NullLocator
    from scipy.ndimage import gaussian_filter

    datasets = (
        (training_label, rough, rough_weights, "#0072B2"),
        (
            "Morph importance draws",
            importance_samples,
            np.full(len(importance_samples), 1 / len(importance_samples)),
            "#009E73",
        ),
    )
    n = len(names)
    ranges = []
    for i in range(n):
        ends = [truth[i]]
        for _, points, _, _ in datasets:
            ends.extend(np.quantile(points[:, i], [0.001, 0.999]))
        lo, hi = min(ends), max(ends)
        if hi <= lo:
            delta = max(abs(lo) * 1e-6, 1e-12)
            lo, hi = lo - delta, hi + delta
        pad = 0.08 * (hi - lo)
        ranges.append((lo - pad, hi + pad))
    bins = [np.linspace(lo, hi, 37) for lo, hi in ranges]

    fig, axes = plt.subplots(n, n, figsize=(15, 15), squeeze=False)
    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            if row < col:
                ax.set_visible(False)
                continue
            for _, points, weights, color in datasets:
                if row == col:
                    ax.hist(
                        points[:, col],
                        bins=bins[col],
                        weights=weights,
                        density=True,
                        histtype="stepfilled",
                        color=color,
                        alpha=0.14,
                        linewidth=0,
                    )
                    ax.hist(
                        points[:, col],
                        bins=bins[col],
                        weights=weights,
                        density=True,
                        histtype="step",
                        color=color,
                        lw=3,
                    )
                else:
                    hist, xedges, yedges = np.histogram2d(
                        points[:, col],
                        points[:, row],
                        bins=(bins[col], bins[row]),
                        weights=weights,
                    )
                    hist = gaussian_filter(hist, sigma=1.0, mode="constant")
                    levels = density_levels(hist)
                    if levels:
                        xcentres = (xedges[:-1] + xedges[1:]) / 2
                        ycentres = (yedges[:-1] + yedges[1:]) / 2
                        upper = np.nextafter(hist.max(), np.inf)
                        fill_colors = (
                            [to_rgba(color, 0.28)]
                            if len(levels) == 1
                            else [to_rgba(color, 0.14), to_rgba(color, 0.38)]
                        )
                        ax.contourf(
                            xcentres,
                            ycentres,
                            hist.T,
                            levels=[*levels, upper],
                            colors=fill_colors,
                        )
                        ax.contour(
                            xcentres,
                            ycentres,
                            hist.T,
                            levels=levels,
                            colors=[color],
                            linewidths=1.3,
                        )
            ax.axvline(truth[col], color="#111111", ls="--", lw=0.8)
            if row == col:
                ax.set_yticks([])
            else:
                ax.axhline(truth[row], color="#111111", ls="--", lw=0.8)
                ax.plot(truth[col], truth[row], "+", color="#111111", ms=7)
                ax.set_ylim(ranges[row])
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.set_xlim(ranges[col])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelsize=9, length=3)
            if row == n - 1:
                ax.set_xlabel(PLOT_LABELS.get(names[col], names[col]), fontsize=12)
            else:
                ax.set_xticklabels([])
            if col == 0 and row != col:
                ax.set_ylabel(PLOT_LABELS.get(names[row], names[row]), fontsize=12)
            elif col:
                ax.set_yticklabels([])
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{training_label} and Morph importance draws", fontsize=17)
    handles = [
        Patch(facecolor=to_rgba(color, 0.38), edgecolor=color, label=label)
        for label, _, _, color in datasets
    ]
    handles.append(
        Line2D([], [], color="#111111", ls="--", lw=1.2, label="Injected truth")
    )
    fig.legend(
        handles=handles, loc="upper right", frameon=False, bbox_to_anchor=(0.985, 0.965)
    )
    fig.subplots_adjust(
        left=0.085, bottom=0.08, right=0.985, top=0.91, wspace=0.06, hspace=0.06
    )
    for suffix in suffixes:
        fig.savefig(
            plots / f"corner_importance_comparison.{suffix}",
            dpi=160,
            bbox_inches="tight",
        )
    plt.close(fig)


def save_early_importance_comparison(
    outdir: Path,
    rough_dir: Path,
    analysis_dir: Path,
    index: int,
    names,
    importance_samples,
    plot_format: str,
):
    """Make the proposal check available before NISMO starts."""
    training_path, info_path = training_paths(rough_dir)
    pilot_info = json.loads(info_path.read_text(encoding="utf-8"))
    with np.load(training_path, allow_pickle=False) as archive:
        if tuple(str(name) for name in archive["parameter_names"]) != tuple(names):
            raise ValueError("rough and importance coordinate orders differ")
        rough = archive["samples"].copy()
        rough_weights = archive["weights"].copy()
    rough_weights = np.asarray(rough_weights, dtype=float)
    rough_weights /= rough_weights.sum()
    truth_map = load_truth(analysis_dir, index, names)
    truth = np.asarray([truth_map[name] for name in names])
    plots = outdir / "plots"
    plots.mkdir(exist_ok=True)
    suffixes = ("png", "pdf") if plot_format == "both" else (plot_format,)
    save_importance_comparison(
        plots,
        names,
        rough,
        rough_weights,
        importance_samples,
        truth,
        suffixes,
        training_label=(
            "PocoMC training posterior"
            if training_path.stem == "training"
            else f"Rough {pilot_info.get('sample', 'rwalk')} posterior"
        ),
    )
    print(f"Saved training/importance comparison to {plots}", flush=True)


def density_levels(hist, masses=(0.9, 0.5)):
    """Return density thresholds enclosing the requested histogram masses."""
    positive = np.asarray(hist, dtype=float).ravel()
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if len(positive) < 2:
        return []
    ordered = np.sort(positive)[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    levels = [
        ordered[min(np.searchsorted(cumulative, mass), len(ordered) - 1)]
        for mass in masses
    ]
    return sorted(level for level in set(levels) if level < ordered[0])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, help="row in injections.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--analysis-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="directory with seed_<index>_dynesty_result.json (default: analysis-dir/post_comp)",
    )
    parser.add_argument(
        "--pocomc-dir",
        type=Path,
        help="directory with posterior_samples.txt and evidence.txt "
        "(default: analysis-dir/outdir/seed_<index>/pocomc)",
    )
    parser.add_argument(
        "--nis-samps",
        choices=("rwalk", "pocomc"),
        default="rwalk",
        help="posterior used to train Morph; pocomc loads the requested seed's "
        "saved export and skips rwalk",
    )
    parser.add_argument(
        "--plot-format",
        choices=("png", "pdf", "both"),
        default="png",
        help="comparison plot format (default: png)",
    )
    parser.add_argument(
        "--show-rwalk",
        action="store_true",
        help="include rwalk in the reference corner plot (hidden by default)",
    )
    parser.add_argument(
        "--no-verbose",
        action="store_true",
        help="hide live rwalk and NISMO progress updates",
    )
    parser.add_argument(
        "--rough-from", type=Path, help="reuse rough.npz/json from a matching run"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue in the same output directory using saved training samples",
    )
    parser.add_argument("--nlive", type=int, default=50)
    parser.add_argument("--nis-nlive", type=int, default=100)
    parser.add_argument("--rough-seed", type=int, default=1234)
    parser.add_argument("--nismo-seed", type=int, default=5678)
    parser.add_argument(
        "--posterior-seed",
        type=int,
        default=91023,
        help="seed for nismo equal-weight posterior resampling",
    )
    parser.add_argument("--rough-dlogz", type=float, default=0.1)
    parser.add_argument(
        "--sample",
        choices=("rwalk", "act-walk", "rwalk_dynesty"),
        default="rwalk",
        help="rough pilot method: Bilby rwalk (default), cached act-walk, or native Dynesty rwalk",
    )
    parser.add_argument(
        "--nact",
        type=int,
        default=2,
        help="Bilby rwalk ACT multiplier, or act-walk cache thinning in ACTs (default: 2)",
    )
    parser.add_argument(
        "--act-nact",
        type=int,
        default=25,
        help="act-walk chain target in autocorrelation times; use e.g. 10 for shorter chains",
    )
    parser.add_argument(
        "--walks",
        type=int,
        default=25,
        help="fixed steps for --sample rwalk_dynesty (default: 25)",
    )
    parser.add_argument(
        "--maxmcmc",
        type=int,
        default=5000,
        help="Bilby rwalk step cap; act-walk cap is this times --act-nact (default: 5000)",
    )
    parser.add_argument("--rough-maxcall", type=int, default=10_000_000)
    bandwidth = parser.add_mutually_exclusive_group()
    bandwidth.add_argument("--bandwidth-scale", type=float, default=2)
    bandwidth.add_argument(
        "--bw",
        type=float,
        help="fixed Morph KDE bandwidth factor (replaces --bandwidth-scale)",
    )
    parser.add_argument(
        "--morph-phase",
        action="store_true",
        help="use one pre-evaluated Morph pool before DE/rwalk walks",
    )
    parser.add_argument("--morph-batch-size", type=int, default=200_000)
    parser.add_argument(
        "--move-weights",
        type=float,
        nargs=3,
        metavar=("DE", "STRETCH", "RWALK"),
        default=tuple(LOCAL_MOVE_WEIGHTS.values()),
        help="relative NIS proposal weights for differential evolution, stretch, and random walk",
    )
    parser.add_argument(
        "--move-adapt",
        action="store_true",
        help="adapt the DE and random-walk selection probabilities between NIS walks",
    )
    parser.add_argument("--dlogz", type=float, default=0.1)
    parser.add_argument(
        "--max-iterations", type=int, default=1_000_000, help="nismo safety limit"
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="recreate posterior plots from a completed output directory",
    )
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_args)
    if args.bw is not None:
        if not np.isfinite(args.bw) or args.bw <= 0:
            parser.error("--bw must be finite and positive")
        args.bandwidth_scale = 1.0
    if args.resume and (args.plots_only or args.rough_from):
        parser.error("--resume cannot be combined with --plots-only or --rough-from")
    if args.nis_samps == "pocomc" and args.rough_from:
        parser.error("--rough-from cannot be combined with --nis-samps pocomc")
    sampling_flags = {f"--{name.replace('_', '-')}" for name in RESUME_OPTIONS}
    explicit_flags = {
        token.split("=", 1)[0] for token in raw_args if token.startswith("--")
    }
    if args.resume and sampling_flags & explicit_flags:
        parser.error(
            "--resume uses saved sampling settings; use --rough-from for new settings"
        )
    args.move_weights = dict(zip(LOCAL_MOVE_WEIGHTS, args.move_weights))
    try:
        weights = MoveWeights.resolve(args.move_weights)
    except ValueError as exc:
        parser.error(str(exc))
    if args.move_adapt and not (weights.de and weights.rwalk):
        parser.error("--move-adapt requires positive DE and RWALK weights")
    for key in (
        "nlive",
        "nis_nlive",
        "nact",
        "act_nact",
        "walks",
        "maxmcmc",
        "rough_maxcall",
        "bandwidth_scale",
        "rough_dlogz",
        "dlogz",
    ):
        value = getattr(args, key)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if args.walks < 2:
        parser.error("--walks must be at least 2")
    if args.sample == "act-walk" and args.nact >= args.act_nact:
        parser.error("--nact thinning must be smaller than --act-nact chain length")
    if args.nlive < 20:
        parser.error("--nlive must be at least 20 for this eight-dimensional demo")
    if args.nis_nlive < 20:
        parser.error("--nis-nlive must be at least 20 for this eight-dimensional demo")
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    if args.morph_batch_size < 1:
        parser.error("--morph-batch-size must be positive")
    if args.morph_phase and args.morph_batch_size < args.nis_nlive:
        parser.error(f"--morph-batch-size must be at least {args.nis_nlive}")
    for key in ("rough_seed", "nismo_seed", "posterior_seed"):
        if not 0 <= getattr(args, key) < 2**32:
            parser.error(f"--{key.replace('_', '-')} must be in [0, 2**32)")
    return args


def main(argv=None):
    args = parse_args(argv)
    analysis_dir = args.analysis_dir.resolve()
    required = (
        ("injections.csv",) if args.plots_only else ("injections.csv", "pp.prior")
    )
    for name in required:
        if not (analysis_dir / name).is_file():
            raise FileNotFoundError(f"LVK input is missing: {analysis_dir / name}")
    outdir = args.output_dir.resolve()
    if args.plots_only:
        save_corner_plots(
            outdir,
            args.index,
            analysis_dir,
            args.rough_from,
            reference_dir=args.reference_dir,
            pocomc_dir=args.pocomc_dir,
            plot_format=args.plot_format,
            show_rwalk=args.show_rwalk,
        )
        return 0
    if args.resume:
        restore_resume_settings(outdir, args)
    pocomc_source = (
        Path(args.pocomc_dir).resolve()
        if args.pocomc_dir
        else analysis_dir / "outdir" / f"seed_{args.index}" / "pocomc"
    )
    if args.nis_samps == "pocomc" and not args.resume:
        for name in ("posterior_samples.txt", "evidence.txt"):
            if not (pocomc_source / name).is_file():
                raise FileNotFoundError(
                    f"pocoMC posterior for seed {args.index} is missing: "
                    f"{pocomc_source / name}. Run pocomc_analysis.py {args.index} "
                    "first or pass --pocomc-dir PATH."
                )
    from threadpoolctl import threadpool_limits

    load_simulation, helpers = load_lvk_helpers(analysis_dir)
    if not args.resume:
        outdir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    if not args.resume:
        write_json(outdir / "settings.json", vars(args))
    likelihood, priors, _, _, _ = load_simulation(
        args.index, output_root=outdir, plot_data=False
    )
    validate_mass_constraints(priors)
    names = tuple(priors.non_fixed_keys)
    model = helpers.build_model(
        likelihood=likelihood,
        priors=priors,
        names=names,
        fixed_values=helpers.fixed_parameter_values(priors),
    )
    fingerprint = model_fingerprint(likelihood, priors)
    with threadpool_limits(limits=1):
        rough = None
        if args.nis_samps == "pocomc":
            source = outdir
            if args.resume:
                training, training_info = load_saved_pocomc_training(
                    outdir,
                    args.index,
                    fingerprint,
                    names,
                )
            else:
                print(
                    f"Loading pocoMC posterior for seed {args.index} "
                    f"from {pocomc_source}",
                    flush=True,
                )
                training, training_info = prepare_pocomc_training(
                    pocomc_source,
                    outdir,
                    model,
                    args.index,
                    fingerprint,
                )
        elif args.resume or args.rough_from:
            source = outdir if args.resume else args.rough_from.resolve()
            training, rough = load_saved_rough(
                source, args.index, fingerprint, names, args.nlive
            )
            print(
                f"Reusing saved rough {rough.get('sample', 'rwalk')} stage from {source}",
                flush=True,
            )
            training_info = dict(rough, source="rwalk")
        else:
            print(f"Running rough {args.sample} stage...", flush=True)
            source = outdir
            training, rough = run_rough(model, priors, args, outdir, fingerprint)
            training_info = dict(rough, source="rwalk")
        print(f"Morph training: {training_info}", flush=True)

        fit_started = time.perf_counter()
        importance = MorphImportance.fit(
            training,
            parameter_names=names,
            seed=args.nismo_seed,
            bandwidth_scale=args.bandwidth_scale,
            bw=args.bw,
        )
        fit_seconds = time.perf_counter() - fit_started
        write_json(outdir / "proposal.json", importance.metadata)
        importance_samples = save_importance_samples(
            importance,
            outdir / "importance_samples.npz",
            max(5000, len(training)),
            args.nismo_seed,
        )
        save_early_importance_comparison(
            outdir,
            source,
            analysis_dir,
            args.index,
            names,
            importance_samples,
            args.plot_format,
        )
        max_iterations = args.max_iterations or helpers.default_max_iterations(
            args.nis_nlive
        )
        print("Running fixed Morph nismo stage...", flush=True)
        result = NestedImportanceSampler(
            model=model,
            importance=importance,
            nlive=args.nis_nlive,
            seed=args.nismo_seed,
            move_weights=args.move_weights,
            move_adapt=args.move_adapt,
            de_adapt=True,
            stretch_scale=1.5,
            morph_phase=args.morph_phase,
            morph_batch_size=args.morph_batch_size,
        ).run(
            dlogz=args.dlogz,
            max_iterations=max_iterations,
            print_progress=not args.no_verbose,
        )

    result.save(outdir / "nismo")
    equal = save_equal_weight_posterior(
        result,
        outdir / "nismo" / "equal_weight_posterior.npz",
        args.posterior_seed,
    )
    converged = result.termination_reason in ("dlogz", "flat_log_psi")
    report = dict(
        scope="Eight intrinsic parameters; injected extrinsics fixed. Pilot only.",
        versions={
            p: version(p) for p in ("nismo", "morphZ", "bilby", "dynesty", "lalsuite")
        },
        fingerprint=fingerprint,
        index=args.index,
        nis_samps=args.nis_samps,
        parameter_names=names,
        rough_source=(
            str(outdir)
            if args.resume
            else str(args.rough_from.resolve())
            if args.rough_from
            else "fresh"
        ),
        resumed_from_rough=args.resume and args.nis_samps == "rwalk",
        resumed_from_training=args.resume,
        training=training_info,
        rough=rough,
        fit_seconds=fit_seconds,
        nismo=dict(
            logz=result.logz,
            logzerr=result.logzerr,
            converged=converged,
            termination_reason=result.termination_reason,
            n_likelihood_calls=result.n_likelihood_calls,
            niter=len(result.dead_theta),
            seconds=result.runtime_seconds,
            max_iterations=max_iterations,
            nlive=args.nis_nlive,
            bandwidth_scale=args.bandwidth_scale,
            bw=args.bw,
            move_weights=args.move_weights,
            final_move_weights=result.move_settings["final_weights"],
            move_adapt=args.move_adapt,
            morph_phase=result.move_settings["morph_phase"],
            de_adapt=True,
            n_equal_posterior_samples=len(equal),
            n_unique_equal_posterior_samples=len(np.unique(equal, axis=0)),
            posterior_resample_seed=args.posterior_seed,
            posterior_resample_method="NISResult.resample_posterior",
            diagnostics=result.importance_diagnostics,
        ),
        pipeline_seconds=training_info["seconds"]
        + fit_seconds
        + result.runtime_seconds,
        invocation_seconds=time.perf_counter() - started,
        pipeline_likelihood_calls=(
            training_info["n_likelihood_calls"]
            + result.n_likelihood_calls
            + training_info.get("model_check_samples", 0)
            if training_info["n_likelihood_calls"] is not None
            else None
        ),
    )
    write_json(outdir / "summary.json", report)
    print(json.dumps(report, indent=2, default=str), flush=True)
    save_corner_plots(
        outdir,
        args.index,
        analysis_dir,
        args.rough_from,
        reference_dir=args.reference_dir,
        pocomc_dir=args.pocomc_dir if args.nis_samps == "rwalk" else None,
        plot_format=args.plot_format,
        show_rwalk=args.show_rwalk,
    )
    return 0 if converged else 2


if __name__ == "__main__":
    raise SystemExit(main())
