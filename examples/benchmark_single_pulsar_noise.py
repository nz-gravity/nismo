#!/usr/bin/env python3
"""Run the NISMO benchmark on a saved NANOGrav single-pulsar noise chain.

Use the Enterprise environment from ce_logZ.ipynb and install this repository
with ``python -m pip install -e '.[morph,benchmark]'``. From the repository root::

    python examples/benchmark_single_pulsar_noise.py --list
    python examples/benchmark_single_pulsar_noise.py J1705-1903_wn --audit-only
    python examples/benchmark_single_pulsar_noise.py J1705-1903_wn --morph-train-samples 1000
    python examples/benchmark_single_pulsar_noise.py J1012+5307_rn --morph-phase --morph-batch-size 2000 --morph-workers 4
    python examples/benchmark_single_pulsar_noise.py J1012+5307_rn --morph-phase --time-likelihood 32
    python examples/benchmark_single_pulsar_noise.py --plot-only out/pta/J1705-1903_wn

Runs save ``posterior_comparison.pdf`` alongside the benchmark results. Use
--no-plot to skip it or --plot-only to draw it from an existing run directory.
With --morph-workers N, each process builds its own Enterprise model and uses
one numerical library thread for the independent Morph batch likelihoods.
Pass --nanograv-dir when the data are outside $NANOGRAV_DIR or the
neighboring Nanograv directory. Burn-in and thinning refer to saved chain rows.
With --morph-train-samples N, draw N rows without replacement after burn-in
and any explicit thinning, using --seed. Short chains may need a smaller
--burn-in.
DE adaptation (--de-adapt) and DE/random-walk weight adaptation (--move-adapt)
are enabled by default.
For the interleaved J1909-3744_rn_dmgp chain, select the 19-parameter rows with
--filter-chain-width and choose a burn-in below the 3,300 matching rows.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import chain as iter_chain
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from nismo import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# (red_var, dm_var) for the models reconstructed in ce_logZ.ipynb.
NOISE_MODELS = {
    "wn": (False, False),
    "rn": (True, False),
    "dmgp": (False, True),
    "rn_dmgp": (True, True),
}

# Match benchmark_gshell_diagnostics.py's standard NISMO run.
SAMPLER_SETTINGS = {
    "move_weights": {"de": 0.7, "stretch": 0.0, "rwalk": 0.3},
    "walk_n_steps": None,
    "de_adapt": True,
    "move_adapt": True,
    "de_retries": 3,
    "stretch_scale": 1.3,
    "morph_batch_size": 5_000,
}


def default_nanograv_dir() -> Path:
    home_data = Path(os.getenv("NANOGRAV_DIR", "~/Nanograv")).expanduser()
    candidates = (
        home_data,
        *(p / "Nanograv" for p in Path(__file__).resolve().parents),
    )
    return next((p for p in candidates if p.is_dir()), home_data)


def discover_chains(nanograv_dir: Path) -> dict[str, Path]:
    posterior_dir = nanograv_dir / "single_pulsar" / "posterior"
    if not posterior_dir.is_dir():
        raise ValueError(
            f"Posterior directory not found: {posterior_dir}. Set --nanograv-dir."
        )

    chains = {}
    for directory in sorted(posterior_dir.iterdir()):
        pulsar, _, noise_model = directory.name.partition("_")
        if (
            not directory.is_dir()
            or not pulsar.startswith(("J", "B"))
            or not noise_model
        ):
            continue
        # PTMCMC writes the temperature-1 chain as chain_1.txt or chain_1.0.txt.
        for filename in ("chain_1.txt", "chain_1.0.txt"):
            chain = directory / filename
            if chain.is_file() and chain.stat().st_size:
                chains[directory.name] = chain
                break
    return chains


def pulsar_file(nanograv_dir: Path, case: str) -> Path:
    pulsar = case.split("_", 1)[0]
    return (
        nanograv_dir
        / "15yr_stochastic_analysis"
        / "tutorials"
        / "data"
        / "hdf5"
        / f"{pulsar}.hdf5"
    )


def build_model(hdf5_path: Path, noise_model: str) -> Model:
    try:
        from enterprise_extensions.models import model_singlepsr_noise
        from h5pulsar.pulsar import FilePulsar
    except ImportError as error:
        raise ImportError(
            "Use the ce_logZ.ipynb environment with enterprise-pulsar, "
            f"enterprise_extensions and h5pulsar installed ({error})."
        ) from error

    from nismo import Model

    red_var, dm_var = NOISE_MODELS[noise_model]
    # Keep the notebook's timing model, noise priors, and Fourier basis settings.
    pta = model_singlepsr_noise(
        FilePulsar(str(hdf5_path)),
        tm_var=False,
        tm_linear=False,
        tmparam_list=None,
        red_var=red_var,
        psd="powerlaw",
        red_select=None,
        noisedict=None,
        tm_svd=True,
        tm_norm=True,
        white_vary=True,
        components=14,
        upper_limit=False,
        is_wideband=False,
        use_dmdata=False,
        tnequad=False,
        dmjump_var=False,
        gamma_val=None,
        dm_var=dm_var,
        dm_type="gp",
        dmgp_kernel="diag",
        dm_psd="powerlaw",
        dm_nondiag_kernel="periodic",
        dmx_data=None,
        dm_annual=False,
        gamma_dm_val=None,
        dm_dt=15,
        dm_df=200,
        chrom_gp=False,
        chrom_gp_kernel="nondiag",
        chrom_psd="powerlaw",
        chrom_idx=4,
        chrom_quad=False,
        chrom_kernel="periodic",
        chrom_dt=15,
        chrom_df=200,
        dm_expdip=False,
        dmexp_sign="negative",
        dm_expdip_idx=2,
        dm_expdip_tmin=None,
        dm_expdip_tmax=None,
        num_dmdips=1,
        dmdip_seqname=None,
        dm_cusp=False,
        dm_cusp_sign="negative",
        dm_cusp_idx=2,
        dm_cusp_sym=False,
        dm_cusp_tmin=None,
        dm_cusp_tmax=None,
        num_dm_cusps=1,
        dm_cusp_seqname=None,
        dm_dual_cusp=False,
        dm_dual_cusp_tmin=None,
        dm_dual_cusp_tmax=None,
        dm_dual_cusp_sym=False,
        dm_dual_cusp_idx1=2,
        dm_dual_cusp_idx2=4,
        dm_dual_cusp_sign="negative",
        num_dm_dual_cusps=1,
        dm_dual_cusp_seqname=None,
        dm_sw_deter=False,
        dm_sw_gp=False,
        swgp_prior=None,
        swgp_basis=None,
        coefficients=False,
        extra_sigs=None,
        psr_model=False,
        factorized_like=False,
        Tspan=None,
        fact_like_gamma=13.0 / 3,
        gw_components=10,
        fact_like_logmin=None,
        fact_like_logmax=None,
        select="backend",
        tm_marg=True,
        dense_like=False,
        ng_twg_setup=False,
        wb_efac_sigma=0.25,
    )
    return Model(tuple(pta.param_names), pta.get_lnlikelihood, pta.get_lnprior)


def _limit_worker_threads() -> None:
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"


@lru_cache(maxsize=1)
def _worker_model(hdf5_path: Path, noise_model: str) -> Model:
    return build_model(hdf5_path, noise_model)


def _worker_likelihood(hdf5_path: Path, noise_model: str, theta: np.ndarray) -> float:
    theta.setflags(write=False)
    return _worker_model(hdf5_path, noise_model).log_likelihood(theta)


def map_morph_likelihoods(points, *, hdf5_path: Path, noise_model: str, workers: int):
    """Stream results in draw order and close the pool before sampling continues."""
    points = iter(points)
    first = next(points, None)
    if first is None:
        return
    likelihood = partial(_worker_likelihood, hdf5_path, noise_model)
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_limit_worker_threads,
    )
    try:
        yield from pool.map(likelihood, iter_chain((first,), points), chunksize=4)
    finally:
        pool.shutdown(cancel_futures=True)


def load_training(
    path: Path,
    names: tuple[str, ...],
    *,
    burn_in: int,
    thin: int,
    limit: int,
    filter_chain_width: bool = False,
    sample_count: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    expected_width = len(names) + 4
    with path.open(encoding="utf-8") as stream:
        rows = (
            line
            for line in stream
            if line.strip() and not line.lstrip().startswith("#")
        )
        if filter_chain_width:
            rows = (line for line in rows if len(line.split()) == expected_width)
        retained = list(islice(islice(rows, burn_in, None, thin), limit or None))
    if sample_count is not None and len(retained) < sample_count:
        raise ValueError(
            f"--morph-train-samples requested {sample_count} rows, but only "
            f"{len(retained)} remain in {path} after burn-in and thinning. "
            "Reduce --morph-train-samples, --burn-in, or --thin."
        )
    if len(retained) < 3:
        raise ValueError(
            f"Only {len(retained)} training rows in {path} after burn-in and thinning. "
            "Choose a smaller --burn-in or --thin."
        )
    widths = {len(line.split()) for line in retained}
    if widths != {expected_width}:
        dimensions = ", ".join(str(width - 4) for width in sorted(widths))
        raise ValueError(
            f"{path.parent.name} has rows with {dimensions} sampled columns. "
            f"The notebook model uses {len(names)}. Check the chain and model settings, "
            "or use --filter-chain-width for an interleaved chain."
        )
    if sample_count is not None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(retained), size=sample_count, replace=False)
        retained = [retained[index] for index in np.sort(indices)]
    data = np.loadtxt(retained, ndmin=2)
    if not np.all(np.isfinite(data[:, :-2])):
        raise ValueError(f"Non-finite samples or saved log densities in {path}")

    samples = data[:, :-4]
    # Most notebook chains lack names. Their columns are in Enterprise PTA order.
    for filename in ("pars.txt", "params.txt"):
        name_path = path.with_name(filename)
        if not name_path.is_file():
            continue
        saved_names = name_path.read_text(encoding="utf-8-sig").split()
        if not saved_names:
            continue
        if len(saved_names) != len(names) or set(saved_names) != set(names):
            raise ValueError(
                f"Parameter names in {name_path} do not match the PTA model"
            )
        samples = samples[:, [saved_names.index(name) for name in names]]
        break
    return samples, data[:, -4], data[:, -3]


def audit_chain(
    model: Model,
    samples: np.ndarray,
    log_posterior: np.ndarray,
    log_likelihood: np.ndarray,
) -> dict[str, float | int]:
    import numpy as np

    indices = np.linspace(0, len(samples) - 1, min(16, len(samples)), dtype=int)
    theta = samples[indices]
    stored_prior = log_posterior[indices] - log_likelihood[indices]
    evaluated_prior = np.array([model.log_prior(row) for row in theta])
    prior_error = np.max(np.abs(evaluated_prior - stored_prior))
    if not np.isfinite(prior_error) or prior_error > 1e-5:
        raise ValueError(
            f"Chain and PTA log priors disagree (max difference {prior_error:.6g})"
        )

    evaluated_likelihood = np.array([model.log_likelihood(row) for row in theta])
    likelihood_error = np.max(np.abs(evaluated_likelihood - log_likelihood[indices]))
    # Allow numerical variation across Enterprise/BLAS builds, but preserve
    # the absolute likelihood normalization needed for evidence comparisons.
    if not np.isfinite(likelihood_error) or likelihood_error > 1e-2:
        raise ValueError(
            "Chain and PTA log likelihoods disagree "
            f"(max difference {likelihood_error:.6g}). Check the pulsar data, "
            "Enterprise version, and settings used to generate the chain."
        )
    return {
        "points": len(indices),
        "max_abs_log_prior_difference": float(prior_error),
        "max_abs_log_likelihood_difference": float(likelihood_error),
    }


def time_likelihood(model: Model, points: np.ndarray, count: int) -> None:
    """Time warm likelihood calls, with prior checks outside the timer."""
    import numpy as np

    print(f"Timing {count} Enterprise likelihood calls.", flush=True)
    elapsed_ms = []
    for theta in points:
        if not math.isfinite(model.log_prior(theta)):
            continue
        started = perf_counter()
        model.log_likelihood(theta)
        elapsed_ms.append(1000 * (perf_counter() - started))
        if len(elapsed_ms) == count:
            break
    if len(elapsed_ms) < count:
        raise ValueError(
            f"Only {len(elapsed_ms)} prior-valid points available to time. Request fewer calls."
        )
    print(
        f"Likelihood only ({count} calls): mean {np.mean(elapsed_ms):.2f} ms, "
        f"median {np.median(elapsed_ms):.2f} ms, p95 {np.percentile(elapsed_ms, 95):.2f} ms."
    )


def plot_saved_run(output: Path, chain: Path, metadata: dict) -> None:
    """Overlay the post-burn-in PTMCMC chain and the weighted NIS posterior."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import corner
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as error:
        raise ImportError(
            'Posterior plotting requires matplotlib and corner. Install ".[benchmark]" '
            "in this environment, or pass --no-plot when running the sampler."
        ) from error

    import numpy as np

    from nismo import NISResult

    result = NISResult.load(output)
    reference, _, _ = load_training(
        chain,
        result.parameter_names,
        burn_in=metadata["burn_in"],
        thin=1,
        limit=0,
        filter_chain_width=metadata["filter_chain_width"],
    )
    nis = result.samples
    weights = result.posterior_weights
    quantiles = (0.001, 0.999)
    reference_limits = np.quantile(reference, quantiles, axis=0)
    ranges = []
    for column, ref_limits in zip(nis.T, reference_limits.T):
        order = np.argsort(column)
        cumulative = np.cumsum(weights[order])
        indices = np.searchsorted(cumulative, np.asarray(quantiles) * cumulative[-1])
        nis_limits = column[order[indices]]
        lower = min(ref_limits[0], nis_limits[0])
        upper = max(ref_limits[1], nis_limits[1])
        padding = 0.05 * max(upper - lower, 1e-8 * max(abs(lower), abs(upper), 1))
        ranges.append((lower - padding, upper + padding))

    prefix = metadata["case"].split("_", 1)[0] + "_"
    options = {
        "bins": 25,
        "labels": [name.removeprefix(prefix) for name in result.parameter_names],
        "label_kwargs": {"fontsize": 9},
        "range": ranges,
        "max_n_ticks": 3,
        "smooth": 1.0,
        "levels": (0.68, 0.95),
        "plot_datapoints": False,
        "plot_density": False,
        "no_fill_contours": True,
        "fill_contours": True,
    }
    colors = ("#161616", "#c43c36")
    fig = corner.corner(
        reference, color=colors[0], hist_kwargs={"density": True}, **options
    )
    try:
        corner.corner(
            nis,
            weights=weights,
            fig=fig,
            color=colors[1],
            hist_kwargs={"density": True},
            **options,
        )
        nis_label = (
            "NIS" if metadata["success"] else f"NIS ({result.termination_reason})"
        )
        fig.legend(
            handles=[
                Line2D([], [], color=colors[0], label="PTMCMC reference"),
                Line2D([], [], color=colors[1], label=nis_label),
            ],
            loc="upper right",
            frameon=False,
        )
        plot = output / "posterior_comparison.pdf"
        fig.savefig(plot, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"Posterior comparison: {plot.resolve()}")


def run(args: argparse.Namespace, chain: Path, hdf5_path: Path) -> int:
    import numpy as np
    from benchmark_gshell_diagnostics import fit_morph_proposal, run_nismo

    noise_model = args.case.split("_", 1)[1]
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"{args.case}: no notebook model for {noise_model!r}.")
    if not hdf5_path.is_file():
        raise ValueError(f"Pulsar data not found: {hdf5_path}")

    model = build_model(hdf5_path, noise_model)
    samples, saved_logpost, saved_loglike = load_training(
        chain,
        model.parameter_names,
        burn_in=args.burn_in,
        thin=args.thin,
        limit=args.max_training_samples,
        filter_chain_width=args.filter_chain_width,
        sample_count=args.morph_train_samples,
        seed=args.seed,
    )
    audit = audit_chain(model, samples, saved_logpost, saved_loglike)
    print(
        f"{args.case}: {model.ndim} parameters, {len(samples)} training rows. "
        f"Audit passed on {audit['points']} rows "
        f"(max logL difference {audit['max_abs_log_likelihood_difference']:.3g}).",
        flush=True,
    )
    if args.audit_only:
        return 0
    if args.time_likelihood is not None and not args.morph_phase:
        indices = np.linspace(
            0, len(samples) - 1, min(args.time_likelihood, len(samples)), dtype=int
        )
        time_likelihood(model, samples[indices], args.time_likelihood)
        return 0

    run_name = f"nlive_{args.nlive}_seed_{args.seed}"
    output = args.output_dir or Path("out/single_pulsar_noise") / args.case / run_name
    if args.time_likelihood is None and output.exists():
        raise ValueError(
            f"Output already exists: {output}. Choose another --output-dir."
        )
    proposal, fit_time = fit_morph_proposal(
        nismo_model=model,
        training_samples=samples,
        seed=args.seed,
        bandwidth_scale=args.bandwidth_scale,
        bw=args.bw,
    )
    if args.time_likelihood is not None:
        points = proposal.sample(
            args.morph_batch_size, np.random.default_rng(args.seed)
        )
        time_likelihood(model, points, args.time_likelihood)
        return 0
    output.mkdir(parents=True)
    settings = dict(
        SAMPLER_SETTINGS,
        de_adapt=args.de_adapt,
        move_adapt=args.move_adapt,
        morph_phase=args.morph_phase,
        morph_batch_size=args.morph_batch_size,
    )
    morph_likelihood_map = (
        partial(
            map_morph_likelihoods,
            hdf5_path=hdf5_path,
            noise_model=noise_model,
            workers=args.morph_workers,
        )
        if args.morph_workers > 1
        else None
    )
    stats, _ = run_nismo(
        nismo_model=model,
        importance_proposal=proposal,
        nlive=args.nlive,
        seed=args.seed,
        dlogz=args.dlogz,
        max_iterations=args.max_iterations,
        progress=args.progress,
        morph_likelihood_map=morph_likelihood_map,
        collect_posterior=False,
        posterior_samples=0,
        result_dir=output,
        **settings,
    )
    metadata = {
        "case": args.case,
        "chain": str(chain),
        "pulsar_data": str(hdf5_path),
        "nlive": args.nlive,
        "dlogz": args.dlogz,
        "seed": args.seed,
        "max_iterations": args.max_iterations,
        "burn_in": args.burn_in,
        "thin": args.thin,
        "n_training_samples": len(samples),
        "filter_chain_width": args.filter_chain_width,
        "max_training_samples": args.max_training_samples,
        "morph_train_samples": args.morph_train_samples,
        "audit": audit,
        "bandwidth_scale": args.bandwidth_scale,
        "bw": args.bw,
        "proposal_fit_time_s": fit_time,
        "sampler_settings": dict(settings, morph_workers=args.morph_workers),
        **stats,
    }
    (output / "benchmark.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"logZ = {stats['logz']:.6f} +/- {stats['logzerr']:.6f} | "
        f"{stats['ncall']} likelihood calls | {stats['termination_reason']}\n"
        f"Results: {output.resolve()}"
    )
    if not args.no_plot:
        plot_saved_run(output, chain, metadata)
    return 0 if stats["success"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Short chains may need a smaller --burn-in.",
    )
    parser.add_argument(
        "case", nargs="?", help="A case from --list, e.g. J1705-1903_wn."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List saved cold chains.")
    mode.add_argument("--audit-only", action="store_true", help="Check the PTA model.")
    mode.add_argument(
        "--time-likelihood",
        type=int,
        metavar="N",
        help="After the audit, time N likelihood calls and exit. With --morph-phase, use Morph draws.",
    )
    mode.add_argument(
        "--plot-only",
        type=Path,
        metavar="RUN_DIR",
        help="Plot from an existing benchmark directory without running the sampler.",
    )
    mode.add_argument(
        "--no-plot", action="store_true", help="Run without drawing the plot."
    )
    parser.add_argument("--nanograv-dir", type=Path, default=default_nanograv_dir())
    parser.add_argument(
        "--burn-in",
        type=int,
        default=20_000,
        help="Discard this many saved rows (default %(default)s).",
    )
    parser.add_argument(
        "--thin",
        type=int,
        metavar="N",
        help="Keep every Nth row (default 30, or 1 with --morph-train-samples).",
    )
    training = parser.add_mutually_exclusive_group()
    training.add_argument(
        "--max-training-samples",
        type=int,
        help="Cap after thinning (default 2000, or 0 for no cap).",
    )
    training.add_argument(
        "--morph-train-samples",
        "--morph_train_samples",
        type=int,
        metavar="N",
        help="Train Morph on exactly N randomly selected rows after burn-in and thinning "
        "(N >= 3, without replacement, using --seed).",
    )
    parser.add_argument(
        "--filter-chain-width",
        action="store_true",
        help="Keep rows matching the PTA dimension before burn-in and thinning.",
    )
    parser.add_argument("--nlive", type=int, default=100)
    parser.add_argument("--dlogz", type=float, default=3)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument("--bandwidth-scale", type=float, default=1.0)
    parser.add_argument("--bw", type=float, help="Use a fixed KDE bandwidth factor.")
    parser.add_argument(
        "--de-adapt",
        action=argparse.BooleanOptionalAction,
        default=SAMPLER_SETTINGS["de_adapt"],
        help="Adapt DE proposal scale and walk length.",
    )
    parser.add_argument(
        "--move-adapt",
        action=argparse.BooleanOptionalAction,
        default=SAMPLER_SETTINGS["move_adapt"],
        help="Adapt DE and random-walk move weights.",
    )
    parser.add_argument(
        "--morph-phase", action="store_true", help="Enable the Morph proposal pool."
    )
    parser.add_argument(
        "--morph-batch-size",
        type=int,
        default=SAMPLER_SETTINGS["morph_batch_size"],
        metavar="N",
        help="Number of proposals in the Morph pool (default %(default)s).",
    )
    parser.add_argument(
        "--morph-workers",
        type=int,
        default=1,
        metavar="N",
        help="Processes for Morph batch likelihoods (default 1, requires --morph-phase for N > 1).",
    )
    parser.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    random_training = args.morph_train_samples is not None
    if random_training and args.morph_train_samples < 3:
        parser.error("--morph-train-samples must be at least 3.")
    if args.thin is None:
        args.thin = 1 if random_training else 30
    if args.max_training_samples is None:
        args.max_training_samples = 0 if random_training else 2000
    if args.morph_batch_size < 1:
        parser.error("--morph-batch-size must be a positive integer.")
    if args.morph_workers < 1:
        parser.error("--morph-workers must be a positive integer.")
    if args.morph_workers > 1 and (
        not args.morph_phase
        or args.case is None
        or args.list
        or args.audit_only
        or args.plot_only is not None
        or args.time_likelihood is not None
    ):
        parser.error(
            "--morph-workers greater than 1 requires a sampling run with --morph-phase."
        )
    if args.time_likelihood is not None and (
        args.time_likelihood < 1 or args.case is None
    ):
        parser.error("--time-likelihood needs a case and a positive call count.")

    try:
        root = args.nanograv_dir.expanduser().resolve()
        chains = discover_chains(root)
        if args.plot_only is not None:
            metadata = json.loads(
                (args.plot_only / "benchmark.json").read_text(encoding="utf-8")
            )
            case = metadata["case"]
            if args.case is not None and args.case != case:
                raise ValueError(
                    f"Saved run is for {case!r}, but the requested case is {args.case!r}."
                )
            if case not in chains:
                raise ValueError(
                    f"No cold chain for {case!r} under {root}. Set --nanograv-dir."
                )
            plot_saved_run(args.plot_only, chains[case], metadata)
            return 0
        if args.list or args.case is None:
            if not chains:
                raise ValueError(f"No saved cold chains under {root}")
            for case in chains:
                if case.split("_", 1)[1] not in NOISE_MODELS:
                    print(f"{case} (model settings unavailable in ce_logZ.ipynb)")
                elif not pulsar_file(root, case).is_file():
                    print(f"{case} (missing pulsar HDF5)")
                else:
                    print(case)
            return 0

        if args.case not in chains:
            raise ValueError(
                f"No cold chain for {args.case!r}. Choose one from --list."
            )
        if (
            args.morph_phase
            and args.time_likelihood is None
            and args.morph_batch_size < args.nlive
        ):
            raise ValueError(
                "--morph-batch-size must be at least --nlive when using --morph-phase."
            )
        if (
            args.burn_in < 0
            or args.thin < 1
            or args.seed < 0
            or args.nlive < 3
            or (args.max_training_samples != 0 and args.max_training_samples < 3)
            or args.max_iterations < 1
        ):
            raise ValueError(
                "Use nonnegative burn-in and seed, thin >= 1, nlive >= 3, "
                "training cap = 0 or >= 3, and max iterations >= 1."
            )
        bandwidth = args.bandwidth_scale if args.bw is None else args.bw
        if (
            not math.isfinite(args.dlogz)
            or args.dlogz <= 0
            or not math.isfinite(bandwidth)
            or bandwidth <= 0
            or (args.bw is not None and args.bandwidth_scale != 1.0)
        ):
            raise ValueError(
                "Use positive dlogz and bandwidth. Choose --bw or --bandwidth-scale."
            )
        return run(args, chains[args.case], pulsar_file(root, args.case))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
