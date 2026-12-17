#!/usr/bin/env python3
"""NISMO estimates using the IRN/CURN/HD likelihoods in MAX nano_lnlike.py.

The PTA builder, cold-chain reader and parameter alignment below are adapted
from the MAX source; no import or modification of MAX is needed.
See README_nanograv.md for commands and smoke-test limitations.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
SOURCE_DIR = Path(os.getenv("NANOGRAV_DIR", "Nanograv")).expanduser()
MODEL_CHAINS = {"irn": "irn_100k", "curn": "curn_100k", "hd": "HD_100k"}
LOG_PRIOR_NEG_INF_FALLBACK = -1e-10

MAX_SOURCE_SHA256 = "b7c49b489940357bd7eaf5ebf29acd610f7f71844ed6661ba8e473b4b95c68ee"


def _build_pta(datadir: str, model_type="curn"):
    """Construct the notebook's IRN/CURN/HD PTA in parent or spawned worker."""
    if model_type not in MODEL_CHAINS:
        raise ValueError(f"Unknown PTA model: {model_type}")
    from enterprise.signals import (
        gp_signals,
        parameter,
        selections,
        signal_base,
        utils,
        white_signals,
    )
    from h5pulsar.pulsar import FilePulsar

    files = sorted(glob.glob(str(Path(datadir) / "hdf5" / "*.hdf5")))
    if not files:
        raise FileNotFoundError(f"No pulsar HDF5 files in {Path(datadir) / 'hdf5'}")
    psrs = [FilePulsar(hdf5_file) for hdf5_file in files]
    with open(Path(datadir) / "15yr_wn_dict.json") as fp:
        wn_params = json.load(fp)

    tmin = [p.toas.min() for p in psrs]
    tmax = [p.toas.max() for p in psrs]
    tspan = np.max(tmax) - np.min(tmin)
    selection = selections.Selection(selections.by_backend)
    efac = parameter.Constant()
    t2equad = parameter.Constant()
    ecorr = parameter.Constant()
    log10_a = parameter.Uniform(-20, -11)
    gamma = parameter.Uniform(0, 7)
    mn = white_signals.MeasurementNoise(
        efac=efac, log10_t2equad=t2equad, selection=selection
    )
    ec = white_signals.EcorrKernelNoise(log10_ecorr=ecorr, selection=selection)
    pl = utils.powerlaw(log10_A=log10_a, gamma=gamma)
    rn = gp_signals.FourierBasisGP(spectrum=pl, components=30, Tspan=tspan)
    tm = gp_signals.MarginalizingTimingModel(use_svd=True)
    model = tm + mn + ec + rn
    if model_type != "irn":
        log10_a_gw = parameter.Uniform(-18, -14)("log10_A_gw")
        gamma_gw = parameter.Uniform(0, 7)("gamma_gw")
        cpl = utils.powerlaw(log10_A=log10_a_gw, gamma=gamma_gw)
        if model_type == "hd":
            common = gp_signals.FourierBasisCommonGP(
                cpl, orf=utils.hd_orf(), components=14, Tspan=tspan, name="gw"
            )
        else:
            common = gp_signals.FourierBasisGP(
                spectrum=cpl, components=14, Tspan=tspan, name="gw"
            )
        model += common
    pta = signal_base.PTA([model(p) for p in psrs])
    pta.set_default_params(wn_params)
    return pta


def read_chain(folder_path, *, burn_in=0, thin=20, max_samples=None):
    """Load the cold PTMCMC chain, preserving parameter and temporal order.

    PTMCMC appends four diagnostic columns; -4 is log posterior. Recompute
    targets by default because existing chains may use a different convention.
    """
    folder = Path(folder_path)
    params = np.atleast_1d(np.loadtxt(folder / "pars.txt", dtype=str)).tolist()
    # Temperature 1 is the posterior; never silently use a hot chain.
    files = [path for path in folder.glob("chain_*.txt") if float(path.stem[6:]) == 1.0]
    if len(files) != 1:
        raise ValueError(
            f"Expected one cold chain (chain_1.txt or chain_1.0.txt) in {folder}"
        )
    if burn_in < 0 or thin < 1 or (max_samples is not None and max_samples < 4):
        raise ValueError("burn must be >= 0, thin >= 1, and max_samples >= 4")
    chain = np.loadtxt(files[0], ndmin=2)
    if chain.shape[1] != len(params) + 4:
        raise ValueError(
            "Chain must contain len(pars.txt) parameter columns plus 4 diagnostics"
        )
    chain = chain[burn_in::thin]
    if max_samples is not None:
        chain = chain[:max_samples]
    samples, cached = chain[:, :-4], chain[:, -4]
    if len(samples) < 4 or not np.all(np.isfinite(samples)):
        raise ValueError("Need at least four finite post-burn-in posterior samples")
    print(
        f"Loaded {files[0]}: {len(samples)} samples, {len(params)} parameters",
        flush=True,
    )
    return samples, cached, params


def align_parameters(samples, params, model_names, model_type=None):
    """Map chain columns to PTA order, refusing missing or ambiguous names."""
    # Supplied CURN/HD chains use older names for the same two GW parameters.
    aliases = {
        "gw_crn_gamma": "gamma_gw",
        "gw_crn_log10_A": "log10_A_gw",
        "gw_HD_gamma": "gamma_gw",
        "gw_HD_log10_A": "log10_A_gw",
    }
    if model_type is not None:
        prefix = {"curn": "gw_crn_", "hd": "gw_HD_", "irn": ""}[model_type]
        aliases = {
            name: target
            for name, target in aliases.items()
            if prefix and name.startswith(prefix)
        }
    params = [
        aliases.get(name, name) if name not in model_names else name for name in params
    ]
    if len(set(params)) != len(params) or len(set(model_names)) != len(model_names):
        raise ValueError("Parameter names must be unique")
    if set(params) != set(model_names):
        raise ValueError(
            "Chain and PTA parameters differ: "
            f"chain only={sorted(set(params) - set(model_names))}, "
            f"PTA only={sorted(set(model_names) - set(params))}"
        )
    if params != model_names:
        print("Reordering chain parameter columns to match PTA.param_names", flush=True)
    columns = {name: index for index, name in enumerate(params)}
    return samples[:, [columns[name] for name in model_names]]


_worker_pta = None


def _worker_init(datadir, model_type):
    global _worker_pta
    _worker_pta = _build_pta(datadir, model_type)


def _worker_likelihood(theta):
    return float(_worker_pta.get_lnlikelihood(theta))


def map_morph_likelihoods(points, *, datadir, model_type, workers):
    """Spawn independent PTAs; preserve input order for the evaluator."""
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
        initargs=(datadir, model_type),
    ) as pool:
        yield from pool.map(_worker_likelihood, points, chunksize=4)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=str.lower, choices=tuple(MODEL_CHAINS), default="curn"
    )
    p.add_argument(
        "--datadir",
        type=Path,
        default=SOURCE_DIR / "15yr_stochastic_analysis/tutorials/data",
    )
    p.add_argument("--chain-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--burn", type=int, default=0)
    p.add_argument("--thin", type=int, default=10)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--nlive", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dlogz", type=float, default=0.1)
    p.add_argument("--max-iterations", type=int, default=100000)
    p.add_argument("--bandwidth-scale", type=float, default=1.0)
    p.add_argument("--bw", type=float)
    p.add_argument("--morph-phase", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--morph-batch-size", type=int, default=5000)
    p.add_argument("--morph-workers", type=int, default=1)
    p.add_argument("--walk-n-steps", type=int)
    p.add_argument("--de-weight", type=float, default=0.7)
    p.add_argument("--rwalk-weight", type=float, default=0.3)
    p.add_argument("--de-retries", type=int, default=3)
    p.add_argument("--de-adapt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--move-adapt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Build the real PTA and evaluate one retained posterior row.",
    )
    a = p.parse_args(argv)
    if (
        a.burn < 0
        or a.thin < 1
        or a.nlive < 4
        or not 0 <= a.seed < 2**32
        or a.max_iterations < 1
        or a.morph_workers < 1
        or (a.max_samples is not None and a.max_samples < 4)
        or (a.walk_n_steps is not None and a.walk_n_steps < 1)
        or a.de_retries < 0
    ):
        p.error(
            "Invalid row selection, live count, seed, workers, or iteration/walk settings"
        )
    for name in ("dlogz", "bandwidth_scale"):
        if not np.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be finite and positive")
    if a.bw is not None and (
        not np.isfinite(a.bw) or a.bw <= 0 or a.bandwidth_scale != 1
    ):
        p.error("--bw must be positive and cannot be combined with --bandwidth-scale")
    if (
        any(not np.isfinite(w) or w < 0 for w in (a.de_weight, a.rwalk_weight))
        or a.de_weight + a.rwalk_weight <= 0
    ):
        p.error("Move weights must be finite, nonnegative, with a positive sum")
    if a.morph_batch_size < 1 or (a.morph_phase and a.morph_batch_size < a.nlive):
        p.error("Morph batch size must be positive and at least nlive when enabled")
    if a.morph_workers > 1 and not a.morph_phase:
        p.error("--morph-workers > 1 requires --morph-phase")
    a.chain_dir = (
        (a.chain_dir or SOURCE_DIR / MODEL_CHAINS[a.model]).expanduser().resolve()
    )
    a.datadir = a.datadir.expanduser().resolve()
    a.output_dir = (
        (
            a.output_dir
            or Path("out/nanograv") / a.model / f"nlive_{a.nlive}_seed_{a.seed}"
        )
        .expanduser()
        .resolve()
    )
    return a


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def enterprise_log_prior(pta, theta):
    """Replace only Enterprise's negative-infinity log prior with a fallback."""
    with np.errstate(divide="ignore"):
        value = float(pta.get_lnprior(theta))
    return LOG_PRIOR_NEG_INF_FALLBACK if np.isneginf(value) else value


def main(argv=None):
    from benchmark_gshell_diagnostics import run_nismo

    from nismo import Model, MorphImportance

    args = parse_args(argv)
    if not args.audit_only and args.output_dir.exists():
        raise FileExistsError(
            f"Output exists; choose another --output-dir: {args.output_dir}"
        )
    started = perf_counter()
    samples, cached, chain_names = read_chain(
        args.chain_dir,
        burn_in=args.burn,
        thin=args.thin,
        max_samples=args.max_samples,
    )
    print(f"Building {args.model.upper()} PTA...", flush=True)
    pta = _build_pta(str(args.datadir), args.model)
    names = list(pta.param_names)
    samples = align_parameters(samples, chain_names, names, args.model)
    model = Model(
        tuple(names), pta.get_lnlikelihood, partial(enterprise_log_prior, pta)
    )
    with np.errstate(divide="ignore"):
        logprior = float(pta.get_lnprior(samples[0]))
    if not np.isfinite(logprior):
        raise ValueError("First posterior row is outside the exact PTA prior")
    loglike = float(pta.get_lnlikelihood(samples[0]))
    if not np.isfinite(loglike):
        raise ValueError("First posterior row has a nonfinite likelihood")
    audit = {
        "log_likelihood": loglike,
        "log_prior": logprior,
        "log_target": loglike + logprior,
        "saved_chain_column_minus4": float(cached[0]),
        "likelihood_calls": 1,
    }
    print(f"Audit: {len(names)} parameters, {len(samples)} rows; {audit}", flush=True)
    if args.audit_only:
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=False)
    settings = dict(
        move_weights={"de": args.de_weight, "stretch": 0.0, "rwalk": args.rwalk_weight},
        walk_n_steps=args.walk_n_steps,
        de_adapt=args.de_adapt,
        move_adapt=args.move_adapt,
        de_retries=args.de_retries,
        stretch_scale=1.3,
        morph_phase=args.morph_phase,
        morph_batch_size=args.morph_batch_size,
    )
    metadata = {
        "model": args.model,
        "max_source_sha256": MAX_SOURCE_SHA256,
        "parameters": names,
        "n_training_samples": len(samples),
        "audit": audit,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "sampler_settings": settings,
        "hdf5_files": [str(p) for p in sorted((args.datadir / "hdf5").glob("*.hdf5"))],
        "white_noise_sha256": hashlib.sha256(
            (args.datadir / "15yr_wn_dict.json").read_bytes()
        ).hexdigest(),
        "posterior_targets": "Enterprise likelihood and wrapped log prior; cached targets unused",
        "log_prior_neg_inf_fallback": LOG_PRIOR_NEG_INF_FALLBACK,
    }
    write_json(args.output_dir / "configuration.json", metadata)
    try:
        fit_started = perf_counter()
        # Explicit thin=1 avoids MorphImportance's dimension-dependent row cap.
        # Chain burn/thin/max-samples already match the MAX CLI selection.
        proposal = MorphImportance.fit(
            samples,
            parameter_names=names,
            seed=args.seed,
            thin=1,
            bandwidth_scale=args.bandwidth_scale,
            bw=args.bw,
        )
        fit_seconds = perf_counter() - fit_started
        likelihood_map = (
            partial(
                map_morph_likelihoods,
                datadir=str(args.datadir),
                model_type=args.model,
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
            collect_posterior=False,
            posterior_samples=0,
            result_dir=args.output_dir,
            morph_likelihood_map=likelihood_map,
            **settings,
        )
        stats.update(
            proposal_fit_time_s=fit_seconds,
            total_runtime_s=perf_counter() - started,
            audit_likelihood_calls=1,
            total_likelihood_calls=stats["ncall"] + 1,
        )
        write_json(args.output_dir / "benchmark.json", {**metadata, **stats})
        print(
            f"logZ = {stats['logz']:.6f} +/- {stats['logzerr']:.6f} | "
            f"{stats['ncall']} sampler likelihood calls | "
            f"{stats['total_runtime_s']:.3f}s total | {stats['termination_reason']}\n"
            f"Results: {args.output_dir}",
            flush=True,
        )
        return 0 if stats["success"] else 1
    except Exception as error:
        write_json(
            args.output_dir / "failure.json",
            {
                "error": str(error),
                "type": type(error).__name__,
                "total_runtime_s": perf_counter() - started,
            },
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
