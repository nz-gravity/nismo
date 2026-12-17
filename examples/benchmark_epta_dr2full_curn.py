#!/usr/bin/env python3
"""Estimate the EPTA DR2full CURN evidence with nismo on OzSTAR."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from functools import partial
from itertools import islice
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    # Give each likelihood worker one BLAS thread.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

EPTA_ROOT = Path(os.getenv("EPTA_ROOT", "EPTA_analysis")).expanduser()
DR2 = EPTA_ROOT / "EPTA-DR2"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=DR2 / "DR2full")
    parser.add_argument("--noisedir", type=Path, default=DR2 / "noisefiles/DR2full")
    parser.add_argument(
        "--orf-bins", type=Path, default=DR2 / "scripts_gwb/orf_bins.txt"
    )
    parser.add_argument(
        "--chain-dir", type=Path, default=EPTA_ROOT / "epta_posteriors/DR2full/curn"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sin-wave", action="store_true")
    parser.add_argument("--burn", type=int, default=70_000)
    parser.add_argument("--thin", type=int, default=40)
    parser.add_argument("--max-samples", type=int, default=5_000)
    parser.add_argument("--nlive", type=int, default=100)
    parser.add_argument("--morph-batch-size", type=int, default=3_000)
    parser.add_argument(
        "--workers",
        type=int,
        default=os.environ.get("SLURM_CPUS_PER_TASK", "1"),
        help="Processes for the initial Morph likelihood batch (Linux fork).",
    )
    parser.add_argument("--bandwidth-scale", type=float, default=1.0)
    parser.add_argument("--dlogz", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Compare rebuilt PTA values with three retained chain rows and exit.",
    )
    parser.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args(argv)
    if args.burn < 0 or args.thin < 1 or args.max_samples < 3:
        parser.error("Require burn >= 0, thin >= 1 and max-samples >= 3.")
    if not args.audit_only:
        if not 4 <= args.nlive <= args.morph_batch_size:
            parser.error("Require 4 <= nlive <= morph-batch-size.")
        if args.workers < 1 or args.max_iterations < 1 or not 0 <= args.seed < 2**32:
            parser.error(
                "Require positive workers and max-iterations, and a 32-bit seed."
            )
        if args.workers > 1 and "fork" not in mp.get_all_start_methods():
            parser.error(
                "Parallel likelihood evaluation requires fork. Use --workers 1 here."
            )
        for name in ("bandwidth_scale", "dlogz"):
            value = getattr(args, name)
            if not np.isfinite(value) or value <= 0:
                parser.error(f"--{name.replace('_', '-')} must be finite and positive.")
    if args.output_dir is None:
        args.output_dir = (
            Path("out/epta/dr2full_curn") / f"nlive_{args.nlive}_seed_{args.seed}"
        )
    return args


def files_by_pulsar(paths, pulsar_names, name_from_path):
    files = {}
    for path in sorted(paths):
        name = name_from_path(path)
        if name in pulsar_names:
            if name in files:
                raise ValueError(
                    f"Multiple {path.suffix} files for {name}: {files[name]}, {path}"
                )
            files[name] = path
    missing = pulsar_names - files.keys()
    if missing:
        raise FileNotFoundError(
            f"Missing pulsar files for {', '.join(sorted(missing))}"
        )
    return files


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def build_pta(datadir, noisedir, orf_bins, sin_wave):
    from enterprise.pulsar import Pulsar
    from enterprise.signals import parameter, selections
    from enterprise.signals.deterministic_signals import Deterministic
    from enterprise.signals.parameter import function
    from enterprise_extensions import models

    pulsar_names = set(np.loadtxt(datadir / "psrlist.txt", dtype=str, ndmin=1))
    if not pulsar_names:
        raise ValueError(f"No pulsars in {datadir / 'psrlist.txt'}")
    parfiles = files_by_pulsar(
        datadir.glob("J*/*.par"), pulsar_names, lambda path: path.name.split(".")[0]
    )
    timfiles = files_by_pulsar(
        datadir.glob("J*/*_all.tim"), pulsar_names, lambda path: path.name.split("_")[0]
    )
    noisefiles = files_by_pulsar(
        noisedir.glob("*.json"), pulsar_names, lambda path: path.stem.split("_")[0]
    )
    psrs = [
        Pulsar(str(parfiles[name]), str(timfiles[name]), ephem="DE440")
        for name in sorted(pulsar_names)
    ]
    noise = {}
    for name in sorted(pulsar_names):
        noise.update(read_json(noisefiles[name]))

    extra_signals = None
    if sin_wave:
        dataset_tmin = min(psr.toas.min() for psr in psrs)

        @function
        def sine_wave(toas, flags, A=-9, f=-9, phase=0.0):
            return 10**A * np.sin(2 * np.pi * 10**f * (toas - dataset_tmin) + phase)

        delay = sine_wave(
            A=parameter.Uniform(-9, -4)("common_sin_log10_A"),
            f=parameter.Uniform(-9, -7.7)("common_sin_log10_f"),
            phase=parameter.Uniform(0, 2 * np.pi)("common_sin_phase"),
        )
        extra_signals = Deterministic(
            delay,
            selection=selections.Selection(selections.no_selection),
            name="common_sin",
        )

    return models.model_general(
        psrs,
        noisedict=noise,
        orf="crn",
        orf_bins=np.loadtxt(orf_bins),
        common_psd="powerlaw",
        common_components=30,
        gamma_common=None,
        bayesephem=False,
        sat_orb_elements=True,
        tnequad=True,
        tm_svd=True,
        tm_marg=True,
        red_var=True,
        red_components=read_json(noisedir / "red_dict.json"),
        dm_var=True,
        dm_components=read_json(noisedir / "dm_dict.json"),
        chrom_var=True,
        chrom_components=read_json(noisedir / "chrom_dict.json"),
        chrom_kernel="diag",
        tndm=True,
        num_dmdips=2,
        dmpsr_list=["J1713+0747"],
        dm_expdip_idx=[1, 4],
        dm_expdip_tmin=[57490, 54650],
        dm_expdip_tmax=[57530, 54850],
        extra_sigs=extra_signals,
        dropout=False,
        dropout_psr=None,
    )


def read_chain(folder, burn, thin, max_samples):
    chain_names = np.loadtxt(folder / "pars.txt", dtype=str, ndmin=1).flatten().tolist()
    cold_chains = []
    for path in folder.glob("chain_*.txt"):
        try:
            temperature = float(path.stem.removeprefix("chain_"))
        except ValueError:
            continue
        if temperature == 1.0:
            cold_chains.append(path)
    if len(cold_chains) != 1:
        raise ValueError(
            f"Expected one temperature-1 chain in {folder}; found {cold_chains}"
        )
    chain_path = cold_chains[0]
    with chain_path.open(encoding="utf-8") as stream:
        rows = (
            line
            for line in stream
            if line.strip() and not line.lstrip().startswith("#")
        )
        retained = np.loadtxt(
            islice(rows, burn, burn + thin * max_samples, thin), ndmin=2
        )
    if len(retained) < 3:
        raise ValueError(f"Need at least three retained rows in {chain_path}")
    if retained.shape[1] != len(chain_names) + 4:
        raise ValueError(
            f"Expected {len(chain_names)} parameters and four diagnostics in {chain_path}"
        )
    if not np.all(np.isfinite(retained[:, :-2])):
        raise ValueError(
            f"Nonfinite parameters, log posterior, or likelihood in {chain_path}"
        )
    return chain_path, chain_names, retained[:, :-4], retained[:, -4], retained[:, -3]


def reorder_chain(samples, chain_names, model_names):
    columns = {name: index for index, name in enumerate(chain_names)}
    if len(columns) != len(chain_names):
        raise ValueError("Duplicate parameter names in pars.txt")
    if columns.keys() != set(model_names):
        raise ValueError(
            f"Chain and PTA parameters differ. Chain only: {sorted(columns.keys() - set(model_names))}. "
            f"PTA only: {sorted(set(model_names) - columns.keys())}."
        )
    return samples[:, [columns[name] for name in model_names]]


def log_prior(pta, theta):
    # Enterprise can take log(0) for a point outside a prior bound.
    with np.errstate(divide="ignore"):
        return float(pta.get_lnprior(theta))


def audit_chain(model, samples, chain_logpost, chain_loglike, burn, thin):
    audit = []
    for index in np.linspace(0, len(samples) - 1, 3, dtype=int):
        theta = samples[index]
        prior = float(model.log_prior(theta))
        if not np.isfinite(prior):
            raise ValueError(
                f"Retained row {index} has a nonfinite Enterprise log prior"
            )
        likelihood = float(model.log_likelihood(theta))
        if not np.isfinite(likelihood):
            raise ValueError(
                f"Retained row {index} has a nonfinite Enterprise log likelihood"
            )
        likelihood_delta = likelihood - chain_loglike[index]
        posterior_delta = likelihood + prior - chain_logpost[index]
        chain_row = int(burn + index * thin)
        print(
            f"Chain row {chain_row}: logL {likelihood:.8f}, log prior {prior:.8f}, "
            f"difference vs stored logL {likelihood_delta:+.3g}, "
            f"difference vs stored log posterior {posterior_delta:+.3g}",
            flush=True,
        )
        audit.append(
            {
                "chain_row_zero_based": chain_row,
                "log_prior": prior,
                "log_likelihood": likelihood,
                "chain_log_likelihood": float(chain_loglike[index]),
                "chain_log_posterior": float(chain_logpost[index]),
                "log_likelihood_delta": float(likelihood_delta),
                "log_posterior_delta": float(posterior_delta),
            }
        )
    return audit


_worker_likelihood = None


def init_worker(likelihood):
    global _worker_likelihood
    _worker_likelihood = likelihood


def eval_worker(theta):
    return float(_worker_likelihood(theta))


def map_likelihoods(points, *, likelihood, workers):
    # Inherit the PTA built in the parent process, including the DE440 data.
    with mp.get_context("fork").Pool(
        workers, initializer=init_worker, initargs=(likelihood,)
    ) as pool:
        yield from pool.imap(eval_worker, points, chunksize=4)


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from nismo import Model, MorphImportance, NestedImportanceSampler

    if not args.audit_only and args.output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {args.output_dir}. Choose another --output-dir."
        )
    started = perf_counter()
    path, chain_names, samples, cached_logpost, cached_loglike = read_chain(
        args.chain_dir,
        args.burn,
        args.thin,
        args.max_samples,
    )
    print(
        f"Loaded {len(samples)} rows from {path}. Building the DR2full CURN PTA.",
        flush=True,
    )
    pta = build_pta(args.datadir, args.noisedir, args.orf_bins, args.sin_wave)
    model = Model(tuple(pta.param_names), pta.get_lnlikelihood, partial(log_prior, pta))
    samples = reorder_chain(samples, chain_names, model.parameter_names)
    print(f"Aligned {model.ndim} parameters to the Enterprise PTA order.", flush=True)
    audit = audit_chain(
        model, samples, cached_logpost, cached_loglike, args.burn, args.thin
    )
    if args.audit_only:
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "chain_file": str(path),
        "n_training_samples": len(samples),
        "parameter_names": model.parameter_names,
        "audit": audit,
    }
    report_file = args.output_dir / "run.json"
    try:
        fit_started = perf_counter()
        proposal = MorphImportance.fit(
            samples,
            parameter_names=model.parameter_names,
            seed=args.seed,
            bandwidth_scale=args.bandwidth_scale,
            thin=1,
        )
        report["proposal_fit_seconds"] = perf_counter() - fit_started
        likelihood_map = None
        if args.workers > 1:
            likelihood_map = partial(
                map_likelihoods, likelihood=model.log_likelihood, workers=args.workers
            )
        sampler = NestedImportanceSampler(
            model=model,
            importance=proposal,
            nlive=args.nlive,
            seed=args.seed,
            morph_phase=True,
            morph_batch_size=args.morph_batch_size,
            morph_likelihood_map=likelihood_map,
            move_weights={"de": 0.8, "rwalk": 0.2},
            de_adapt=True,
            move_adapt=True,
        )
        result = sampler.run(
            dlogz=args.dlogz,
            max_iterations=args.max_iterations,
            print_progress=args.progress,
        )
        result.save(args.output_dir)
        success = result.termination_reason in {"dlogz", "flat_log_psi"}
        report.update(
            logz=result.logz,
            logzerr=result.logzerr,
            success=success,
            termination_reason=result.termination_reason,
            n_likelihood_calls=result.n_likelihood_calls,
            total_likelihood_calls=result.n_likelihood_calls + len(audit),
        )
        print(
            f"logZ = {result.logz:.6f} +/- {result.logzerr:.6f} | "
            f"{result.n_likelihood_calls} sampler likelihood calls | {result.termination_reason}\n"
            f"Results: {args.output_dir}",
            flush=True,
        )
        return 0 if success else 1
    except Exception as exc:
        report.update(success=False, error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        report["total_runtime_seconds"] = perf_counter() - started
        report_file.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    raise SystemExit(main())
