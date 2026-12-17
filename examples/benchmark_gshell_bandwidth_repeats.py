"""Run independent NISMO repeats in parallel, with one CPU per bandwidth."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from benchmark_gaussian_shell import reference_logz
from benchmark_gshell_bandwidth_sweep import (
    MOVE_WEIGHTS,
    NLIVE,
    SUMMARY_FIELDS,
    append_rows,
    plot_posterior_corner,
    run_bandwidth,
    save_run,
)
from benchmark_gshell_diagnostics import (
    TwinGaussianShell,
    build_nismo_model,
    check_morph_environment,
    deterministic_seed,
    package_version,
    prepare_training_samples,
    run_dynesty,
)


def available_cpus():
    if sys.platform != "win32":
        return sorted(os.sched_getaffinity(0))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(
        ctypes.c_void_p(-1), ctypes.byref(process_mask), ctypes.byref(system_mask)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return [
        i for i in range(process_mask.value.bit_length()) if process_mask.value >> i & 1
    ]


def pin_cpu(cpu):
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.SetProcessAffinityMask(
            ctypes.c_void_p(-1), ctypes.c_size_t(1 << cpu)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {cpu})
    if available_cpus() != [cpu]:
        raise RuntimeError(f"Could not verify affinity to logical CPU {cpu}")


def spread_cpus(cpus):
    """Prefer separate physical cores before assigning their SMT siblings."""
    if sys.platform != "win32":
        return cpus

    class ProcessorInfo(ctypes.Structure):
        _fields_ = [
            ("mask", ctypes.c_size_t),
            ("relationship", ctypes.c_int),
            ("reserved", ctypes.c_ulonglong * 2),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = ctypes.c_ulong()
    kernel.GetLogicalProcessorInformation(None, ctypes.byref(size))
    records = (ProcessorInfo * (size.value // ctypes.sizeof(ProcessorInfo)))()
    if not kernel.GetLogicalProcessorInformation(records, ctypes.byref(size)):
        return cpus
    first_threads = []
    for record in records:
        if record.relationship == 0:  # RelationProcessorCore
            cpu = next((cpu for cpu in cpus if record.mask & (1 << cpu)), None)
            if cpu is not None:
                first_threads.append(cpu)
    return first_threads + [cpu for cpu in cpus if cpu not in first_threads]


def shell(ndim):
    return TwinGaussianShell(
        ndim=ndim,
        prior_half_width=6.0,
        shell_width=0.1,
        shell_radius=2.0,
        center_offset=3.5,
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def scale_dir(output, scale):
    return output / f"scale_{scale}"


def run_worker(output, index):
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    scale = config["bandwidth_scales"][index]
    cpu = config["cpus"][index]
    pin_cpu(cpu)
    print(
        f"Bandwidth {scale:g}× pinned to logical CPU {cpu} (PID {os.getpid()})",
        flush=True,
    )
    model = build_nismo_model(shell(config["ndim"]))
    training = np.load(output / "training.npy")
    posterior_path = output / f"posterior_scale_{scale}.npy"
    complete = True
    for repeat, seed in enumerate(config["nismo_seeds"][index], start=1):
        directory = scale_dir(output, scale) / f"repeat_{repeat:02d}"
        directory.mkdir(exist_ok=True)
        summary_path = directory / "summary.csv"
        if summary_path.is_file():
            with summary_path.open(newline="", encoding="utf-8") as stream:
                previous = next(csv.DictReader(stream), None)
            if previous is not None:
                complete &= previous["status"] == "success"
                continue
            summary_path.unlink()
        trace = directory / "evidence_trace.csv"
        if trace.is_file():
            trace.rename(directory / f"interrupted_trace_{uuid.uuid4().hex}.csv")
        print(f"Repeat {repeat}/{config['repeats']}, seed {seed}", flush=True)
        run = {"method": "nismo", "bandwidth_scale": scale, "seed": seed}
        try:
            stats, run["proposal_fit_time_s"], samples = run_bandwidth(
                scale=scale,
                model=model,
                training=training,
                fit_seed=config["fit_seed"],
                seed=seed,
                dlogz=config["dlogz"],
                max_iterations=100_000,
                progress=False,
                morph_phase=True,
                morph_batch_size=config["morph_batch_size"],
                save_posterior=not posterior_path.exists(),
            )
        except Exception as exc:
            complete = False
            message = f"{type(exc).__name__}: {exc}"
            print(message, flush=True)
            append_rows(
                directory / "summary.csv",
                SUMMARY_FIELDS,
                [dict(run, status="failed", message=message)],
            )
            continue
        complete &= stats["success"]
        run.update(
            status="success" if stats["success"] else "incomplete",
            termination_reason=stats["termination_reason"],
        )
        if stats["success"] and samples is not None:
            np.save(posterior_path, samples)
            write_json(
                posterior_path.with_suffix(".json"),
                {
                    "bandwidth_scale": scale,
                    "repeat": repeat,
                    "seed": seed,
                    "n_draws": len(samples),
                    "columns": list(model.parameter_names),
                },
            )
        save_run(directory, run, stats, config["reference_logz"])
    return 0 if complete else 1


def run_experiment(args):
    output = args.output_dir.resolve()
    if args.resume:
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        if not (output / "training.npy").is_file():
            raise ValueError("Resume requires the saved Dynesty training samples")
        check_morph_environment()
        return run_workers(output, config)

    scales = sorted(args.bandwidth_scales)
    cpus = spread_cpus(available_cpus())
    if (
        len(scales) != len(set(scales))
        or any(not math.isfinite(s) or s <= 0 for s in scales)
        or len(scales) > len(cpus)
    ):
        raise ValueError(
            "Provide distinct positive bandwidths with one available CPU each."
        )
    if (
        args.repeats < 1
        or args.ndim < 2
        or args.seed < 0
        or args.morph_batch_size < NLIVE
    ):
        raise ValueError(
            "Use at least one repeat, two dimensions, and 100 Morph proposals."
        )
    if not math.isfinite(args.dlogz) or args.dlogz <= 0:
        raise ValueError("--dlogz must be finite and positive")
    check_morph_environment()
    true_logz, bound = reference_logz(args.ndim)
    pilot_seed, fit_seed = (
        deterministic_seed(args.seed, method_code=code, nlive=NLIVE, repeat=0)
        for code in (1, 3)
    )
    seeds = [
        [
            deterministic_seed(
                args.seed, method_code=100 + index, nlive=NLIVE, repeat=repeat
            )
            for repeat in range(args.repeats)
        ]
        for index in range(len(scales))
    ]
    distinct_seeds = {seed for group in seeds for seed in group}
    if len(distinct_seeds) != len(scales) * args.repeats:
        raise ValueError("NISMO seed collision. Use a different --seed.")

    output.mkdir(parents=True)
    config = {
        "ndim": args.ndim,
        "nlive": NLIVE,
        "morph_phase": True,
        "morph_batch_size": args.morph_batch_size,
        "move_weights": MOVE_WEIGHTS,
        "bandwidth_scales": scales,
        "cpus": cpus[: len(scales)],
        "repeats": args.repeats,
        "seed": args.seed,
        "pilot_seed": pilot_seed,
        "fit_seed": fit_seed,
        "nismo_seeds": seeds,
        "dlogz": args.dlogz,
        "training_thin": 5,
        "reference_logz": true_logz,
        "reference_box_truncation_bound": bound,
        "versions": {
            name: package_version(name)
            for name in ("dynesty", "morphZ", "numpy", "scipy")
        },
    }
    write_json(output / "config.json", config)
    pilot_dir = output / "dynesty"
    pilot_dir.mkdir()
    print("Running the shared Dynesty training pilot", flush=True)
    pilot, posterior = run_dynesty(
        model=shell(args.ndim),
        nlive=NLIVE,
        seed=pilot_seed,
        dlogz=args.dlogz,
        bound="multi",
        walks=None,
        facc=0.5,
        progress=False,
        collect_posterior=True,
        collect_evidence_trace=True,
    )
    save_run(
        pilot_dir,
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
    np.save(
        output / "training.npy",
        prepare_training_samples(posterior, thin=5, max_samples=0, seed=fit_seed),
    )
    return run_workers(output, config)


def run_workers(output, config):
    scales = config["bandwidth_scales"]
    repeats = config["repeats"]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8",
    )
    workers = []
    for index, scale in enumerate(scales):
        directory = scale_dir(output, scale)
        directory.mkdir(exist_ok=True)
        with (directory / "worker.log").open("a", encoding="utf-8") as log:
            workers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--output-dir",
                        str(output),
                        "--worker",
                        str(index),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
    print(f"Launched {len(workers)} bandwidth workers", flush=True)
    codes = [worker.wait() for worker in workers]
    rows = []
    for scale in scales:
        for repeat in range(1, repeats + 1):
            path = scale_dir(output, scale) / f"repeat_{repeat:02d}" / "summary.csv"
            if path.is_file():
                with path.open(newline="", encoding="utf-8") as stream:
                    rows.extend(
                        dict(row, repeat=repeat) for row in csv.DictReader(stream)
                    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("repeat", *SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    plot_posterior_corner(output, show=False)
    return int(any(codes) or len(rows) != len(scales) * repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bandwidth-scales", type=float, nargs="+", default=[1, 1.5, 2, 2.5, 3]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--ndim", type=int, default=60)
    parser.add_argument("--morph-batch-size", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--dlogz", type=float, default=0.1)
    parser.add_argument(
        "--resume", action="store_true", help="Run repeats missing a summary."
    )
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        return run_worker(args.output_dir, args.worker)
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
