"""Run, pause, or check the 100-injection NISMO campaign."""

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REVISIONS = {
    "bbh_nismo_simulation_study": "b0ebff81e8746251c1e2a92b496051e2ae623103",
    "bbh_sampler_benchmarks": "de448a58fe27fec2a705dc9683f453ef18f98554",
    "historical-sampler": "1c0b92a4c2db7174f34afd566049961d6fbdb0bf",
}
SAMPLER_ARGS = [
    "--demo-settings",
    "--morph-phase",
    "--demo-pool-size",
    "200000",
    "--demo-moves",
    "de-rwalk",
    "--nlive",
    "100",
    "--dlogz",
    "0.1",
    "--max-iterations",
    "10000",
    "--de-retries",
    "3",
    "--allow-heuristic-recovery",
]


def check_revisions(cache):
    for repo, revision in REVISIONS.items():
        git = ["git", "--no-optional-locks", "-C", str(cache / repo)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output([*git, "status", "--porcelain"], text=True)
        if head != revision or changes:
            raise RuntimeError(
                f"Expected a clean checkout at {revision} in {cache / repo}"
            )


def pilot_jobs(cheap):
    with zipfile.ZipFile(cheap) as archive:
        prefix = archive.namelist()[0].split("/")[0]
        return [
            {
                "event": event,
                "pilot_likelihood_calls": json.loads(
                    archive.read(f"{prefix}/events/injection_{event:03d}/summary.json")
                )["likelihood_evaluations"],
            }
            for event in range(100)
        ]


def completed_result(directory):
    if directory is None or not (directory / "nis/result.npz").is_file():
        return False
    try:
        json.loads((directory / "comparison.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return True


def run_stage(command, log_path, active, publish, paused, lock):
    start = time.monotonic()
    with (
        log_path.open("x") as log,
        subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        ) as process,
    ):
        try:
            while process.poll() is None:
                publish(
                    "pausing" if paused() else "running",
                    active={
                        **active,
                        "worker_pid": process.pid,
                        "log": str(log_path),
                        "elapsed_seconds": time.monotonic() - start,
                    },
                )
                if paused():
                    break
                with contextlib.suppress(subprocess.TimeoutExpired):
                    return process.wait(timeout=3)
        finally:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        return process.returncode


def run(cache, root, scale):
    scripts = cache / "bbh_nismo_simulation_study/scripts"
    sys.path.insert(0, str(scripts))
    import run_sequential_campaign as campaign

    pause_file = root / "PAUSE"
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    def paused():
        return stop_requested or pause_file.exists()

    outcomes = []
    plan = {
        "campaign_root": str(root),
        "jobs": [{"event": event} for event in range(100)],
        "overrides": ["--move-adapt", "--bandwidth-scale", scale],
    }

    def publish(state, active=None, error=None):
        campaign.publish(root, plan, outcomes, state, active, error)

    with campaign.acquire_lock(root / "controller.lock") as lock:
        pause_file.unlink(missing_ok=True)
        (root / "STOP_AFTER_CURRENT").unlink(missing_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        try:
            return run_events(
                cache, root, scripts, campaign, plan, outcomes, publish, paused, lock
            )
        except Exception as error:
            publish("blocked", error=f"{type(error).__name__}: {error}")
            raise


def run_events(cache, root, scripts, campaign, plan, outcomes, publish, paused, lock):
    cheap = cache / "baselines/bbh_100_cheap_dynesty_nlive100_compact_20261104_v1.zip"
    reference = (
        cache / "baselines/bbh_100_reference_dynesty_nlive2000_compact_20261104_v1.zip"
    )
    override = Path(__file__).with_name("bbh_move_adapt_worker.py")
    check_revisions(cache)
    for archive in (cheap, reference):
        subprocess.run(
            [sys.executable, scripts / "verify_results.py", archive], check=True
        )
    plan.update(
        jobs=pilot_jobs(cheap),
        revisions=REVISIONS,
        sampler_args=SAMPLER_ARGS,
        fit_seed_base=20261104,
        seed_base=20262104,
        inputs={str(path): campaign.sha(path) for path in (cheap, reference, override)},
    )
    plan_path = root / "plan.json"
    if plan_path.exists():
        if campaign.read(plan_path) != plan:
            raise RuntimeError(
                f"Campaign inputs or settings changed since {plan_path} was written"
            )
    else:
        campaign.derived(plan_path, plan)

    receipts = root / "outcomes"
    receipts.mkdir(exist_ok=True)
    for receipt in sorted(receipts.glob("event_*.json")):
        outcome = campaign.read(receipt)
        for filename, key in (
            ("nis/result.npz", "result_sha256"),
            ("comparison.json", "comparison_sha256"),
            ("failure.json", "failure_sha256"),
        ):
            if (
                key in outcome
                and campaign.sha(Path(outcome["output"]) / filename) != outcome[key]
            ):
                raise RuntimeError(
                    f"Saved result changed for {receipt.stem}: {filename}"
                )
        outcomes.append(outcome)
    recorded = {row["event"] for row in outcomes}
    common = [
        "--cheap",
        cheap,
        "--reference",
        reference,
        "--benchmark-repo",
        cache / "bbh_sampler_benchmarks",
        "--nismo-repo",
        cache / "historical-sampler",
    ]
    publish("running")
    for job in plan["jobs"]:
        event = job["event"]
        if event in recorded:
            continue
        if paused() or (root / "STOP_AFTER_CURRENT").exists():
            publish("paused")
            return 0
        label = f"event_{event:03d}"
        directory = root / "events" / label
        directory.mkdir(parents=True, exist_ok=True)
        attempts = sorted(directory.glob("attempt_*"))
        previous = attempts[-1] / "result" if attempts else None
        if completed_result(previous):
            outcome = campaign.classify(previous, event, None)
        else:
            next_attempt = int(attempts[-1].name.split("_")[-1]) + 1 if attempts else 1
            attempt = directory / f"attempt_{next_attempt:03d}"
            attempt.mkdir()
            target_root = attempt / "reconstruction"
            target = target_root / label
            output = attempt / "result"
            active = {"event": event, "attempt": next_attempt, "output": str(output)}
            code = run_stage(
                [
                    sys.executable,
                    scripts / "probe_local_reconstruction.py",
                    *common,
                    "--output",
                    target_root,
                    "--all-cheap-rows",
                    "--events",
                    str(event),
                ],
                attempt / "reconstruction.log",
                {**active, "stage": "reconstruction"},
                publish,
                paused,
                lock,
            )
            if paused():
                publish("paused")
                return 0
            if code:
                raise RuntimeError(
                    f"Reconstruction failed for {label}. See {attempt / 'reconstruction.log'}"
                )
            code = run_stage(
                [
                    sys.executable,
                    override,
                    *plan["overrides"],
                    scripts / "local_morphnis.py",
                    str(event),
                    *common,
                    "--data",
                    target / "strain.npz",
                    "--reconstruction-audit",
                    target / "reconstruction_validation.json",
                    "--output",
                    output,
                    "--fit-seed",
                    str(plan["fit_seed_base"] + event),
                    "--seed",
                    str(plan["seed_base"] + event),
                    *SAMPLER_ARGS,
                ],
                attempt / "sampler.log",
                {**active, "stage": "sampling"},
                publish,
                paused,
                lock,
            )
            if paused() and not completed_result(output):
                publish("paused")
                return 0
            outcome = campaign.classify(output, event, None if paused() else code)
        outcome["recorded_utc"] = campaign.now()
        campaign.derived(receipts / f"{label}.json", outcome)
        outcomes.append(outcome)
        publish("running")
    publish("completed")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=os.environ.get("BBH_CAMPAIGN_ROOT")
    )
    parser.add_argument(
        "--bandwidth-scale",
        type=float,
        default=2,
        help="Silverman KDE bandwidth multiplier (default: %(default)s)",
    )
    parser.add_argument(
        "action", choices=("run", "pause", "status"), nargs="?", default="run"
    )
    args = parser.parse_args()
    if not math.isfinite(args.bandwidth_scale) or args.bandwidth_scale <= 0:
        parser.error("--bandwidth-scale must be finite and positive")
    scale = str(args.bandwidth_scale).removesuffix(".0")
    default_output = (
        Path(__file__).resolve().parents[2] / "out" / f"bbh_nis_100_scale{scale}"
    )
    root = (args.output or default_output).resolve()
    if args.action == "status":
        status = root / "status.json"
        print(
            status.read_text().rstrip()
            if status.exists()
            else "Campaign has not started."
        )
        return 0
    if args.action == "pause":
        if not (root / "controller.lock").exists():
            parser.error("Campaign has not started.")
        (root / "PAUSE").touch()
        print(
            "Pause requested. Check status to confirm the active attempt has stopped."
        )
        return 0
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            name: "1"
            for name in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
    )
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".matplotlib"))
    return run(args.cache.resolve(), root, scale)


if __name__ == "__main__":
    raise SystemExit(main())
