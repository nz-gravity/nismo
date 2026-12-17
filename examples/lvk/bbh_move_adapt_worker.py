"""Apply demo overrides to the pinned BBH study worker."""

import argparse
import importlib.util
import math
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move-adapt", action="store_true")
    parser.add_argument("--bandwidth-scale", type=float)
    parser.add_argument("worker", type=Path)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.bandwidth_scale is not None and not (
        math.isfinite(args.bandwidth_scale) and args.bandwidth_scale > 0
    ):
        parser.error("--bandwidth-scale requires a finite positive number")

    worker_path = args.worker.resolve()
    sys.argv[:] = [str(worker_path), *args.worker_args]
    spec = importlib.util.spec_from_file_location("bbh_study_worker", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    resolve_demo_settings = worker.resolve_demo_settings

    def resolve_overridden_demo_settings(repo, event, output, morph_phase=False):
        settings = resolve_demo_settings(repo, event, output, morph_phase)
        if args.move_adapt:
            settings["move_adapt"] = True
        if args.bandwidth_scale is not None:
            settings["bandwidth_scale"] = args.bandwidth_scale
        return settings

    worker.resolve_demo_settings = resolve_overridden_demo_settings
    worker.main()


if __name__ == "__main__":
    main()
