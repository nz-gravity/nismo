"""Combine saved D=60 Gaussian-shell job results without rerunning samplers."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory containing n100, n200, ..."
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--nlive", type=int, nargs="+", help="Only include these nlive values"
    )
    args = parser.parse_args()

    benchmark_path = Path(__file__).resolve().parent / "benchmark_gshell_diagnostics.py"
    spec = importlib.util.spec_from_file_location("gshell_benchmark", benchmark_path)
    benchmark = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(benchmark)

    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    configs = []
    reference_fingerprints = set()
    for job in sorted(source.glob("n[0-9]*"), key=lambda path: int(path.name[1:])):
        nlive = int(job.name[1:])
        if args.nlive is not None and nlive not in args.nlive:
            continue
        config = json.loads((job / "benchmark_config.json").read_text(encoding="utf-8"))
        reference = json.loads(
            (job / "reference_posterior_dynesty.json").read_text(encoding="utf-8")
        )
        settings = dict(config["arguments"])
        for key in (
            "nlive",
            "output_dir",
            "resume",
            "overwrite",
            "plot_only",
            "aggregate_from",
            "progress",
            "show",
        ):
            settings.pop(key, None)
        configs.append((job.name, settings, config["source_digest"]))
        reference_fingerprints.add(reference["run_fingerprint"])
        if config["true_logz"] != -139.95 or config["arguments"]["nlive"] != [nlive]:
            raise ValueError(f"Unexpected evidence reference or nlive in {job}")
        for key, row in benchmark.read_raw_rows(job / "raw_runs.csv").items():
            if key in rows or key[1] != nlive:
                raise ValueError(f"Duplicate or misplaced run {key} in {job}")
            rows[key] = row

    if not configs:
        raise ValueError("No nlive job folders were found")
    settings_by_job = {name: settings for name, settings, _ in configs}
    varied_settings = {
        key: {name: settings.get(key) for name, settings in settings_by_job.items()}
        for key in configs[0][1]
        if len(
            {
                json.dumps(settings.get(key), sort_keys=True)
                for settings in settings_by_job.values()
            }
        )
        > 1
    }
    if set(varied_settings) - {"morph_batch_size", "training_thin"}:
        raise ValueError(f"Incompatible job settings: {sorted(varied_settings)}")
    if len(reference_fingerprints) != 1:
        raise ValueError("JSD diagnostics use different reference posteriors")

    benchmark.write_raw_rows(output / "raw_runs.csv", rows)
    nlive_values = {int(name[1:]) for name, _, _ in configs}
    summaries = benchmark.summarize_rows(
        rows=rows,
        repeats=100,
        ncall_metric="direct",
        summary_path=output / "summary.csv",
        requested_nlive=nlive_values,
    )
    benchmark.plot_summary(
        summaries=summaries,
        true_logz=-139.95,
        ncall_metric="direct",
        logarithmic_ncall_axis=True,
        output_dir=output,
        show=False,
    )
    benchmark.plot_jsd_summary(summaries=summaries, output_dir=output, show=False)
    benchmark.plot_kl_summary(summaries=summaries, output_dir=output, show=False)
    benchmark.plot_kl_summary(
        summaries=summaries, output_dir=output, show=False, reference="proposal"
    )
    (output / "aggregation.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "nlive": sorted(nlive_values),
                "repeats_requested": 100,
                "ncall_metric": "direct",
                "true_logz": -139.95,
                "source_digests": {name: digest for name, _, digest in configs},
                "varied_settings": varied_settings,
                "reference_fingerprint": next(iter(reference_fingerprints)),
                "note": "Saved jobs differ in source digest, Morph batch size, and training thinning. Model settings and JSD reference fingerprint match. Failed runs are excluded from plotted means and standard deviations.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for row in summaries:
        print(
            f"{row['nlive']:3} {row['method']:15} {row['n_success']:3}/{row['n_requested']}"
        )
    print(f"Saved combined plots and summary to {output}")


if __name__ == "__main__":
    main()
