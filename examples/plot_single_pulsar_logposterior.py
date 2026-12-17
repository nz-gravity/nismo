#!/usr/bin/env python3
"""Plot every stored cold-chain log posterior for four single-pulsar models.

Uses the discovery rules and PTMCMC column convention of
benchmark_single_pulsar_noise.py. No burn-in removal, thinning, finite-value
filtering, or path simplification is applied. The horizontal coordinate is the
1-based saved row, because these files do not store original sampler iteration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark_single_pulsar_noise import default_nanograv_dir, discover_chains

MODELS = {
    "wn": "White noise (WN)",
    "rn": "WN + red noise (RN)",
    "dmgp": "WN + dispersion-measure GP (DM GP)",
    "rn_dmgp": "WN + RN + DM GP",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pulsar", default="J1713+0747")
    parser.add_argument("--nanograv-dir", type=Path, default=default_nanograv_dir())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.nanograv_dir.resolve()
    output = args.output_dir or Path("out/pta") / args.pulsar / "logposterior_trace"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    discovered = discover_chains(root)
    reference_burn = 40_000
    report = {
        "pulsar": args.pulsar,
        "nanograv_dir": str(root),
        "burn_in_removed": 0,
        "additional_thinning": 1,
        "x_coordinate": "1-based saved cold-chain row; original iterations not recorded",
        "column_evidence": [
            "examples/benchmark_single_pulsar_noise.py: load_training returns data[:, -4] as log posterior and data[:, -3] as log likelihood",
            str(root / "ce_logZ.ipynb")
            + ": read_pt_post_eval uses -4; read_pt_lnlike_eval uses -3; analysis burn=40000",
        ],
        "verification_limit": "Enterprise, enterprise_extensions, h5pulsar and PTMCMCSampler are unavailable in the plotting environment; densities were not independently recomputed. Parameter names are unavailable when pars.txt/params.txt is absent. Stored log prior is inferred as log posterior minus log likelihood.",
        "burn_in_note": "40000 is the original notebook's analysis choice, not a verified convergence threshold for these chains. All stored rows, including any burn-in, are plotted. No metadata establishes whether files were trimmed before saving.",
        "iteration_note": "single_pulsar_post.py mentions sampler default thinning by 10, but does not establish the exact history of these four files. No conversion to original iteration is assumed.",
        "models": {},
        "missing_models": [],
    }
    # Ensure the rendered line includes every vertex, even in the PDF backend.
    plt.rcParams.update({"path.simplify": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    colors = ("#245c91", "#b45728", "#228078", "#7655a3")
    for (model, label), ax, color in zip(MODELS.items(), axes.flat, colors):
        case = f"{args.pulsar}_{model}"
        path = discovered.get(case)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel("MCMC saved iteration (row index, 1-based)")
        ax.set_ylabel("Stored log posterior")
        ax.grid(alpha=0.18)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if path is None:
            report["missing_models"].append(case)
            ax.text(0.5, 0.5, "Cold chain missing", ha="center", transform=ax.transAxes)
            continue
        # loadtxt fails loudly on inconsistent widths; no rows are silently lost.
        data = np.loadtxt(path, ndmin=2)
        nrows, width = data.shape
        if width < 5:
            raise ValueError(
                f"Expected parameter columns plus four diagnostics: {path}"
            )
        logpost, loglike = data[:, -4], data[:, -3]
        if not np.isfinite(data[:, :-2]).all():
            raise ValueError(f"Non-finite parameter or density entries: {path}")
        prior = logpost - loglike
        covpath = path.with_name("cov.npy")
        covshape = (
            list(np.load(covpath, allow_pickle=False).shape)
            if covpath.exists()
            else None
        )
        if covshape is not None and covshape != [width - 4, width - 4]:
            raise ValueError(f"Chain width and covariance dimension disagree: {path}")
        namepaths = [path.with_name(f) for f in ("pars.txt", "params.txt")]
        available_names = [str(p) for p in namepaths if p.exists() and p.stat().st_size]
        if nrows > reference_burn:
            ax.axvline(
                reference_burn + 0.5,
                color="#555555",
                ls="--",
                lw=1,
                label="Notebook burn-in: first 40,000 rows (retained)",
            )
            ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
        ax.plot(np.arange(1, nrows + 1), logpost, color=color, lw=0.55)
        ax.set_xlim(1, max(nrows, 2))
        burntext = (
            f"Notebook cut leaves {nrows - reference_burn:,} rows"
            if nrows > reference_burn
            else "Notebook 40,000-row cut exceeds chain length"
        )
        ax.text(
            0.98,
            0.16,
            f"{nrows:,} rows; {width - 4} parameters\n{burntext}",
            ha="right",
            va="top",
            fontsize=8,
            transform=ax.transAxes,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        entry = {
            "chain": str(path.resolve()),
            "rows": nrows,
            "total_columns": width,
            "parameter_columns": width - 4,
            "log_posterior_column_1based": width - 3,
            "log_likelihood_column_1based": width - 2,
            "log_posterior_range": [float(logpost.min()), float(logpost.max())],
            "inferred_log_prior_range": [float(prior.min()), float(prior.max())],
            "inferred_log_prior_peak_to_peak": float(np.ptp(prior)),
            "all_parameters_and_densities_finite": True,
            "covariance_shape": covshape,
            "parameter_name_files": available_names,
            "rows_remaining_if_notebook_burn_applied": max(0, nrows - reference_burn),
            "density_precision_note": "Stored density columns have six decimal places; subtraction has corresponding rounding uncertainty.",
        }
        report["models"][model] = entry
    fig.suptitle(
        f"{args.pulsar}: cold-chain log posterior traces\n"
        "log posterior = log likelihood + log prior | all stored samples; no burn-in removal or additional thinning",
        fontsize=13,
    )
    basename = args.pulsar + "_logposterior_trace"
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{basename}.{extension}", dpi=180)
    plt.close(fig)
    (output / "chain_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Saved PNG, PDF and chain_audit.json in {output}")


if __name__ == "__main__":
    main()
