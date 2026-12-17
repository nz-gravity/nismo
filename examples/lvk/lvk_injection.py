#!/usr/bin/env python3
"""
Minimal LVK BBH demo: standard nested sampling vs cheap nested sampling + nismo.

The point of this script is not to run a production CBC analysis.
It is a small controlled experiment:

    reference:
        Bilby + Dynesty with a sensible number of live points

    fast:
        deliberately cheap Dynesty run
        -> fit a MorphZ importance density to its posterior
        -> nismo using the same Bilby likelihood and sampled priors

To keep the demo fast we sample only four intrinsic parameters:
    chirp_mass, mass_ratio, a_1, a_2

All extrinsic parameters and spin directions are fixed to the injected values.

Run from the repository root on Linux or macOS (lalsuite has no Windows wheel):

    uv sync --locked --extra lvk --extra morph
    uv run --locked --extra lvk --extra morph python examples/lvk_injection.py \
        --reference-profile fast

Use --reference-profile prod for the longer reference benchmark. The NIS branch
uses 80% differential evolution and 20% stretch moves with adaptive DE.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from nismo import Model, MorphImportance, NestedImportanceSampler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DURATION = 4.0
SAMPLING_FREQUENCY = 1024.0
MINIMUM_FREQUENCY = 20.0

INJECTION = dict(
    chirp_mass=30.0,
    mass_ratio=0.8,
    a_1=0.30,
    a_2=0.20,
    tilt_1=0.0,
    tilt_2=0.0,
    phi_12=0.0,
    phi_jl=0.0,
    luminosity_distance=1000.0,
    theta_jn=0.4,
    psi=2.0,
    phase=1.0,
    geocent_time=1126259642.4,
    ra=1.3,
    dec=-1.0,
)

SAMPLED_PARAMETERS = (
    "chirp_mass",
    "mass_ratio",
    "a_1",
    "a_2",
)


# ---------------------------------------------------------------------------
# Bilby problem
# ---------------------------------------------------------------------------


def make_problem(seed: int = 1234):
    """Create one reproducible H1-L1 BBH injection and its Bilby likelihood."""

    import bilby

    bilby.core.utils.random.seed(seed)

    waveform_arguments = dict(
        waveform_approximant="IMRPhenomXPHM",
        reference_frequency=20.0,
        minimum_frequency=MINIMUM_FREQUENCY,
    )

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=DURATION,
        sampling_frequency=SAMPLING_FREQUENCY,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=waveform_arguments,
    )

    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])

    # Gaussian noise from the detector PSDs.
    ifos.set_strain_data_from_power_spectral_densities(
        sampling_frequency=SAMPLING_FREQUENCY,
        duration=DURATION,
        start_time=INJECTION["geocent_time"] - 2.0,
    )

    ifos.inject_signal(
        waveform_generator=waveform_generator,
        parameters=INJECTION,
    )

    priors = bilby.gw.prior.BBHPriorDict()

    # Sample only four parameters. Everything else is fixed.
    priors["chirp_mass"] = bilby.core.prior.Uniform(
        25.0, 35.0, name="chirp_mass", unit="$M_{\\odot}$"
    )
    priors["mass_ratio"] = bilby.core.prior.Uniform(0.5, 1.0, name="mass_ratio")
    priors["a_1"] = bilby.core.prior.Uniform(0.0, 0.8, name="a_1")
    priors["a_2"] = bilby.core.prior.Uniform(0.0, 0.8, name="a_2")

    # Component masses are derived from (Mc, q), so remove their default priors.
    priors.pop("mass_1", None)
    priors.pop("mass_2", None)

    for key, value in INJECTION.items():
        if key not in SAMPLED_PARAMETERS:
            priors[key] = value

    likelihood = bilby.gw.GravitationalWaveTransient(
        interferometers=ifos,
        waveform_generator=waveform_generator,
        priors=priors,
        distance_marginalization=False,
        phase_marginalization=False,
        time_marginalization=False,
    )

    return likelihood, priors


# ---------------------------------------------------------------------------
# Reference analysis
# ---------------------------------------------------------------------------


REFERENCE_PROFILES = {
    # Laptop/demo reference: converged enough for iteration and plotting.
    "fast": dict(
        nlive=300,
        dlogz=0.5,
        sample="rslice",
        slices=5,
        bound="multi",
    ),
    # Production-style reference: deliberately expensive, used for the final
    # benchmark rather than every development run.
    "prod": dict(
        nlive=1000,
        dlogz=0.1,
        sample="acceptance-walk",
        naccept=60,
        bound="live",
    ),
}


def run_reference(likelihood, priors, outdir: Path, profile: str = "fast"):
    """Run the conventional Bilby-Dynesty reference analysis."""

    import bilby

    settings = REFERENCE_PROFILES[profile]
    t0 = time.perf_counter()

    print(f"\nRunning {profile!r} reference settings: {settings}")

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        **settings,
        injection_parameters=INJECTION,
        outdir=str(outdir / f"reference_{profile}"),
        label=f"reference_{profile}",
        resume=False,
        clean=True,
        plot=False,
    )

    print(
        f"\nREFERENCE: logZ = {result.log_evidence:.3f} "
        f"+/- {result.log_evidence_err:.3f}"
    )
    print(f"REFERENCE: wall time = {time.perf_counter() - t0:.1f} s")

    result.plot_corner(parameters=list(SAMPLED_PARAMETERS))
    return result


# ---------------------------------------------------------------------------
# Cheap training run
# ---------------------------------------------------------------------------


def run_cheap(likelihood, priors, outdir: Path):
    """
    Deliberately under-powered nested-sampling run.

    Its purpose is only to find the posterior region well enough to train the
    importance proposal. Do not interpret its evidence as the final answer.
    """

    import bilby

    t0 = time.perf_counter()

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=100,
        dlogz=5.0,
        sample="rslice",
        slices=3,
        bound="multi",
        injection_parameters=INJECTION,
        outdir=str(outdir / "cheap"),
        label="cheap",
        resume=False,
        clean=True,
        plot=False,
    )

    print(
        f"\nCHEAP: logZ = {result.log_evidence:.3f} +/- {result.log_evidence_err:.3f}"
    )
    print(f"CHEAP: wall time = {time.perf_counter() - t0:.1f} s")

    return result


# ---------------------------------------------------------------------------
# nismo stage
# ---------------------------------------------------------------------------


def build_nismo_model(likelihood, priors):
    """Evaluate the four-dimensional Bilby model in its physical coordinates."""

    names = SAMPLED_PARAMETERS
    fixed = {name: value for name, value in INJECTION.items() if name not in names}

    def parameters(theta):
        return fixed | dict(zip(names, map(float, theta)))

    def log_prior(theta):
        # Only the four continuous priors enter the density. The other
        # parameters are fixed in both the Bilby and nismo analyses.
        return float(
            sum(priors[name].ln_prob(float(value)) for name, value in zip(names, theta))
        )

    def log_likelihood(theta):
        return float(likelihood.log_likelihood(parameters(theta)))

    return Model(names, log_likelihood, log_prior)


def run_nismo(likelihood, priors, cheap_result, outdir: Path):
    """Use the cheap posterior only to construct the nismo importance density."""

    names = tuple(SAMPLED_PARAMETERS)

    # Bilby's saved posterior is already equal-weight.
    training = cheap_result.posterior.loc[:, names].to_numpy()

    importance = MorphImportance.fit(training, parameter_names=names, seed=5678)
    model = build_nismo_model(likelihood, priors)

    t0 = time.perf_counter()

    result = NestedImportanceSampler(
        model=model,
        importance=importance,
        nlive=100,
        seed=5678,
        move_weights={"de": 0.8, "stretch": 0.2},
        de_adapt=True,
    ).run(
        dlogz=0.1,
        max_iterations=20_000,
    )

    elapsed = time.perf_counter() - t0

    result.save(outdir / "nismo")

    print(f"\nnismo: logZ = {result.logz:.3f} +/- {result.logzerr:.3f}")
    print(f"nismo: likelihood calls = {result.n_likelihood_calls}")
    print(f"nismo: wall time = {elapsed:.1f} s")
    print(f"nismo: termination = {result.termination_reason}")

    return result


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------


def plot_comparison(reference, cheap, nismo_result, outdir: Path):
    """Small corner plot comparing reference, cheap, and nismo posteriors."""

    import corner
    import matplotlib.pyplot as plt

    names = list(SAMPLED_PARAMETERS)
    truths = [INJECTION[name] for name in names]

    ref_samples = reference.posterior[names].to_numpy()
    cheap_samples = cheap.posterior[names].to_numpy()

    nis_samples = nismo_result.samples
    nis_weights = nismo_result.posterior_weights

    labels = [
        r"$\mathcal{M}$",
        r"$q$",
        r"$a_1$",
        r"$a_2$",
    ]

    fig = corner.corner(
        ref_samples,
        labels=labels,
        truths=truths,
        color="C0",
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.5, 0.9),
        hist_kwargs=dict(density=True),
    )

    corner.corner(
        cheap_samples,
        fig=fig,
        color="C1",
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.5, 0.9),
        hist_kwargs=dict(density=True),
    )

    corner.corner(
        nis_samples,
        weights=nis_weights,
        fig=fig,
        color="C2",
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.5, 0.9),
        hist_kwargs=dict(density=True),
    )

    fig.suptitle(
        "BBH injection: reference Dynesty vs cheap Dynesty vs nismo",
        y=1.02,
    )

    fig.savefig(outdir / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outdir_lvk_nis_demo"),
    )
    parser.add_argument(
        "--mode",
        choices=("all", "reference", "nis"),
        default="all",
        help="run both branches, only the Dynesty reference, or only cheap+nismo",
    )
    parser.add_argument(
        "--reference-profile",
        choices=("fast", "prod"),
        default="fast",
        help=(
            "Dynesty settings for the reference branch: 'fast' is for laptop/demo "
            "iteration; 'prod' is the expensive high-accuracy benchmark"
        ),
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    # Rebuild the same deterministic problem for both branches.
    likelihood, priors = make_problem(seed=1234)

    reference = None
    cheap = None
    nismo_result = None

    if args.mode in ("all", "reference"):
        reference = run_reference(
            likelihood=likelihood,
            priors=priors,
            outdir=args.outdir,
            profile=args.reference_profile,
        )

    if args.mode in ("all", "nis"):
        cheap = run_cheap(
            likelihood=likelihood,
            priors=priors,
            outdir=args.outdir,
        )

        nismo_result = run_nismo(
            likelihood=likelihood,
            priors=priors,
            cheap_result=cheap,
            outdir=args.outdir,
        )

    if args.mode == "all":
        plot_comparison(
            reference=reference,
            cheap=cheap,
            nismo_result=nismo_result,
            outdir=args.outdir,
        )

        print("\nEvidence comparison")
        print("-------------------")
        print(
            f"reference : {reference.log_evidence:8.3f} "
            f"+/- {reference.log_evidence_err:.3f}"
        )
        print(f"cheap     : {cheap.log_evidence:8.3f} +/- {cheap.log_evidence_err:.3f}")
        print(f"nismo  : {nismo_result.logz:8.3f} +/- {nismo_result.logzerr:.3f}")


if __name__ == "__main__":
    main()
