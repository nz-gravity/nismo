"""Estimate NANOGrav single-pulsar evidence with the MorphZ bridge sampler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_single_pulsar_noise import (
    NOISE_MODELS,
    audit_chain,
    build_model,
    default_nanograv_dir,
    discover_chains,
    load_training,
    pulsar_file,
)

from nismo import MorphImportance


def fit_bridge_proposal(samples, names, *, n_training, n_proposals, seed):
    """Fit in the first half of the retained chain and hold out the second half."""
    split = len(samples) // 2
    if split < n_training:
        raise ValueError(
            f"Only {split} rows available for fitting {n_training} samples."
        )
    rng = np.random.default_rng(seed)
    training_indices = np.sort(rng.choice(split, size=n_training, replace=False))
    q = MorphImportance.fit(
        samples[training_indices], parameter_names=names, seed=seed, thin=1
    )
    return q, q.sample(n_proposals, rng), split


def estimate(model, samples, log_posterior, *, n_training, n_proposals, seed):
    from morphZ import bridge_sampling_ln

    q, proposals, split = fit_bridge_proposal(
        samples,
        model.parameter_names,
        n_training=n_training,
        n_proposals=n_proposals,
        seed=seed,
    )
    print(
        f"Evaluating {n_proposals} MorphZ draws using {n_training} training rows.",
        flush=True,
    )
    log_target = {}
    likelihood_calls = 0
    for index, theta in enumerate(proposals, start=1):
        prior = float(model.log_prior(theta))
        if np.isnan(prior) or np.isposinf(prior):
            raise ValueError(f"Invalid log prior for proposal {index}.")
        if np.isneginf(prior):
            value = -np.inf
        else:
            likelihood_calls += 1
            value = prior + float(model.log_likelihood(theta))
            if np.isnan(value) or np.isposinf(value):
                raise ValueError(f"Invalid log target for proposal {index}.")
        # MorphZ 0.4.4 drops nonfinite rows. Keep zero-mass draws in its denominator.
        log_target[theta.tobytes()] = -1e300 if np.isneginf(value) else value
        if index % 50 == 0 or index == n_proposals:
            print(
                f"Processed {index}/{n_proposals} draws ({likelihood_calls} likelihood calls).",
                flush=True,
            )
    if max(log_target.values()) == -1e300:
        raise ValueError("All proposal draws have zero target density.")

    # Center the target so MorphZ's convergence test operates near zero.
    offset = float(np.median(log_posterior[split:]))
    log_z, rmse = bridge_sampling_ln(
        lambda theta: log_target[theta.tobytes()] - offset,
        lambda theta_t: q.log_prob(theta_t.T),
        samples[split:],
        log_posterior[split:] - offset,
        proposals,
        tol=1e-8,
        max_iter=1000,
        show_progress=False,
    )
    if not np.isfinite(log_z) or not np.isfinite(rmse):
        raise ValueError(
            "MorphZ returned a nonfinite evidence estimate or uncertainty."
        )
    return {
        "logz": float(log_z + offset),
        "bridge_rmse": float(rmse),
        "training_samples": n_training,
        "held_out_samples": len(samples) - split,
        "proposal_draws": n_proposals,
        "proposal_likelihood_calls": likelihood_calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--nanograv-dir", type=Path, default=default_nanograv_dir())
    parser.add_argument("--burn-in", type=int, default=10_000)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--training-samples", type=int, default=500)
    parser.add_argument("--proposal-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260805)
    args = parser.parse_args()
    noise_model = args.case.partition("_")[2]
    if noise_model not in NOISE_MODELS:
        parser.error(f"Unsupported noise model for case {args.case!r}.")
    if (
        min(args.seed, args.burn_in) < 0
        or args.thin < 1
        or args.training_samples < 3
        or args.proposal_samples < 2
    ):
        parser.error(
            "Use a nonnegative seed and burn-in, positive thinning, at least three training rows and two proposals."
        )
    try:
        data = args.nanograv_dir.expanduser().resolve()
        chains = discover_chains(data)
        if args.case not in chains:
            raise ValueError(f"No saved chain found for {args.case!r}.")
        model = build_model(pulsar_file(data, args.case), noise_model)
        samples, log_posterior, log_likelihood = load_training(
            chains[args.case],
            model.parameter_names,
            burn_in=args.burn_in,
            thin=args.thin,
            limit=0,
        )
        audit = audit_chain(model, samples, log_posterior, log_likelihood)
        print(
            f"{args.case}: {model.ndim} dimensions. Audited {audit['points']} chain rows.",
            flush=True,
        )
        result = estimate(
            model,
            samples,
            log_posterior,
            n_training=args.training_samples,
            n_proposals=args.proposal_samples,
            seed=args.seed,
        )
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"case": args.case, "dimension": model.ndim, **result}, indent=2))


if __name__ == "__main__":
    main()
