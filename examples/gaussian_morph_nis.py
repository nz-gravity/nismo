"""Complete beta=1 Morph-NIS on an unbounded analytic Gaussian model."""

import argparse
import json
from pathlib import Path

import numpy as np

from nismo import GaussianProposal, Model, MorphImportance, NestedImportanceSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("out/gaussian_morph_nis")
    )
    parser.add_argument("--nlive", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    posterior = GaussianProposal([0.8], [[0.8]])
    exact_logz = -0.5 * (np.log(2 * np.pi * 5) + 0.2)
    # Training, fit validation, and NIS use separate RNGs and distinct rows.
    training = posterior.sample(500, np.random.default_rng(101))
    importance = MorphImportance.fit(training, parameter_names=("x",), seed=1)
    result = NestedImportanceSampler(
        model=Model(("x",), likelihood.log_prob, prior.log_prob),
        importance=importance,
        nlive=args.nlive,
        seed=args.seed,
    ).run(dlogz=0.1, max_iterations=2000)
    result.save(args.output_dir)
    comparison = {
        "exact_logz": float(exact_logz),
        "estimated_logz": result.logz,
        "logzerr": result.logzerr,
        "logz_difference": result.logz - float(exact_logz),
        "exact_posterior_mean": 0.8,
        "estimated_posterior_mean": float(
            result.posterior_weights @ result.samples[:, 0]
        ),
        "termination_reason": result.termination_reason,
        "niter": result.niter,
        "observed_support_leaks": result.importance_diagnostics["n_support_leaks"],
    }
    text = json.dumps(comparison, indent=2)
    (args.output_dir / "comparison.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
