"""Validate frozen-bank DE moves from 5D through 30D and plot diagnostics.

Run from the repository root:

    .venv/Scripts/python examples/de_multidimensional_reference.py

The target in every dimension is an anisotropic AR(1)-correlated Gaussian.
Independent exact draws are compared with endpoints of independent DE walks.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nismo import Evaluator, Model, draw_constrained_de

DEFAULT_DIMENSIONS = (5, 10, 15, 20, 25, 30)


class AR1GaussianProposal:
    """An anisotropic Gaussian with O(ndim) sampling and density evaluation."""

    def __init__(self, ndim: int, rho: float = 0.7):
        self.ndim = ndim
        self.rho = rho
        self.mean = np.linspace(-1.0, 1.0, ndim)
        self.scale = np.geomspace(0.4, 2.5, ndim)
        self._innovation_scale = np.sqrt(1 - rho**2)
        self._log_normalizer = (
            -0.5 * ndim * np.log(2 * np.pi)
            - 0.5 * (ndim - 1) * np.log(1 - rho**2)
            - np.log(self.scale).sum()
        )

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        innovations = rng.standard_normal((n, self.ndim))
        standardized = np.empty_like(innovations)
        standardized[:, 0] = innovations[:, 0]
        for index in range(1, self.ndim):
            standardized[:, index] = (
                self.rho * standardized[:, index - 1]
                + self._innovation_scale * innovations[:, index]
            )
        return self.mean + self.scale * standardized

    def whiten(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        standardized = (theta - self.mean) / self.scale
        innovations = np.array(standardized, copy=True)
        innovations[..., 1:] = (
            standardized[..., 1:] - self.rho * standardized[..., :-1]
        ) / self._innovation_scale
        return innovations

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        innovations = self.whiten(theta)
        return np.asarray(self._log_normalizer - 0.5 * np.sum(innovations**2, axis=-1))


def _ks_distance(first: np.ndarray, second: np.ndarray) -> float:
    first = np.sort(first)
    second = np.sort(second)
    locations = np.unique(np.concatenate((first, second)))
    first_cdf = np.searchsorted(first, locations, side="right") / len(first)
    second_cdf = np.searchsorted(second, locations, side="right") / len(second)
    return float(np.max(np.abs(first_cdf - second_cdf)))


def _directions(ndim: int, rng: np.random.Generator) -> np.ndarray:
    fixed = np.zeros((4, ndim))
    fixed[0, 0] = 1
    fixed[1, -1] = 1
    fixed[2] = 1
    fixed[3, ::2] = 1
    fixed[3, 1::2] = -1
    random = rng.standard_normal((4, ndim))
    directions = np.concatenate((fixed, random))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def validate_dimension(
    ndim: int,
    *,
    n_endpoints: int,
    n_reference: int,
    seed: int,
) -> tuple[dict[str, float | int], dict[str, np.ndarray]]:
    proposal = AR1GaussianProposal(ndim)
    model = Model(
        tuple(f"x{index}" for index in range(ndim)),
        log_likelihood=lambda theta: 0.0,
        log_prior=lambda theta: float(proposal.log_prob(theta)),
    )
    evaluate = Evaluator(model, proposal)
    bank_rng, reference_rng, chain_rng, direction_rng = [
        np.random.default_rng(child)
        for child in np.random.SeedSequence([seed, ndim]).spawn(4)
    ]
    bank = proposal.sample(max(128, 4 * ndim), bank_rng)
    live = [evaluate(bank[0]), *[evaluate(row) for row in bank]]
    replacements = [
        draw_constrained_de(
            live=live,
            worst=0,
            threshold=-np.inf,
            evaluate=evaluate,
            rng=chain_rng,
        )
        for _ in range(n_endpoints)
    ]
    endpoints = np.array([replacement.point.theta for replacement in replacements])
    reference = proposal.sample(n_reference, reference_rng)
    endpoint_white = proposal.whiten(endpoints)
    reference_white = proposal.whiten(reference)
    directions = _directions(ndim, direction_rng)
    endpoint_projections = endpoint_white @ directions.T
    reference_projections = reference_white @ directions.T
    projection_ks = np.array(
        [
            _ks_distance(
                endpoint_projections[:, index], reference_projections[:, index]
            )
            for index in range(len(directions))
        ]
    )
    endpoint_radius = np.sum(endpoint_white**2, axis=1)
    reference_radius = np.sum(reference_white**2, axis=1)
    alpha = 1e-6
    dkw_bound = np.sqrt(np.log(2 / alpha) / (2 * n_endpoints)) + np.sqrt(
        np.log(2 / alpha) / (2 * n_reference)
    )
    proposed = sum(replacement.n_proposed for replacement in replacements)
    accepted = sum(replacement.n_mh_accepted for replacement in replacements)
    moved = np.count_nonzero(
        [
            replacement.standardized_squared_displacement > 0
            for replacement in replacements
        ]
    )
    metrics: dict[str, float | int] = {
        "ndim": ndim,
        "n_endpoints": n_endpoints,
        "n_reference": n_reference,
        "attempts_per_walk": replacements[0].n_proposed,
        "acceptance_fraction": accepted / proposed,
        "movement_fraction": moved / n_endpoints,
        "median_standardized_squared_displacement": float(
            np.median(
                [
                    replacement.standardized_squared_displacement
                    for replacement in replacements
                ]
            )
        ),
        "max_projection_ks": float(projection_ks.max()),
        "radial_ks": _ks_distance(endpoint_radius, reference_radius),
        "dkw_bound": float(dkw_bound),
        "mean_whitened_variance": float(np.var(endpoint_white, axis=0).mean()),
        "max_abs_whitened_mean": float(np.max(np.abs(endpoint_white.mean(axis=0)))),
    }
    draws = {
        "endpoint_projection": endpoint_projections[:, 0],
        "reference_projection": reference_projections[:, 0],
        "endpoint_radius": endpoint_radius,
        "reference_radius": reference_radius,
    }
    return metrics, draws


def run_validation(
    dimensions=DEFAULT_DIMENSIONS,
    *,
    n_endpoints: int = 100,
    n_reference: int = 5000,
    seed: int = 90421,
):
    metrics = []
    draws = {}
    for ndim in dimensions:
        row, dimension_draws = validate_dimension(
            ndim,
            n_endpoints=n_endpoints,
            n_reference=n_reference,
            seed=seed,
        )
        metrics.append(row)
        draws[ndim] = dimension_draws
        print(
            f"{ndim:2d}D: acceptance={row['acceptance_fraction']:.3f}, "
            f"projection KS={row['max_projection_ks']:.3f}, "
            f"radial KS={row['radial_ks']:.3f}",
            flush=True,
        )
    return metrics, draws


def save_outputs(metrics, draws, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    dimensions = np.array([row["ndim"] for row in metrics])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    axes[0, 0].plot(
        dimensions,
        [row["max_projection_ks"] for row in metrics],
        "o-",
        label="Max projected KS",
    )
    axes[0, 0].plot(
        dimensions, [row["radial_ks"] for row in metrics], "s-", label="Radial KS"
    )
    axes[0, 0].plot(
        dimensions, [row["dkw_bound"] for row in metrics], "k--", label="DKW limit"
    )
    axes[0, 0].set_ylabel("Empirical CDF distance")
    axes[0, 0].legend()
    axes[0, 1].plot(dimensions, [row["acceptance_fraction"] for row in metrics], "o-")
    axes[0, 1].set_ylabel("MH acceptance fraction")
    axes[1, 0].plot(
        dimensions, [row["mean_whitened_variance"] for row in metrics], "o-"
    )
    axes[1, 0].axhline(1, color="black", linestyle="--")
    axes[1, 0].set_ylabel("Mean whitened variance")
    axes[1, 1].plot(
        dimensions,
        [row["median_standardized_squared_displacement"] for row in metrics],
        "o-",
    )
    axes[1, 1].set_ylabel("Median standardized displacement²")
    for axis in axes.flat:
        axis.set_xlabel("Dimension")
        axis.grid(alpha=0.25)
    fig.suptitle("Multidimensional frozen-bank DE validation")
    fig.savefig(output_dir / "summary.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(
        2, len(dimensions), figsize=(3 * len(dimensions), 6), constrained_layout=True
    )
    for column, ndim in enumerate(dimensions):
        values = draws[int(ndim)]
        axes[0, column].hist(
            values["reference_projection"],
            bins=35,
            density=True,
            histtype="step",
            color="black",
            label="Exact",
        )
        axes[0, column].hist(
            values["endpoint_projection"], bins=20, density=True, alpha=0.55, label="DE"
        )
        axes[0, column].set_title(f"{ndim}D projection")
        axes[1, column].hist(
            values["reference_radius"],
            bins=35,
            density=True,
            histtype="step",
            color="black",
        )
        axes[1, column].hist(
            values["endpoint_radius"], bins=20, density=True, alpha=0.55
        )
        axes[1, column].set_title(f"{ndim}D radius²")
        for axis in axes[:, column]:
            axis.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("DE endpoints against exact correlated-Gaussian draws")
    fig.savefig(output_dir / "distribution_checks.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoints", type=int, default=100)
    parser.add_argument("--reference", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=90421)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/reference/de_multidimensional"),
    )
    args = parser.parse_args()
    metrics, draws = run_validation(
        n_endpoints=args.endpoints,
        n_reference=args.reference,
        seed=args.seed,
    )
    save_outputs(metrics, draws, args.output)


if __name__ == "__main__":
    main()
