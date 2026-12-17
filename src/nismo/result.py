"""Cached results, reproducible quadrature, and explicit output files."""

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from .diagnostics import RunTrace
from .evaluate import EvaluatedPoint
from .quadrature import QuadratureSummary, finalize_quadrature


def _table(rows: list[dict], columns: list[str]) -> np.ndarray:
    integers = {
        "iteration",
        "start_live_index",
        "n_proposed",
        "n_prior_rejected",
        "n_constraint_passed",
        "n_mh_accepted",
        "likelihood_calls",
    }
    dtype = [(column, "i8" if column in integers else "f8") for column in columns]
    return np.array(
        [tuple(row[column] for column in columns) for row in rows], dtype=dtype
    )


@dataclass(frozen=True)
class NISResult:
    logz: float
    logzerr: float
    information: float
    parameter_names: tuple[str, ...]
    dead_theta: np.ndarray
    dead_log_likelihood: np.ndarray
    dead_log_prior: np.ndarray
    dead_log_q: np.ndarray
    dead_log_importance_ratio: np.ndarray
    dead_log_psi: np.ndarray
    dead_log_x: np.ndarray
    dead_log_delta_x: np.ndarray
    dead_log_weights: np.ndarray
    final_live_theta: np.ndarray
    final_live_log_likelihood: np.ndarray
    final_live_log_prior: np.ndarray
    final_live_log_q: np.ndarray
    final_live_log_importance_ratio: np.ndarray
    final_live_log_psi: np.ndarray
    final_live_log_weights: np.ndarray
    log_posterior_weights: np.ndarray
    trace: RunTrace
    seed: Optional[int] = None
    dlogz: float = 0.1
    n_likelihood_calls: int = 0
    n_prior_calls: int = 0
    n_prior_rejected: int = 0
    runtime_seconds: float = 0.0
    morph_description: str = "not used (first milestone)"
    morph_version: Optional[str] = None
    termination_reason: str = "assembled_from_cached_points"
    importance: dict = field(default_factory=dict)
    importance_diagnostics: dict = field(default_factory=dict)
    de_settings: dict = field(default_factory=dict)
    move_settings: dict = field(default_factory=dict)
    max_iterations: Optional[int] = None

    @property
    def samples(self) -> np.ndarray:
        """Weighted original-posterior samples, dead points then final live points."""
        return np.concatenate((self.dead_theta, self.final_live_theta))

    @property
    def posterior_weights(self) -> np.ndarray:
        return np.exp(self.log_posterior_weights)

    def resample_posterior(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """Draw equal-weight posterior rows with replacement from cached weights."""
        from .quadrature import _positive_integer

        _positive_integer(n, "n")
        indices = np.random.default_rng(seed).choice(
            len(self.log_posterior_weights),
            size=n,
            p=self.posterior_weights,
        )
        return self.samples[indices]

    @property
    def nlive(self) -> int:
        return len(self.final_live_theta)

    @property
    def niter(self) -> int:
        return len(self.dead_theta)

    @property
    def ndim(self) -> int:
        return len(self.parameter_names)

    @classmethod
    def from_points(
        cls,
        *,
        parameter_names: tuple[str, ...],
        dead: Sequence[EvaluatedPoint],
        final_live: Sequence[EvaluatedPoint],
        trace: RunTrace,
        **run_metadata,
    ) -> "NISResult":
        """Assemble a result from cached points and a complete iteration trace.

        run_metadata contains only optional NISResult fields such as seed,
        counters, runtime, and termination_reason. No likelihood is called.
        """
        names = tuple(parameter_names)
        if (
            not names
            or len(set(names)) != len(names)
            or tuple(trace.parameter_names) != names
        ):
            raise ValueError(
                "result and trace must have matching, unique parameter names"
            )
        if len(trace.dead_points) != len(dead) or len(trace.replacements) != len(dead):
            raise ValueError(
                "trace must contain one dead and replacement row per dead point"
            )
        if any(point.theta.shape != (len(names),) for point in [*dead, *final_live]):
            raise ValueError("cached point dimensions do not match parameter_names")
        arrays: dict[str, Any] = {}
        for prefix, points in (("dead", dead), ("final_live", final_live)):
            arrays[f"{prefix}_theta"] = np.array(
                [point.theta for point in points]
            ).reshape((-1, len(names)))
            for name in (
                "log_likelihood",
                "log_prior",
                "log_q",
                "log_importance_ratio",
                "log_psi",
            ):
                arrays[f"{prefix}_{name}"] = np.array(
                    [getattr(point, name) for point in points], dtype=float
                )
        q = finalize_quadrature(arrays["dead_log_psi"], arrays["final_live_log_psi"])
        for name in (
            "dead_log_x",
            "dead_log_delta_x",
            "dead_log_weights",
            "final_live_log_weights",
            "log_posterior_weights",
        ):
            arrays[name] = getattr(q, name)
        return cls(
            logz=q.logz,
            logzerr=q.logzerr,
            information=q.information,
            parameter_names=names,
            trace=trace,
            **arrays,
            **run_metadata,
        )

    def recompute(self) -> QuadratureSummary:
        """Rebuild evidence and posterior weights using only cached log_psi."""
        return finalize_quadrature(self.dead_log_psi, self.final_live_log_psi)

    def summary(self) -> dict:
        names = (
            "logz",
            "logzerr",
            "information",
            "nlive",
            "niter",
            "ndim",
            "parameter_names",
            "seed",
            "dlogz",
            "n_likelihood_calls",
            "n_prior_calls",
            "n_prior_rejected",
            "runtime_seconds",
            "morph_description",
            "morph_version",
            "termination_reason",
            "importance",
            "importance_diagnostics",
            "de_settings",
            "move_settings",
            "max_iterations",
        )
        return {name: getattr(self, name) for name in names}

    def save(self, output_dir: Union[str, Path]) -> None:
        """Save the authoritative NPZ (without pickle), summary, and both CSVs.

        Existing files with these four names are replaced. This is result
        export, not a sampler checkpoint or restart facility.
        """
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        metadata = self.summary()
        summary_json = json.dumps(metadata, indent=2, allow_nan=False)
        arrays = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if isinstance(getattr(self, field.name), np.ndarray)
        }
        np.savez_compressed(
            output / "result.npz",
            **arrays,
            format_version=np.array(2),
            metadata_json=np.array(summary_json),
            dead_points=_table(self.trace.dead_points, self.trace.dead_columns),
            replacements=_table(
                self.trace.replacements, self.trace.replacement_columns
            ),
        )
        (output / "summary.json").write_text(summary_json + "\n", encoding="utf-8")
        for filename, rows, columns in (
            ("dead_points.csv", self.trace.dead_points, self.trace.dead_columns),
            (
                "replacements.csv",
                self.trace.replacements,
                self.trace.replacement_columns,
            ),
        ):
            with (output / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

    @classmethod
    def load(cls, output_dir: Union[str, Path]) -> "NISResult":
        """Read result.npz alone; never unpickle or evaluate user code."""
        with np.load(Path(output_dir) / "result.npz", allow_pickle=False) as saved:
            format_version = saved["format_version"].item()
            if format_version not in (1, 2):
                raise ValueError("unsupported result format version")
            metadata = json.loads(str(saved["metadata_json"].item()))
            names = tuple(metadata.pop("parameter_names"))
            for name in ("nlive", "niter", "ndim"):
                metadata.pop(name)
            trace = RunTrace(names)
            for name in ("dead_points", "replacements"):
                table = saved[name]
                rows = [
                    {column: row[column].item() for column in table.dtype.names}
                    for row in table
                ]
                setattr(trace, name, rows)
            arrays = {
                name: saved[name].copy()
                for name in saved.files
                if name
                not in (
                    "format_version",
                    "metadata_json",
                    "dead_points",
                    "replacements",
                )
            }
        if format_version == 1:
            for prefix in ("dead", "final_live"):
                arrays[f"{prefix}_log_importance_ratio"] = (
                    arrays[f"{prefix}_log_prior"] - arrays[f"{prefix}_log_q"]
                )
            quadrature = finalize_quadrature(
                arrays["dead_log_psi"], arrays["final_live_log_psi"]
            )
            arrays["final_live_log_weights"] = quadrature.final_live_log_weights
            # Old traces cannot reconstruct historical live-density statistics.
            for row in trace.dead_points:
                row.update(
                    log_importance_ratio=row["log_prior"] - row["log_q"],
                    log_x_previous=-(row["iteration"] - 1)
                    / len(arrays["final_live_theta"]),
                    logz_total_estimate=float(
                        np.logaddexp(row["logz_dead"], row["logz_live_estimate"])
                    ),
                )
                for column in trace.dead_columns:
                    row.setdefault(column, np.nan)
        return cls(parameter_names=names, trace=trace, **metadata, **arrays)
