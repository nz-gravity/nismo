"""A fixed Morph density over the model's parameter coordinates."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from importlib.metadata import version
from sys import version_info
from typing import Optional, Union

import numpy as np

from .proposal import Proposal
from .quadrature import _positive_integer


class ImportanceValidationError(ValueError):
    """Sampling and density evaluation did not satisfy the importance contract."""


class SupportMismatchError(ImportanceValidationError):
    """An unconditioned importance draw is outside the model domain."""


def logq_summary(values: np.ndarray) -> dict[str, float]:
    return {
        name: float(function(values))
        for name, function in (
            ("min", np.min),
            ("median", np.median),
            ("mean", np.mean),
            ("max", np.max),
            ("std", np.std),
        )
    }


def draw_importance(
    importance: Proposal, n: int, rng: np.random.Generator
) -> np.ndarray:
    """One unconditioned draw, with no retries, clipping, or support rejection."""
    samples = np.asarray(importance.sample(n, rng), dtype=float)
    if samples.shape != (n, importance.ndim) or not np.all(np.isfinite(samples)):
        raise ImportanceValidationError(
            f"importance.sample must return finite shape ({n}, {importance.ndim})"
        )
    return samples


def validate_importance(
    importance: Proposal,
    rng: np.random.Generator,
    *,
    n: int = 64,
) -> tuple[np.ndarray, dict]:
    """Check coordinates, finite densities, batch/scalar agreement, and RNG control.

    These are contract checks, not a proof of normalization or tail coverage.
    The density implementation must establish normalization independently.
    """
    _positive_integer(n, "n_validation_samples")
    replay_rng = deepcopy(rng)
    samples = draw_importance(importance, n, rng)
    replay = draw_importance(importance, n, replay_rng)
    if not np.array_equal(samples, replay):
        raise ImportanceValidationError(
            "importance sampling is not reproducible with RNG"
        )
    batch = np.asarray(importance.log_prob(samples), dtype=float)
    scalar = [np.asarray(importance.log_prob(row), dtype=float) for row in samples]
    if (
        batch.shape != (n,)
        or not np.all(np.isfinite(batch))
        or any(value.shape != () or not np.isfinite(value) for value in scalar)
    ):
        raise ImportanceValidationError(
            "log_prob must return finite scalar/batch densities"
        )
    if not np.allclose(batch, scalar, rtol=1e-12, atol=1e-12):
        raise ImportanceValidationError("batch/scalar log_prob coordinate mismatch")
    return samples, {
        "n_validation_samples": n,
        "log_q_morph": logq_summary(batch),
        "rng_reproducible": True,
        "batch_scalar_agree": True,
    }


class MorphImportance:
    """Normalized product of MorphZ Gaussian KDE blocks in model coordinates.

    Fit once via :meth:`fit` in the original model coordinates. No coordinate
    map or density Jacobian is applied. Draws outside bounded priors are
    assigned zero target density by the sampler. ``in_domain`` is an optional
    predicate for explicit domain inspection; it never truncates or renormalizes q.
    """

    def __init__(self, backend, parameter_names, metadata, in_domain):
        self._backend = backend
        self.parameter_names = tuple(parameter_names)
        self._metadata = deepcopy(metadata)
        self._in_domain = in_domain
        self._diagnostics: dict = {}
        self._scalar_factors = self._cache_scalar_factors(backend)

    @staticmethod
    def _cache_scalar_factors(backend):
        """Stack equal-shaped fixed KDEs to avoid a SciPy call per scalar block.

        Use the fitted datasets, weights and Cholesky factors themselves; this
        evaluates the same normalized mixture as Morph, without fitting or
        approximating another density. Batch evaluation uses the fitted backend.
        """
        blocks = [(entry["indices"], entry["kde"]) for entry in backend.group_kdes]
        blocks.extend(
            ([info["index"]], info["kde"]) for info in backend.single_kdes.values()
        )
        buckets: dict[tuple, list] = {}
        for indices, kde in blocks:
            buckets.setdefault(kde.dataset.shape, []).append((indices, kde))
        factors = []
        for blocks in buckets.values():
            indices = np.array([indices for indices, kde in blocks])
            data = np.stack([kde.dataset.T for indices, kde in blocks])
            inverse_cholesky = np.stack(
                [np.linalg.inv(kde.cho_cov) for indices, kde in blocks]
            )
            with np.errstate(divide="ignore"):
                log_weights = np.stack([np.log(kde.weights) for indices, kde in blocks])
            normalizers = np.array(
                [
                    np.log(np.diag(kde.cho_cov)).sum() + kde.d / 2 * np.log(2 * np.pi)
                    for indices, kde in blocks
                ]
            )
            block = (indices, data, inverse_cholesky, log_weights, normalizers)
            for array in block:
                array.setflags(write=False)
            factors.append(block)
        return tuple(factors)

    def _scalar_log_prob(self, theta):
        total = 0.0
        for (
            indices,
            data,
            inverse_cholesky,
            log_weights,
            normalizers,
        ) in self._scalar_factors:
            difference = theta[indices][:, None, :] - data
            whitened = np.einsum("gij,gnj->gni", inverse_cholesky, difference)
            terms = -0.5 * np.sum(whitened**2, axis=2) + log_weights
            peak = terms.max(axis=1)
            log_mixture = peak + np.log(np.exp(terms - peak[:, None]).sum(axis=1))
            total += float(np.sum(log_mixture - normalizers))
        return np.asarray(total)

    @property
    def ndim(self) -> int:
        return len(self.parameter_names)

    @property
    def metadata(self) -> dict:
        return deepcopy(self._metadata)

    @property
    def diagnostics(self) -> dict:
        return deepcopy(self._diagnostics)

    @classmethod
    def fit(
        cls,
        samples: np.ndarray,
        *,
        parameter_names: Sequence[str],
        seed: int = 0,
        bandwidth_scale: float = 1.0,
        bw: Optional[Union[float, np.ndarray]] = None,
        thin: Optional[int] = None,
        in_domain: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> "MorphImportance":
        """Fit second-order groups without shuffling parameter columns.

        Python 3.9 uses the bundled SciPy implementation of MorphZ's pairwise
        proposal. Column shuffling is disabled to preserve posterior
        correlations. Fit/validation randomness uses ``seed``;
        NIS initialization uses a separate, user-supplied sampling RNG.
        ``bandwidth_scale`` multiplies each fitted KDE's Silverman factor.
        ``bw`` sets a fixed KDE factor: a scalar for every block, or one value
        per parameter in ``parameter_names`` order. MorphZ uses the geometric
        mean of a group's values. It cannot be combined with a nondefault
        ``bandwidth_scale``.
        ``thin=None`` selects evenly spaced rows with a dimension-dependent cap:
        1000 at ndim <= 15, decreasing linearly to 300 at ndim >= 100.
        An integer ``thin`` selects every ``thin``-th row, without the cap.
        """
        names = tuple(parameter_names)
        if (
            not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("parameter_names must contain unique nonempty strings")
        data = np.array(samples, dtype=float, copy=True)
        if (
            data.ndim != 2
            or data.shape[1] != len(names)
            or len(data) < 3
            or not np.all(np.isfinite(data))
        ):
            raise ValueError("training samples must be finite (n_samples >= 3, ndim)")
        if thin is not None and (
            isinstance(thin, (bool, np.bool_))
            or not isinstance(thin, (int, np.integer))
            or thin < 1
        ):
            raise ValueError("thin must be a positive integer or None")
        n_input_samples = len(data)
        training_sample_cap = None
        if thin is None:
            training_sample_cap = int(  # noqa: RUF046 - store a built-in int for JSON metadata
                round(np.interp(len(names), [15, 100], [1000, 300]))
            )
            if len(data) > training_sample_cap:
                data = data[
                    np.linspace(0, len(data) - 1, training_sample_cap, dtype=int)
                ]
        else:
            data = data[:: int(thin)]
        if len(data) < 3:
            raise ValueError("thin leaves fewer than 3 training samples")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or not 0 <= seed < 2**32
        ):
            raise ValueError("fit seed must be an integer in [0, 2**32)")
        if in_domain is not None and not callable(in_domain):
            raise TypeError("in_domain must be callable")
        if (
            isinstance(bandwidth_scale, bool)
            or not isinstance(bandwidth_scale, (int, float, np.integer, np.floating))
            or not np.isfinite(bandwidth_scale)
            or bandwidth_scale <= 0
        ):
            raise ValueError("bandwidth_scale must be finite and positive")
        fixed_bw = None
        if bw is not None:
            if bandwidth_scale != 1.0:
                raise ValueError("bw and bandwidth_scale cannot be combined")
            try:
                values = np.asarray(bw)
                valid_shape = values.ndim == 0 or values.shape == (len(names),)
                if not valid_shape or values.dtype.kind not in "iuf":
                    raise ValueError
                values = values.astype(float)
                if not np.all(np.isfinite(values)) or np.any(values <= 0):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "bw must be a finite positive scalar or a 1D array "
                    "with one value per parameter"
                ) from exc
            fixed_bw = (
                float(values)
                if values.ndim == 0
                else {name: float(value) for name, value in zip(names, values)}
            )
        configuration = {
            "class": "Morph_Group",
            "n_order": 2,
            "kde_bw": "silverman" if fixed_bw is None else fixed_bw,
            "top_k_greedy": 1,
            "shuffle_samples": False,
            "verbose": False,
            "random_state": int(seed),
            "param_tc": None,
        }
        use_scipy = version_info < (3, 10)
        try:
            if use_scipy:
                from ._scipy_morph import SciPyMorphGroup
            else:
                from morphZ import Morph_Group
        except ImportError as exc:
            raise ImportError(
                'Morph fitting requires: pip install "nismo[morph]"'
            ) from exc
        if use_scipy:
            backend = SciPyMorphGroup(data, names, configuration["kde_bw"], int(seed))
            morph_version = None
            configuration["class"] = "SciPyMorphGroup"
            backend_name = "SciPy KDE (Python 3.9)"
        else:
            morph_version = version("morphZ")
            if morph_version != "0.4.4":
                raise ImportError(
                    "This adapter requires the verified MorphZ 0.4.4 interface"
                )
            kwargs = {
                key: value for key, value in configuration.items() if key != "class"
            }
            backend = Morph_Group(data, param_names=list(names), **kwargs)
            backend_name = "MorphZ"
        # Widen the fitted kernels without changing the selected groups or
        # spreading the posterior training data. Both sampling and logpdf use
        # these same scipy KDE objects, so q remains normalized.
        if fixed_bw is None and bandwidth_scale != 1.0:
            kdes = [entry["kde"] for entry in backend.group_kdes]
            kdes.extend(info["kde"] for info in backend.single_kdes.values())
            for kde in kdes:
                kde.set_bandwidth(bw_method=kde.factor * bandwidth_scale)
        covered = [index for entry in backend.group_kdes for index in entry["indices"]]
        covered.extend(info["index"] for info in backend.single_kdes.values())
        if sorted(covered) != list(range(len(names))):
            raise ImportanceValidationError(
                "Morph factors must partition the coordinates for q to be normalized"
            )
        importance = cls(
            backend,
            names,
            {
                "importance_type": "Morph",
                "beta": 1.0,
                "morph_version": morph_version,
                "ndim": len(names),
                "parameter_names": list(names),
                "n_training_samples": len(data),
                "n_input_samples": n_input_samples,
                "thin": None if thin is None else int(thin),
                "training_sample_cap": training_sample_cap,
                "morph_configuration": configuration,
                "coordinate_system": "model (identity)",
                "support": "R^ndim (untruncated Gaussian KDEs)",
                "fit_seed": int(seed),
                "bandwidth_scale": float(bandwidth_scale),
                "bw": None
                if fixed_bw is None
                else (
                    fixed_bw
                    if isinstance(fixed_bw, float)
                    else [fixed_bw[name] for name in names]
                ),
                "density_evaluation": f"cached exact KDE factors (scalar); {backend_name} (batch)",
                "selected_groups": [list(group["names"]) for group in backend.groups],
                "single_parameters": list(backend.singles),
            },
            in_domain,
        )
        _, diagnostics = validate_importance(importance, np.random.default_rng(seed))
        training_logq = importance.log_prob(data)
        if not np.all(np.isfinite(training_logq)):
            raise ImportanceValidationError("nonfinite training log_q")
        diagnostics.update(
            n_training_samples=len(data),
            n_input_samples=n_input_samples,
            log_q_training=logq_summary(training_logq),
            n_support_leaks=0,
        )
        importance._diagnostics = diagnostics
        return importance

    def in_domain(self, theta: np.ndarray) -> np.ndarray:
        """Return domain membership without changing the importance distribution."""
        theta = self._coordinates(theta)
        rows = np.atleast_2d(theta)
        valid = np.array(
            [
                True if self._in_domain is None else bool(self._in_domain(row))
                for row in rows
            ]
        )
        return valid[0] if theta.ndim == 1 else valid

    def check_domain(self, theta: np.ndarray) -> None:
        valid = self.in_domain(theta)
        if not np.all(valid):
            raise SupportMismatchError(
                f"Morph support mismatch: {np.count_nonzero(~valid)} points outside "
                "the model domain. q is untruncated; rejecting/redrawing would "
                "change its normalization. Use compatible coordinates/support."
            )

    def _coordinates(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if (
            theta.ndim not in (1, 2)
            or theta.shape[-1] != self.ndim
            or not np.all(np.isfinite(theta))
        ):
            raise ValueError("theta must be finite (ndim,) or (n, ndim)")
        return theta

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        if n == 0:
            return np.empty((0, self.ndim))
        # This API accepts an integer seed and restores NumPy's global RNG.
        # It samples exactly the same Gaussian KDE factors used by logpdf.
        samples = np.asarray(
            self._backend.resample(
                int(n),
                random_state=int(rng.integers(0, 2**32, dtype=np.uint64)),
            ),
            dtype=float,
        )
        if samples.shape != (n, self.ndim) or not np.all(np.isfinite(samples)):
            raise ImportanceValidationError(
                "Morph returned invalid sample shape/values"
            )
        return samples

    def log_prob(self, theta: np.ndarray) -> np.ndarray:
        theta = self._coordinates(theta)
        if theta.ndim == 2 and len(theta) == 0:
            return np.empty(0)
        # Despite its docstring, 0.4.4 logpdf transposes its batch input:
        # supply (ndim, n), while our public interface stays (n, ndim).
        values = (
            self._scalar_log_prob(theta)
            if theta.ndim == 1
            else np.asarray(self._backend.logpdf(theta.T), dtype=float)
        )
        if values.shape != theta.shape[:-1] or not np.all(np.isfinite(values)):
            raise ImportanceValidationError(
                "Morph logpdf returned invalid shape/density"
            )
        return values
