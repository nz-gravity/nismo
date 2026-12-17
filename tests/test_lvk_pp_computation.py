"""Checks for the stored-Dynesty LVK comparison without a waveform run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "examples" / "lvk" / "nismo_computation.py"
)
SPEC = importlib.util.spec_from_file_location("lvk_pp_computation", SCRIPT)
pp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pp)


class Column:
    def __init__(self, values):
        self.values = values

    def to_numpy(self, dtype=float):
        return np.asarray(self.values, dtype=dtype)


class Posterior:
    def __init__(self, **columns):
        self.columns = columns

    def __contains__(self, key):
        return key in self.columns

    def __getitem__(self, key):
        if isinstance(key, list):
            return Column(np.column_stack([self.columns[name] for name in key]))
        return Column(self.columns[key])


def test_training_order_paths_and_fixed_values(tmp_path):
    posterior = Posterior(y=[2, 3, 4], x=[5, 6, 7])
    result = SimpleNamespace(search_parameter_keys=["x", "y"], posterior=posterior)

    assert pp.posterior_parameter_names(result) == ("x", "y")
    np.testing.assert_array_equal(
        pp.training_samples(result, ("x", "y")),
        [[5, 2], [6, 3], [7, 4]],
    )
    assert pp.dynesty_result_path(tmp_path, 48, 2_000) == (
        tmp_path / "seed_48" / "dynesty_result.json"
    )
    assert pp.dynesty_result_path(tmp_path, 48, 100) == (
        tmp_path / "seed_48" / "dynesty_nlive100" / "dynesty_nlive100_result.json"
    )

    class Fixed(dict):
        fixed_keys = ("distance", "phase")

    fixed = Fixed(distance=SimpleNamespace(peak=100), phase=1.5)
    assert pp.fixed_parameter_values(fixed) == {"distance": 100.0, "phase": 1.5}


def test_posterior_audit_allows_only_constant_likelihood_offset():
    samples = np.array([[1.0], [2.0], [3.0]])
    model = SimpleNamespace(
        log_prior=lambda row: -row[0],
        log_likelihood=lambda row: 10 * row[0] + 100,
    )
    posterior = Posterior(
        log_prior=[-1, -2, -3],
        log_likelihood=[10, 20, 30],
    )
    result = SimpleNamespace(posterior=posterior)

    audit = pp.audit_posterior_contract(
        model=model, result=result, samples=samples, n_points=3
    )
    assert audit == {
        "n_points": 3,
        "max_abs_log_prior_difference": 0.0,
        "log_likelihood_offset": 100.0,
        "max_abs_log_likelihood_residual": 0.0,
    }


def test_nismo_stage_uses_lvk_injection_move_settings(monkeypatch):
    seen = {}
    model = SimpleNamespace(parameter_names=("x", "y"))
    samples = np.ones((4, 2))

    def fit(data, *, parameter_names, seed):
        np.testing.assert_array_equal(data, samples)
        assert parameter_names == ("x", "y")
        assert seed == 17
        return "importance"

    class Sampler:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def run(self, **kwargs):
            seen["run"] = kwargs
            return "result"

    monkeypatch.setattr(pp.MorphImportance, "fit", fit)
    monkeypatch.setattr(pp, "NestedImportanceSampler", Sampler)

    result, importance = pp.run_nismo(
        model=model,
        samples=samples,
        nlive=100,
        dlogz=0.1,
        seed=17,
        max_iterations=10_000,
        print_progress=False,
    )

    assert (result, importance) == ("result", "importance")
    assert seen["model"] is model
    assert seen["importance"] == "importance"
    assert seen["nlive"] == 100
    assert seen["seed"] == 17
    assert seen["move_weights"] == {"de": 0.8, "stretch": 0.2}
    assert seen["de_adapt"] is True
    assert seen["run"] == {
        "dlogz": 0.1,
        "max_iterations": 10_000,
        "print_progress": False,
    }


def test_missing_inputs_are_reported_before_loading_bilby(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"injections\.csv"):
        pp.main(["48", "--analysis-dir", str(tmp_path)])
