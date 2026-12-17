"""Validate the unchanged physical model used by the Morph benchmark."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

examples = Path(__file__).resolve().parents[1] / "examples"
spec = importlib.util.spec_from_file_location(
    "shell_morph_benchmark", examples / "benchmark_shell_morph_nis.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(examples))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.remove(str(examples))


def test_original_shell_prior_and_likelihood():
    shell = benchmark.TwinGaussianShell(ndim=30)
    x = np.zeros(30)
    x[0] = 5.5
    assert shell.log_prior(x) == pytest.approx(-30 * np.log(12))
    expected = -np.log(0.1 * np.sqrt(2 * np.pi))
    assert shell.log_likelihood(x) == pytest.approx(expected)
    x[0] = 6.01
    assert shell.log_prior(x) == -np.inf


def test_driver_failure_is_saved_once_without_evidence_or_retry(monkeypatch, tmp_path):
    calls = []

    class FailingSampler:
        def __init__(self, **kwargs):
            self.evaluate = SimpleNamespace(n_likelihood_calls=3000)

        def run(self, **kwargs):
            calls.append(kwargs)
            raise benchmark.ConstrainedSamplingError("deliberate movement failure")

    monkeypatch.setattr(benchmark, "NestedImportanceSampler", FailingSampler)
    importance = SimpleNamespace(
        ndim=30, parameter_names=tuple(f"x{i}" for i in range(30))
    )
    args = SimpleNamespace(dlogz=0.1, max_iterations=100)
    row = benchmark.run_one(importance, 50, 123, args, tmp_path)
    assert len(calls) == 1
    assert calls[0]["print_progress"] is True
    assert row["status"] == "failed"
    assert row["logz"] is None
    assert row["ncall_direct"] == 3000
    failure = json.loads((tmp_path / "failure.json").read_text())
    assert failure["message"] == "deliberate movement failure"
    assert not (tmp_path / "nismo").exists()


def test_corner_check_saves_plot_samples_and_metrics(tmp_path):
    pytest.importorskip("corner")

    class FixedImportance:
        def sample(self, n, rng):
            return rng.normal(0, 0.2, size=(n, 30))

    rng = np.random.default_rng(91)
    physical_training = rng.normal(0, 0.2, size=(40, 30))
    metrics = benchmark.save_corner_check(
        importance=FixedImportance(),
        physical_training=physical_training,
        nlive=100,
        seed=123,
        n_draws=50,
        output_dir=tmp_path,
    )
    assert metrics["parameter_names"] == ["x0", "x1", "x2", "x3", "x4"]
    assert metrics["n_posterior_samples"] == 40
    assert metrics["n_morph_samples"] == 50
    assert (tmp_path / "corner_check_100.png").stat().st_size > 0
    with np.load(tmp_path / "corner_check_100.npz") as saved:
        assert saved["posterior_samples"].shape == (40, 5)
        assert saved["morph_samples"].shape == (50, 5)
        expected = FixedImportance().sample(50, np.random.default_rng(123))[:, :5]
        np.testing.assert_array_equal(saved["morph_samples"], expected)


def test_support_mismatch_is_saved_without_changing_model(monkeypatch, tmp_path):
    class FailingSampler:
        def __init__(self, **kwargs):
            model = kwargs["model"]
            assert model.parameter_names == tuple(f"x{i}" for i in range(30))
            assert model.log_prior(np.zeros(30)) == pytest.approx(-30 * np.log(12))
            assert model.log_prior(np.full(30, 7.0)) == -np.inf
            shell = benchmark.TwinGaussianShell()
            assert model.log_likelihood(np.zeros(30)) == shell.log_likelihood(
                np.zeros(30)
            )
            self.evaluate = SimpleNamespace(n_likelihood_calls=0)

        def run(self, **kwargs):
            raise benchmark.SupportMismatchError("outside prior")

    monkeypatch.setattr(benchmark, "NestedImportanceSampler", FailingSampler)
    importance = SimpleNamespace(
        ndim=30, parameter_names=tuple(f"x{i}" for i in range(30))
    )
    row = benchmark.run_one(
        importance, 50, 123, SimpleNamespace(dlogz=0.1, max_iterations=100), tmp_path
    )
    assert row["termination_reason"] == "support_mismatch"
    assert row["logz"] is None
    assert json.loads((tmp_path / "failure.json").read_text())["replacement"] is None
