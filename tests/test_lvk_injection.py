"""Check the Bilby-to-nismo bridge without generating a waveform."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "lvk_injection.py"
SPEC = importlib.util.spec_from_file_location("lvk_injection", EXAMPLE)
lvk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lvk)


class Uniform:
    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

    def ln_prob(self, value):
        if self.lower <= value <= self.upper:
            return -np.log(self.upper - self.lower)
        return -np.inf


def test_model_uses_sampled_priors_and_fixed_injection_parameters():
    calls = []

    class Likelihood:
        def log_likelihood(self, parameters):
            calls.append(parameters)
            return parameters["chirp_mass"] + parameters["a_1"]

    priors = {
        "chirp_mass": Uniform(25, 35),
        "mass_ratio": Uniform(0.5, 1),
        "a_1": Uniform(0, 0.8),
        "a_2": Uniform(0, 0.8),
    }
    model = lvk.build_nismo_model(Likelihood(), priors)
    theta = np.array([30.0, 0.8, 0.3, 0.2])

    assert model.parameter_names == lvk.SAMPLED_PARAMETERS
    assert model.log_prior(theta) == pytest.approx(-np.log(10 * 0.5 * 0.8**2))
    assert model.log_likelihood(theta) == pytest.approx(30.3)
    assert calls == [lvk.INJECTION]
    assert model.log_prior(np.array([40.0, 0.8, 0.3, 0.2])) == -np.inf


def test_nis_stage_uses_requested_move_mixture_and_adaptive_de(monkeypatch, tmp_path):
    training = np.arange(40.0).reshape(10, 4)
    saved = []
    seen = {}

    class Posterior:
        @property
        def loc(self):
            return self

        def __getitem__(self, key):
            assert key == (slice(None), lvk.SAMPLED_PARAMETERS)
            return self

        def to_numpy(self):
            return training

    class Result:
        logz = 1.0
        logzerr = 0.1
        n_likelihood_calls = 12
        termination_reason = "dlogz"

        def save(self, path):
            saved.append(path)

    def fit(samples, *, parameter_names, seed):
        np.testing.assert_array_equal(samples, training)
        assert parameter_names == lvk.SAMPLED_PARAMETERS
        assert seed == 5678
        return "importance"

    class Sampler:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def run(self, **kwargs):
            assert kwargs == {"dlogz": 0.1, "max_iterations": 20_000}
            return Result()

    monkeypatch.setattr(lvk.MorphImportance, "fit", fit)
    monkeypatch.setattr(lvk, "NestedImportanceSampler", Sampler)
    cheap = SimpleNamespace(posterior=Posterior())

    result = lvk.run_nismo(None, {}, cheap, tmp_path)

    assert result.logz == 1.0
    assert seen["importance"] == "importance"
    assert seen["nlive"] == 100
    assert seen["seed"] == 5678
    assert seen["move_weights"] == {"de": 0.8, "stretch": 0.2}
    assert seen["de_adapt"] is True
    assert saved == [tmp_path / "nismo"]
