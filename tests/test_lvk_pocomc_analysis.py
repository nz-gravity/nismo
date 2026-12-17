"""Check the text exports without running an expensive GW likelihood."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "lvk" / "pocomc_analysis.py"
SPEC = importlib.util.spec_from_file_location("pocomc_analysis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_text_results_contain_requested_rows_and_posterior_density(tmp_path):
    MODULE.write_text_results(
        tmp_path,
        ("x", "y"),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([1.0, 0.0]),
        np.array([-2.0, -4.0]),
        np.array([-1.0, -3.0]),
        logz=-5.0,
        logz_err=0.2,
        n_samples=3000,
        seed=7,
    )

    posterior = np.loadtxt(tmp_path / "posterior_samples.txt")
    assert posterior.shape == (3000, 5)
    np.testing.assert_allclose(
        posterior, np.tile([1.0, 2.0, -2.0, -1.0, 2.0], (3000, 1))
    )
    np.testing.assert_allclose(np.loadtxt(tmp_path / "evidence.txt"), [-5.0, 0.2])


def test_default_sample_counts():
    args = MODULE.parse_args(["4"])
    assert args.n_total == args.text_samples == 3000
