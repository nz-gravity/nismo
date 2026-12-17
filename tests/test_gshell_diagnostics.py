"""Exercise the pasted benchmark's migration against the current public API."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from nismo import GaussianProposal, NISResult

pytest.importorskip("scipy")
spec = importlib.util.spec_from_file_location(
    "gshell_diagnostics",
    Path(__file__).resolve().parents[1] / "examples/benchmark_gshell_diagnostics.py",
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_notebook_defaults_and_removed_legacy_flags():
    parser = benchmark.build_parser()
    args = parser.parse_args([])
    benchmark.validate_args(args)
    assert args.move_weights == [0.7, 0.0, 0.3]
    assert args.de_adapt and args.move_adapt and not args.morph_phase
    assert args.training_thin == 5
    assert args.repeats == 100
    with pytest.raises(SystemExit):
        parser.parse_args(["--nismo-proposal-scheme", "en-rwalk"])


@pytest.mark.parametrize("installed", ["not-installed", "0.4.3", "0.4.5"])
def test_morph_environment_error_identifies_version_and_fix(monkeypatch, installed):
    monkeypatch.setattr(benchmark, "version_info", (3, 10))
    monkeypatch.setattr(benchmark, "package_version", lambda name: installed)
    with pytest.raises(ImportError, match=f"found {installed}") as error:
        benchmark.check_morph_environment()
    assert 'python -m pip install "morphZ==0.4.4"' in str(error.value)


def test_verified_morph_environment_passes(monkeypatch):
    monkeypatch.setattr(benchmark, "version_info", (3, 10))
    monkeypatch.setattr(benchmark, "package_version", lambda name: "0.4.4")
    benchmark.check_morph_environment()


def test_python39_morph_environment_uses_scipy(monkeypatch):
    monkeypatch.setattr(benchmark, "version_info", (3, 9, 18))
    monkeypatch.setattr(benchmark, "package_version", lambda name: "not-installed")
    benchmark.check_morph_environment()


def test_model_and_morph_fit_adapter(monkeypatch):
    import nismo

    shell = benchmark.TwinGaussianShell(
        ndim=2,
        prior_half_width=6,
        shell_width=0.1,
        shell_radius=2,
        center_offset=3.5,
    )
    model = benchmark.build_nismo_model(shell)
    assert model.parameter_names == ("x1", "x2")
    assert model.log_likelihood(np.zeros(2)) == shell.log_likelihood(np.zeros(2))
    captured = {}

    def fit(samples, **kwargs):
        captured.update(kwargs)
        return "fitted"

    monkeypatch.setattr(nismo.MorphImportance, "fit", fit)
    result, _ = benchmark.fit_morph_proposal(
        nismo_model=model,
        training_samples=np.zeros((5, 2)),
        seed=123,
        bandwidth_scale=1.0,
        bw=None,
    )
    assert result == "fitted"
    assert captured == dict(
        parameter_names=("x1", "x2"), seed=123, bandwidth_scale=1.0, bw=None, thin=1
    )
    with pytest.raises(ValueError, match="three"):
        benchmark.prepare_training_samples(
            np.zeros((2, 2)),
            thin=1,
            max_samples=0,
            seed=123,
        )


@pytest.mark.parametrize("max_iterations,converged", [(1, False), (1000, True)])
def test_real_sampler_results_kl_and_native_export(tmp_path, max_iterations, converged):
    from nismo import Model

    model = Model(
        parameter_names=("x1", "x2"),
        log_likelihood=lambda x: -float(np.sum(x**2)) / 2,
        log_prior=lambda x: -np.log(400) if np.all(np.abs(x) <= 10) else -np.inf,
    )
    directory = tmp_path / "native"
    statistics, samples = benchmark.run_nismo(
        nismo_model=model,
        importance_proposal=GaussianProposal(np.zeros(2), 4 * np.eye(2)),
        nlive=30,
        seed=123,
        dlogz=0.1,
        max_iterations=max_iterations,
        progress=False,
        collect_posterior=True,
        move_weights={"de": 0.7, "stretch": 0.0, "rwalk": 0.3},
        walk_n_steps=None,
        de_adapt=True,
        move_adapt=True,
        de_retries=3,
        stretch_scale=1.3,
        morph_phase=False,
        morph_batch_size=100,
        posterior_samples=100,
        result_dir=directory,
    )
    result = NISResult.load(directory)
    assert statistics["success"] is converged
    assert samples.shape == (100, 2)
    assert statistics["ncall"] == result.n_likelihood_calls
    assert statistics["nproposals"] == sum(
        r["n_proposed"] for r in result.trace.replacements
    )
    expected_kl = (
        np.sum(
            result.posterior_weights
            * np.concatenate(
                (result.dead_log_likelihood, result.final_live_log_likelihood)
            )
        )
        - result.logz
    )
    assert statistics["kl_posterior_prior"] == pytest.approx(expected_kl)
    assert statistics["kl_posterior_prior"] != pytest.approx(result.information)
    assert statistics["kl_posterior_proposal"] == pytest.approx(result.information)
    expected_proposal_kl = (
        np.sum(
            result.posterior_weights
            * np.concatenate((result.dead_log_psi, result.final_live_log_psi))
        )
        - result.logz
    )
    assert statistics["kl_posterior_proposal"] == pytest.approx(expected_proposal_kl)


def test_reference_identity_shared_across_grid_but_checks_target():
    parser = benchmark.build_parser()
    first = parser.parse_args(["--nlive", "50", "--reference-only"])
    second = parser.parse_args(["--nlive", "100", "--reference-cache-dir", "shared"])
    assert benchmark.reference_fingerprint(first) == benchmark.reference_fingerprint(
        second
    )
    assert benchmark.benchmark_fingerprint(first) == benchmark.benchmark_fingerprint(
        second
    )
    second.repeats += 1
    assert benchmark.benchmark_fingerprint(first) != benchmark.benchmark_fingerprint(
        second
    )
    second.ndim = 60
    assert benchmark.reference_fingerprint(first) != benchmark.reference_fingerprint(
        second
    )


@pytest.mark.parametrize("previous_fingerprint", ["current", "old", None])
def test_resume_allows_fingerprint_mismatch(tmp_path, capsys, previous_fingerprint):
    import json

    config_path = tmp_path / "benchmark_config.json"
    config_path.write_text(json.dumps({"run_fingerprint": previous_fingerprint}))
    benchmark.validate_resume_config(output_dir=tmp_path, fingerprint="current")
    warning = capsys.readouterr().err
    assert bool(warning) is (previous_fingerprint != "current")
    if warning:
        assert "resuming with the current inputs" in warning
    assert (
        json.loads(config_path.read_text())["run_fingerprint"] == previous_fingerprint
    )


def test_changed_geometry_cannot_use_default_evidence_reference():
    args = benchmark.build_parser().parse_args(["--shell-radius", "3"])
    with pytest.raises(ValueError, match="geometry"):
        benchmark.resolve_true_logz(args)
    args.true_logz = -12.3
    assert benchmark.resolve_true_logz(args) == -12.3


def test_collect_jobs_preserves_both_information_measures_and_plots_jsd(tmp_path):
    import json

    for nlive in (50, 100):
        directory = tmp_path / "d10" / f"n{nlive}"
        directory.mkdir(parents=True)
        config = dict(
            arguments=dict(ndim=10, repeats=2, nlive=[nlive]),
            true_logz=-14.59,
            run_fingerprint="same-experiment",
        )
        (directory / "benchmark_config.json").write_text(json.dumps(config))
        rows = {}
        for method in ("dynesty_rwalk", "nismo"):
            for repeat in range(2):
                row = benchmark.normalize_row(
                    dict(
                        method=method,
                        method_label=method,
                        nlive=nlive,
                        repeat=repeat,
                        status="success",
                        logz=-14.5,
                        logzerr=0.2,
                        true_logz=-14.59,
                        kl_posterior_prior=10 + repeat,
                        kl_posterior_proposal=1 + repeat if method == "nismo" else "",
                        jsd_to_reference=0.01 + repeat * 0.02,
                        ncall_direct=100,
                        ncall_training=20 if method == "nismo" else 0,
                        ncall_amortized=110,
                        ncall_cold_start=120,
                        runtime_s=1,
                    )
                )
                rows[benchmark.row_key(row)] = row
        benchmark.write_raw_rows(directory / "raw_runs.csv", rows)
    merged = benchmark.load_job_rows(
        tmp_path, ndim=10, repeats=2, true_logz=-14.59, requested_nlive={50, 100}
    )
    assert len(merged) == 8
    summaries = benchmark.summarize_rows(
        rows=merged,
        repeats=2,
        ncall_metric="direct",
        summary_path=tmp_path / "summary.csv",
    )
    for row in summaries:
        assert row["kl_mean"] == pytest.approx(10.5)
        assert row["jsd_mean"] == pytest.approx(0.02)
        if row["method"] == "nismo":
            assert row["kl_proposal_mean"] == pytest.approx(1.5)
            assert row["kl_proposal_n"] == 2
        else:
            assert row["kl_proposal_n"] == 0
    import matplotlib

    matplotlib.use("Agg")
    for plotter, kwargs in (
        (benchmark.plot_jsd_summary, {}),
        (benchmark.plot_kl_summary, {"reference": "proposal"}),
    ):
        paths = plotter(summaries=summaries, output_dir=tmp_path, show=False, **kwargs)
        assert all(path.exists() for path in paths)
    config["run_fingerprint"] = "different-experiment"
    (directory / "benchmark_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different numerical settings"):
        benchmark.load_job_rows(
            tmp_path, ndim=10, repeats=2, true_logz=-14.59, requested_nlive={50, 100}
        )


def test_dynesty_keeps_weighted_and_equal_posteriors(tmp_path):
    pytest.importorskip("dynesty")
    shell = benchmark.TwinGaussianShell(
        ndim=2,
        prior_half_width=6,
        shell_width=0.1,
        shell_radius=2,
        center_offset=3.5,
    )
    statistics, posterior = benchmark.run_dynesty(
        model=shell,
        nlive=20,
        seed=123,
        dlogz=1.0,
        bound="multi",
        walks=None,
        facc=0.5,
        progress=False,
        collect_posterior=True,
        result_dir=tmp_path,
    )
    with np.load(tmp_path / "posterior.npz") as saved:
        np.testing.assert_array_equal(saved["equal_samples"], posterior)
        assert np.sum(saved["weights"]) == pytest.approx(1)
        assert benchmark.posterior_information_kl(
            posterior_log_likelihood=saved["log_likelihood"],
            posterior_weights=saved["weights"],
            logz=float(saved["logz"]),
        ) == pytest.approx(statistics["kl_posterior_prior"])


def test_100_nismo_estimates_reuse_exactly_one_dynesty_pilot(monkeypatch, tmp_path):
    import sys

    dynesty_seeds, dynesty_calls, fit_calls, nis_calls = [], [], [], []
    proposal = object()
    posterior = np.zeros((300, 10))
    statistics = dict(
        logz=-14.59,
        logzerr=0.1,
        ncall=100,
        niter=50,
        runtime_s=1.0,
        kl_posterior_prior=10.0,
    )

    def dynesty_run(**kwargs):
        dynesty_seeds.append(kwargs["seed"])
        dynesty_calls.append(kwargs)
        return dict(statistics), posterior.copy()

    def fit(**kwargs):
        fit_calls.append(kwargs)
        return proposal, 1.0

    def nis_run(**kwargs):
        nis_calls.append(kwargs)
        return dict(
            statistics,
            kl_posterior_proposal=0.5,
            nproposals=100,
            success=True,
            termination_reason="dlogz",
            warnings=(),
        ), posterior.copy()

    monkeypatch.setattr(benchmark, "run_dynesty", dynesty_run)
    monkeypatch.setattr(benchmark, "check_morph_environment", lambda: None)
    monkeypatch.setattr(benchmark, "fit_morph_proposal", fit)
    monkeypatch.setattr(benchmark, "run_nismo", nis_run)
    monkeypatch.setattr(benchmark, "classifier_jsd_to_reference", lambda **kw: 0.01)
    for name in ("plot_summary", "plot_jsd_summary", "plot_kl_summary"):
        monkeypatch.setattr(
            benchmark, name, lambda **kw: (tmp_path / "x.png", tmp_path / "x.pdf")
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--ndim",
            "10",
            "--nlive",
            "50",
            "--repeats",
            "100",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert benchmark.main() == 0
    assert len(dynesty_seeds) == 101  # diagnostic reference + 100 comparison runs
    assert len(fit_calls) == 1
    exports = [call for call in dynesty_calls if call.get("result_dir") is not None]
    assert len(exports) == 1
    assert exports[0]["seed"] == dynesty_seeds[1]
    assert len(nis_calls) == 100
    assert all(call["importance_proposal"] is proposal for call in nis_calls)
    assert all(call.get("result_dir") is None for call in nis_calls)
    assert len({call["seed"] for call in nis_calls}) == 100
    rows = benchmark.read_raw_rows(tmp_path / "raw_runs.csv")
    nis_rows = [row for row in rows.values() if row["method"] == "nismo"]
    assert len(nis_rows) == 100
    assert {row["training_pilot_seed"] for row in nis_rows} == {str(dynesty_seeds[1])}
    assert {row["training_pilot_repeat"] for row in nis_rows} == {"0"}


def test_load_pre_rename_shell_rows(tmp_path):
    path = tmp_path / "raw_runs.csv"
    path.write_text("method,nlive,repeat,logz\nmorphnis,100,1,-12.5\n")
    rows = benchmark.read_raw_rows(path)
    assert rows["nismo", 100, 1]["method"] == "nismo"
    assert path.read_text().splitlines()[1].startswith("morphnis,")
