"""Small Dynesty smoke test for the two-stage LVK driver, without waveforms."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples/lvk/rslice_morph_demo.py"
SPEC = importlib.util.spec_from_file_location("lvk_rslice_demo", SCRIPT)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def write_pocomc_fixture(source, index=9):
    import json

    source.mkdir(parents=True)
    samples = np.random.default_rng(12).normal(size=(80, 2))
    logl = -np.sum(samples**2, axis=1)
    logp = np.full(len(samples), -2.0)
    np.savetxt(
        source / "posterior_samples.txt",
        np.column_stack(
            (
                samples,
                logl,
                logp,
                logl + logp + 11.0,
            )
        ),
        header="Equal-weight posterior\nx y log_likelihood log_prior log_pdf",
    )
    np.savetxt(source / "evidence.txt", [[-11.0, 0.4]])
    (source / "summary.json").write_text(
        json.dumps(
            {
                "index": index,
                "parameter_names": ["x", "y"],
                "runtime_seconds": 2.0,
            }
        ),
        encoding="utf-8",
    )
    return samples


def test_pocomc_missing_seed_fails_before_creating_output(tmp_path):
    for name in ("injections.csv", "pp.prior"):
        (tmp_path / name).touch()
    outdir = tmp_path / "nis"
    with pytest.raises(FileNotFoundError, match="pocoMC posterior for seed 17"):
        demo.main(
            [
                "17",
                "--analysis-dir",
                str(tmp_path),
                "--output-dir",
                str(outdir),
                "--nis-samps",
                "pocomc",
            ]
        )
    assert not outdir.exists()
    with pytest.raises(SystemExit):
        demo.parse_args(
            [
                "9",
                "--output-dir",
                str(outdir),
                "--nis-samps",
                "pocomc",
                "--rough-from",
                str(tmp_path),
            ]
        )


@pytest.mark.parametrize("override", [False, True])
def test_pocomc_main_trains_from_seed_export_and_resumes(
    tmp_path, monkeypatch, override
):
    import json

    for name in ("injections.csv", "pp.prior"):
        (tmp_path / name).touch()
    source = tmp_path / "custom" if override else tmp_path / "outdir/seed_9/pocomc"
    samples = write_pocomc_fixture(source)
    outdir = tmp_path / "nis"
    model = SimpleNamespace(
        parameter_names=("x", "y"),
        log_likelihood=lambda x: -np.sum(x**2),
        log_prior=lambda x: -2.0,
    )
    helpers = SimpleNamespace(
        build_model=lambda **kwargs: model, fixed_parameter_values=lambda _: {}
    )
    monkeypatch.setattr(
        demo,
        "load_lvk_helpers",
        lambda _: (
            lambda *args, **kwargs: (
                object(),
                SimpleNamespace(non_fixed_keys=("x", "y")),
                None,
                None,
                None,
            ),
            helpers,
        ),
    )
    monkeypatch.setattr(demo, "validate_mass_constraints", lambda _: None)
    monkeypatch.setattr(demo, "model_fingerprint", lambda *args: "test-model")
    monkeypatch.setattr(demo, "run_rough", lambda *args: pytest.fail("rslice ran"))
    fitted = []

    def fit(points, **kwargs):
        fitted.append(points.copy())
        return SimpleNamespace(metadata={"parameter_names": ["x", "y"]})

    monkeypatch.setattr(demo.MorphImportance, "fit", fit)
    result = SimpleNamespace(
        termination_reason="dlogz",
        logz=-11.1,
        logzerr=0.2,
        n_likelihood_calls=10,
        dead_theta=np.zeros((2, 2)),
        runtime_seconds=3.0,
        move_settings={"final_weights": {}, "morph_phase": {}},
        importance_diagnostics={},
        save=lambda path: None,
    )
    called = []
    monkeypatch.setattr(
        demo,
        "NestedImportanceSampler",
        lambda **kwargs: (
            called.append(kwargs) or SimpleNamespace(run=lambda **kw: result)
        ),
    )
    monkeypatch.setattr(demo, "save_importance_samples", lambda *args: samples)
    monkeypatch.setattr(demo, "save_equal_weight_posterior", lambda *args: samples)
    monkeypatch.setattr(demo, "save_early_importance_comparison", lambda *args: None)
    plot_calls = []
    monkeypatch.setattr(
        demo, "save_corner_plots", lambda *args, **kwargs: plot_calls.append(kwargs)
    )
    monkeypatch.setattr(demo, "version", lambda _: "test")
    argv = [
        "9",
        "--analysis-dir",
        str(tmp_path),
        "--output-dir",
        str(outdir),
        "--nis-samps",
        "pocomc",
        "--nis-nlive",
        "40",
        "--no-verbose",
    ]
    if override:
        argv.extend(["--pocomc-dir", str(source)])
    assert demo.main(argv) == 0
    np.testing.assert_array_equal(fitted[0], samples)
    assert called[0]["nlive"] == 40
    report = json.loads((outdir / "summary.json").read_text(encoding="utf-8"))
    assert report["nis_samps"] == "pocomc" and report["rough"] is None
    assert report["training"]["source_dir"] == str(source)
    assert report["training"]["n_training"] == len(samples)
    assert report["pipeline_likelihood_calls"] is None
    assert plot_calls[0]["pocomc_dir"] is None
    assert not (outdir / "rough.npz").exists()
    # An interrupted run can resume from the snapshot after exports move.
    (outdir / "summary.json").unlink()
    (source / "posterior_samples.txt").unlink()
    assert (
        demo.main(
            [
                "9",
                "--analysis-dir",
                str(tmp_path),
                "--output-dir",
                str(outdir),
                "--resume",
                "--no-verbose",
            ]
        )
        == 0
    )
    np.testing.assert_array_equal(fitted[1], samples)
    assert called[1]["nlive"] == 40
    assert plot_calls[1]["pocomc_dir"] is None


def test_pocomc_training_rejects_different_target_or_seed(tmp_path):
    source = tmp_path / "pocomc"
    write_pocomc_fixture(source)
    model = SimpleNamespace(
        parameter_names=("x", "y"),
        log_likelihood=lambda x: 0.0,
        log_prior=lambda x: -2.0,
    )
    with pytest.raises(ValueError, match="current model"):
        demo.prepare_pocomc_training(source, tmp_path, model, 9, "test")
    with pytest.raises(ValueError, match="another injection"):
        demo.prepare_pocomc_training(source, tmp_path, model, 30, "test")
    with pytest.raises(ValueError, match="coordinate order"):
        demo.load_pocomc_posterior(source, 9, ("y", "x"))


def test_pocomc_plots_use_saved_training_without_rslice(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import json

    source = tmp_path / "pocomc"
    samples = write_pocomc_fixture(source)
    model = SimpleNamespace(
        parameter_names=("x", "y"),
        log_likelihood=lambda x: -np.sum(x**2),
        log_prior=lambda x: -2.0,
    )
    _, info = demo.prepare_pocomc_training(source, tmp_path, model, 9, "test")
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "training": info,
                "rough": None,
                "fingerprint": "test",
                "nismo": {"logz": -11.1, "logzerr": 0.2, "converged": True},
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        tmp_path / "importance_samples.npz",
        samples=samples * 1.5,
        parameter_names=["x", "y"],
    )
    (tmp_path / "nismo").mkdir()
    np.savez(
        tmp_path / "nismo/equal_weight_posterior.npz",
        samples=samples + 0.1,
        parameter_names=["x", "y"],
    )
    monkeypatch.setattr(
        demo.NISResult,
        "load",
        lambda _: SimpleNamespace(
            parameter_names=("x", "y"),
            posterior_weights=np.full(len(samples), 1 / len(samples)),
            dead_log_likelihood=-np.sum(samples[:40] ** 2, axis=1),
            dead_log_prior=np.full(40, -2.0),
            final_live_log_likelihood=-np.sum(samples[40:] ** 2, axis=1),
            final_live_log_prior=np.full(40, -2.0),
        ),
    )
    monkeypatch.setattr(demo, "load_truth", lambda *args: {"x": 0.0, "y": 0.0})
    # The training snapshot supplies the comparison after the export is removed.
    (source / "posterior_samples.txt").unlink()
    from matplotlib.figure import Figure

    labels = []
    titles = []
    original = Figure.legend
    original_title = Figure.suptitle

    def legend(fig, *args, **kwargs):
        labels.extend(handle.get_label() for handle in kwargs["handles"])
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "legend", legend)

    def suptitle(fig, title, *args, **kwargs):
        titles.append(title)
        return original_title(fig, title, *args, **kwargs)

    monkeypatch.setattr(Figure, "suptitle", suptitle)
    demo.save_corner_plots(tmp_path, 9, tmp_path, show_rslice=True)
    assert "PocoMC training posterior" in labels
    assert not any("rslice" in label for label in labels + titles)
    for name in (
        "corner_comparison.png",
        "corner_pocomc_comparison.png",
        "corner_importance_comparison.png",
    ):
        assert (tmp_path / "plots" / name).stat().st_size > 1000


def test_morph_phase_options_for_demo(tmp_path):
    args = demo.parse_args(
        [
            "0",
            "--output-dir",
            str(tmp_path / "pilot"),
            "--morph-phase",
            "--morph-batch-size",
            "2000",
        ]
    )
    assert args.morph_phase
    assert args.morph_batch_size == 2000
    assert (
        demo.parse_args(
            [
                "0",
                "--output-dir",
                str(tmp_path / "local"),
            ]
        ).morph_phase
        is False
    )
    assert demo.parse_args(["0", "--output-dir", str(tmp_path)]).show_rslice is False
    assert (
        demo.parse_args(
            [
                "0",
                "--output-dir",
                str(tmp_path),
                "--pocomc-dir",
                str(tmp_path / "pocomc"),
            ]
        ).pocomc_dir
        == tmp_path / "pocomc"
    )
    assert (
        demo.parse_args(
            [
                "0",
                "--output-dir",
                str(tmp_path),
                "--show-rslice",
            ]
        ).show_rslice
        is True
    )
    assert demo.parse_args(["0", "--output-dir", str(tmp_path)]).no_verbose is False
    fixed = demo.parse_args(
        [
            "0",
            "--output-dir",
            str(tmp_path),
            "--bw",
            "4",
        ]
    )
    assert (fixed.bw, fixed.bandwidth_scale) == (4.0, 1.0)
    assert (
        demo.parse_args(
            [
                "0",
                "--output-dir",
                str(tmp_path),
                "--no-verbose",
            ]
        ).no_verbose
        is True
    )
    for extra in (
        ["--morph-batch-size", "0"],
        ["--morph-phase", "--nlive", "100", "--morph-batch-size", "49"],
        ["--morph-weight", "80"],
        ["--bw", "0"],
        ["--bw", "nan"],
        ["--bw", "4", "--bandwidth-scale", "2"],
    ):
        with pytest.raises(SystemExit):
            demo.parse_args(["0", "--output-dir", str(tmp_path / "bad"), *extra])
    assert demo.parse_args(
        [
            "0",
            "--output-dir",
            str(tmp_path / "saved"),
            "--resume",
        ]
    ).resume
    for extra in (
        ["--resume", "--plots-only"],
        ["--resume", "--rough-from", str(tmp_path)],
        ["--resume", "--nlive", "200"],
        ["--resume", "--bw", "4"],
    ):
        with pytest.raises(SystemExit):
            demo.parse_args(["0", "--output-dir", str(tmp_path), *extra])


def test_resume_loads_matching_rough_and_saved_settings(tmp_path):
    import json

    args = demo.parse_args(
        [
            "48",
            "--output-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "index": 48,
                "nlive": 250,
                "nismo_seed": 987,
                "bandwidth_scale": 1.7,
                "morph_phase": True,
                "morph_batch_size": 500,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "rough.json").write_text(
        json.dumps(
            {
                "index": 48,
                "fingerprint": "matching-model",
                "nlive": 250,
            }
        ),
        encoding="utf-8",
    )
    training = np.arange(12, dtype=float).reshape(6, 2)
    np.savez(tmp_path / "rough.npz", training=training, parameter_names=["x", "y"])

    demo.restore_resume_settings(tmp_path, args)
    assert (args.nlive, args.nismo_seed, args.bandwidth_scale) == (250, 987, 1.7)
    assert args.morph_phase and args.morph_batch_size == 500
    loaded, info = demo.load_saved_rough(
        tmp_path, 48, "matching-model", ("x", "y"), args.nlive
    )
    np.testing.assert_array_equal(loaded, training)
    assert info["index"] == 48
    with pytest.raises(ValueError, match="model/index/nlive"):
        demo.load_saved_rough(tmp_path, 48, "different-model", ("x", "y"), 250)
    with pytest.raises(ValueError, match="coordinate order"):
        demo.load_saved_rough(tmp_path, 48, "matching-model", ("y", "x"), 250)
    (tmp_path / "nismo").mkdir()
    (tmp_path / "nismo/result.npz").touch()
    with pytest.raises(FileExistsError, match="already exists"):
        demo.restore_resume_settings(tmp_path, args)


@pytest.mark.parametrize("fixed_bw", [None, 4.0])
@pytest.mark.parametrize("adaptive_moves", [False, True])
def test_resume_main_skips_rslice_and_continues_nismo(
    tmp_path, monkeypatch, fixed_bw, adaptive_moves
):
    import json

    for name in ("injections.csv", "pp.prior"):
        (tmp_path / name).touch()
    settings = {
        "index": 0,
        "nlive": 250,
        "nismo_seed": 19,
        "bandwidth_scale": 1.6 if fixed_bw is None else 1.0,
        "morph_phase": True,
        "morph_batch_size": 500,
    }
    if fixed_bw is not None:
        settings["bw"] = fixed_bw
    if adaptive_moves:
        adaptive_args = demo.parse_args(
            [
                "0",
                "--output-dir",
                str(tmp_path),
                "--move-weights",
                "0.8",
                "0",
                "0.2",
                "--move-adapt",
            ]
        )
        settings["move_weights"] = adaptive_args.move_weights
        settings["move_adapt"] = adaptive_args.move_adapt
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    rough = {
        "index": 0,
        "fingerprint": "test-model",
        "nlive": 250,
        "seconds": 2.0,
        "n_likelihood_calls": 100,
    }
    (tmp_path / "rough.json").write_text(json.dumps(rough), encoding="utf-8")
    np.savez(
        tmp_path / "rough.npz", training=np.ones((5, 2)), parameter_names=["x", "y"]
    )
    original_rough = (tmp_path / "rough.npz").read_bytes()
    original_settings = (tmp_path / "settings.json").read_bytes()

    priors = SimpleNamespace(non_fixed_keys=("x", "y"))
    helpers = SimpleNamespace(
        build_model=lambda **kwargs: object(),
        fixed_parameter_values=lambda _: {},
        default_max_iterations=lambda nlive: nlive * 2,
    )
    monkeypatch.setattr(
        demo,
        "load_lvk_helpers",
        lambda _: (
            lambda *args, **kwargs: (object(), priors, None, None, None),
            helpers,
        ),
    )
    monkeypatch.setattr(demo, "validate_mass_constraints", lambda _: None)
    monkeypatch.setattr(demo, "model_fingerprint", lambda *args: "test-model")
    monkeypatch.setattr(
        demo, "run_rough", lambda *args: pytest.fail("rslice was rerun during resume")
    )
    fitted = {}

    def fit(samples, **kwargs):
        fitted["samples"] = samples.copy()
        fitted.update(kwargs)
        return SimpleNamespace(metadata={"bandwidth_scale": kwargs["bandwidth_scale"]})

    monkeypatch.setattr(demo.MorphImportance, "fit", fit)
    result = SimpleNamespace(
        termination_reason="dlogz",
        logz=-10.0,
        logzerr=0.2,
        n_likelihood_calls=10,
        dead_theta=np.zeros((2, 2)),
        runtime_seconds=3.0,
        move_settings={"final_weights": {}, "morph_phase": {}},
        importance_diagnostics={},
        save=lambda path: None,
    )
    called = {}
    run_called = {}
    events = []

    def make_sampler(**kwargs):
        events.append("sampler")
        called.update(kwargs)

        def run(**run_kwargs):
            run_called.update(run_kwargs)
            return result

        return SimpleNamespace(run=run)

    monkeypatch.setattr(demo, "NestedImportanceSampler", make_sampler)
    monkeypatch.setattr(
        demo, "save_equal_weight_posterior", lambda *args: np.ones((2, 2))
    )
    monkeypatch.setattr(demo, "save_importance_samples", lambda *args: np.ones((5, 2)))
    monkeypatch.setattr(
        demo,
        "save_early_importance_comparison",
        lambda *args: events.append("importance plot"),
    )
    monkeypatch.setattr(demo, "save_corner_plots", lambda *args, **kwargs: None)
    monkeypatch.setattr(demo, "version", lambda _: "test")

    assert (
        demo.main(
            [
                "0",
                "--output-dir",
                str(tmp_path),
                "--analysis-dir",
                str(tmp_path),
                "--resume",
                "--no-verbose",
            ]
        )
        == 0
    )
    assert (tmp_path / "rough.npz").read_bytes() == original_rough
    assert (tmp_path / "settings.json").read_bytes() == original_settings
    assert fitted["seed"] == 19
    assert fitted["bandwidth_scale"] == settings["bandwidth_scale"]
    assert fitted["bw"] == fixed_bw
    assert called["morph_phase"] is True and called["morph_batch_size"] == 500
    expected_weights = (
        {"de": 0.8, "stretch": 0.0, "rwalk": 0.2}
        if adaptive_moves
        else demo.LOCAL_MOVE_WEIGHTS
    )
    assert called["move_weights"] == expected_weights
    assert called["move_adapt"] is adaptive_moves
    assert run_called["print_progress"] is False
    assert events == ["importance plot", "sampler"]
    report = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert report["resumed_from_rough"] is True
    assert report["rough"] == rough
    assert report["nismo"]["bw"] == fixed_bw
    assert report["nismo"]["move_weights"] == expected_weights
    assert report["nismo"]["move_adapt"] is adaptive_moves


def test_reference_posterior_uses_matching_seed_and_order(tmp_path):
    import json

    reference = tmp_path / "seed_48_dynesty_result.json"
    reference.write_text(
        json.dumps(
            {
                "search_parameter_keys": ["x", "y"],
                "posterior": {
                    "content": {
                        "x": [1, 2],
                        "y": [3, 4],
                        "log_likelihood": [10, 20],
                        "log_prior": [-1, -2],
                    }
                },
                "log_evidence": -12.3,
                "log_evidence_err": 0.4,
                "log_noise_evidence": -100.0,
            }
        ),
        encoding="utf-8",
    )
    samples, logz, logzerr, log_pdf = demo.load_reference_posterior(
        tmp_path, 48, ("x", "y")
    )
    np.testing.assert_array_equal(
        samples,
        [[1, 3], [2, 4]],
    )
    assert (logz, logzerr) == (-12.3, 0.4)
    np.testing.assert_allclose(log_pdf, [-78.7, -69.7])
    assert demo.load_reference_posterior(tmp_path, 0, ("x", "y")) is None
    with pytest.raises(ValueError, match="coordinate order"):
        demo.load_reference_posterior(tmp_path, 48, ("y", "x"))


def test_importance_plot_is_saved_without_nismo_result(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    rough_dir = tmp_path / "rough_source"
    rough_dir.mkdir()
    rng = np.random.default_rng(12)
    rough = rng.normal(size=(80, 2))
    importance = rng.normal(loc=0.1, scale=1.2, size=(100, 2))
    np.savez(
        rough_dir / "rough.npz",
        samples=rough,
        weights=np.full(len(rough), 1 / len(rough)),
        parameter_names=["x", "y"],
    )
    monkeypatch.setattr(demo, "load_truth", lambda *args: {"x": 0.0, "y": 0.0})

    demo.save_early_importance_comparison(
        tmp_path,
        rough_dir,
        tmp_path,
        0,
        ("x", "y"),
        importance,
        "png",
    )

    assert (
        tmp_path / "plots" / "corner_importance_comparison.png"
    ).stat().st_size > 1000
    assert not (tmp_path / "nismo").exists()


def test_comparison_plot_has_only_png_by_default(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import json

    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "rough": {"index": 48},
                "fingerprint": "test",
                "nismo": {"logz": -11.2, "logzerr": 0.3, "converged": True},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "rough.json").write_text(
        json.dumps(
            {
                "fingerprint": "test",
                "logz": -12.0,
                "logzerr": 0.5,
                "reached_target": False,
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(4)
    rough = rng.normal(size=(100, 2))
    np.savez(
        tmp_path / "rough.npz",
        samples=rough,
        weights=np.full(100, 0.01),
        parameter_names=["x", "y"],
        log_likelihood=-np.sum(rough**2, axis=1),
        log_prior=np.full(100, -2.0),
    )
    importance_samples = rough * 1.5
    np.savez(
        tmp_path / "importance_samples.npz",
        samples=importance_samples,
        parameter_names=["x", "y"],
        seed=19,
    )
    morph = tmp_path / "nismo"
    morph.mkdir()
    np.savez(
        morph / "equal_weight_posterior.npz",
        samples=rough + 0.1,
        parameter_names=["x", "y"],
    )
    dead_log_likelihood = -np.sum(rough[:50] ** 2, axis=1)
    dead_log_likelihood[0] = np.nan  # Outside the prior; never evaluated.
    dead_log_prior = np.full(50, -2.0)
    dead_log_prior[0] = -np.inf
    morph_weights = np.full(100, 1 / 99)
    morph_weights[0] = 0
    monkeypatch.setattr(
        demo.NISResult,
        "load",
        lambda _: SimpleNamespace(
            parameter_names=("x", "y"),
            dead_log_likelihood=dead_log_likelihood,
            dead_log_prior=dead_log_prior,
            final_live_log_likelihood=-np.sum(rough[50:] ** 2, axis=1),
            final_live_log_prior=np.full(50, -2.0),
            posterior_weights=morph_weights,
        ),
    )
    monkeypatch.setattr(demo, "load_truth", lambda *args: {"x": 0.0, "y": 0.0})
    references = tmp_path / "references"
    references.mkdir()
    (references / "seed_48_dynesty_result.json").write_text(
        json.dumps(
            {
                "search_parameter_keys": ["x", "y"],
                "log_evidence": -10.8,
                "log_evidence_err": 0.2,
                "log_noise_evidence": 0.0,
                "posterior": {
                    "content": {
                        "x": (rough[:, 0] - 0.1).tolist(),
                        "y": (rough[:, 1] - 0.1).tolist(),
                        "log_likelihood": (-np.sum(rough**2, axis=1)).tolist(),
                        "log_prior": np.full(100, -2.0).tolist(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    plots = tmp_path / "plots"
    plots.mkdir()
    (plots / "corner_after.pdf").touch()
    from matplotlib.figure import Figure

    legend_labels = []
    axis_titles = []
    inset_labels = []
    saved_figures = {}
    original_legend = Figure.legend
    original_savefig = Figure.savefig

    def capture_legend(fig, *args, **kwargs):
        legend_labels.extend(handle.get_label() for handle in kwargs["handles"])
        return original_legend(fig, *args, **kwargs)

    def capture_savefig(fig, *args, **kwargs):
        axis_titles.extend(ax.get_title() for ax in fig.axes)
        figure_labels = [
            text.get_text() for legend in fig.legends for text in legend.get_texts()
        ]
        figure_insets = []
        for ax in fig.axes:
            if ax.get_title() == "Posterior log PDF":
                labels = [text.get_text() for text in ax.get_legend().get_texts()]
                inset_labels.extend(labels)
                figure_insets.extend(labels)
        saved_figures[Path(args[0]).name] = (figure_labels, figure_insets)
        return original_savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "legend", capture_legend)
    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    demo.save_corner_plots(tmp_path, 48, tmp_path, reference_dir=references)
    assert (plots / "corner_comparison.png").stat().st_size > 1000
    assert (plots / "corner_importance_comparison.png").stat().st_size > 1000
    assert sorted(path.name for path in plots.iterdir()) == [
        "corner_comparison.png",
        "corner_importance_comparison.png",
    ]
    assert axis_titles.count("Posterior log PDF") == 1
    assert legend_labels[:2] == [
        "NISMO equal-weight: ln Z = -11.20 ± 0.30",
        "Dynesty reference: ln Z = -10.80 ± 0.20",
    ]
    assert inset_labels == ["NISMO", "Dynesty reference"]
    assert legend_labels[-3:] == [
        "Rough rslice posterior",
        "Morph importance draws",
        "Injected truth",
    ]

    pocomc_dir = tmp_path / "outdir" / "seed_48" / "pocomc"
    pocomc_dir.mkdir(parents=True)
    pocomc_samples = rough + 0.2
    pocomc_log_likelihood = -np.sum(pocomc_samples**2, axis=1)
    pocomc_log_prior = np.full(len(rough), -2.0)
    np.savetxt(
        pocomc_dir / "posterior_samples.txt",
        np.column_stack(
            (
                pocomc_samples,
                pocomc_log_likelihood,
                pocomc_log_prior,
                pocomc_log_likelihood + pocomc_log_prior + 11.0,
            )
        ),
        header="Equal-weight posterior\nx y log_likelihood log_prior log_pdf",
    )
    np.savetxt(
        pocomc_dir / "evidence.txt",
        [[-11.0, 0.4]],
        header="log_evidence log_evidence_error",
    )
    (pocomc_dir / "summary.json").write_text(
        json.dumps(
            {
                "index": 48,
                "parameter_names": ["x", "y"],
            }
        ),
        encoding="utf-8",
    )
    demo.save_corner_plots(tmp_path, 48, tmp_path, reference_dir=references)
    assert (plots / "corner_pocomc_comparison.png").stat().st_size > 1000
    nis_pocomc_labels, nis_pocomc_inset = saved_figures["corner_pocomc_comparison.png"]
    assert nis_pocomc_labels == [
        "NISMO equal-weight: ln Z = -11.20 ± 0.30",
        "PocoMC: ln Z = -11.00 ± 0.40",
        "Injected truth",
    ]
    assert nis_pocomc_inset == ["NISMO", "PocoMC"]
    dynesty_labels, dynesty_inset = saved_figures["corner_comparison.png"]
    assert any("Dynesty reference" in label for label in dynesty_labels)
    assert not any("PocoMC" in label for label in dynesty_labels + dynesty_inset)
    (pocomc_dir / "posterior_samples.txt").unlink()
    (pocomc_dir / "evidence.txt").unlink()

    legend_labels.clear()
    inset_labels.clear()
    demo.save_corner_plots(
        tmp_path, 48, tmp_path, reference_dir=references, show_rslice=True
    )
    assert not (plots / "corner_pocomc_comparison.png").exists()
    assert legend_labels[0] == "Rough rslice (incomplete): ln Z = -12.00 ± 0.50"
    assert inset_labels == ["Training rslice", "NISMO", "Dynesty reference"]

    (references / "seed_48_dynesty_result.json").unlink()
    references.rmdir()
    legend_labels.clear()
    demo.save_corner_plots(tmp_path, 48, tmp_path, reference_dir=references)
    assert (plots / "corner_comparison.png").stat().st_size > 1000
    assert len(legend_labels) == 5  # Two labels in the main plot, three in q plot.
    assert not any("Dynesty reference" in label for label in legend_labels)


def test_rough_run_preserves_coordinates_and_stopping_status(tmp_path, capsys):
    pytest.importorskip("dynesty")

    class Priors(dict):
        def rescale(self, names, unit):
            assert tuple(names) == ("x",)
            return -5 + 10 * np.asarray(unit)

    model = SimpleNamespace(
        parameter_names=("x",),
        ndim=1,
        log_likelihood=lambda x: -0.5 * float(x[0] ** 2),
        log_prior=lambda x: -np.log(10.0),
    )
    priors = Priors(x=SimpleNamespace(boundary=None))
    args = SimpleNamespace(
        index=0,
        rough_seed=7,
        nlive=20,
        slices=3,
        rough_dlogz=3.0,
        rough_maxcall=1000,
        no_verbose=False,
    )
    training, info = demo.run_rough(model, priors, args, tmp_path, "fingerprint")
    assert "rslice | iter=" in capsys.readouterr().err
    with np.load(tmp_path / "rough.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["training"], training)
        assert tuple(saved["parameter_names"]) == ("x",)
        assert np.isclose(saved["weights"].sum(), 1.0)
        np.testing.assert_allclose(saved["log_prior"], -np.log(10.0))
    assert info["n_training"] == len(training)
    assert info["n_likelihood_calls"] > 0
    assert info["reached_target"] == (info["final_remaining_dlogz"] < args.rough_dlogz)
    quiet_dir = tmp_path / "quiet"
    quiet_dir.mkdir()
    args.no_verbose = True
    demo.run_rough(model, priors, args, quiet_dir, "fingerprint")
    assert "rslice |" not in capsys.readouterr().err
