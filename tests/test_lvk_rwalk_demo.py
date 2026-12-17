"""Walk pilot integration and chain-control tests without GW waveforms."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

LVK_DIR = Path(__file__).resolve().parents[1] / "examples/lvk"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, LVK_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = load_script("rwalk_morph_demo")


def arguments(tmp_path, *flags):
    return demo.parse_args(["9", "--output-dir", str(tmp_path), *flags])


def test_walk_arguments_and_resume_controls(tmp_path):
    args = arguments(
        tmp_path, "--sample", "act-walk", "--act-nact", "10", "--nact", "2"
    )
    assert (args.sample, args.act_nact, args.nact) == ("act-walk", 10, 2)
    assert arguments(tmp_path).nis_samps == "rwalk"
    for flags in (
        ("--act-nact", "0"),
        ("--nact", "-1"),
        ("--walks", "1"),
        ("--maxmcmc", "0"),
        ("--sample", "act-walk", "--act-nact", "2"),
        ("--resume", "--act-nact", "10"),
        ("--resume", "--sample", "rwalk"),
        ("--move-adapt",),
        ("--move-weights", "0.8", "0", "-0.2"),
        ("--resume", "--move-weights", "0.8", "0", "0.2"),
    ):
        with pytest.raises(SystemExit):
            arguments(tmp_path, *flags)
    (tmp_path / "rough.npz").touch()
    (tmp_path / "rough.json").touch()
    (tmp_path / "settings.json").write_text(
        json.dumps(vars(args), default=str), encoding="utf-8"
    )
    resumed = arguments(tmp_path, "--resume")
    demo.restore_resume_settings(tmp_path, resumed)
    assert (resumed.sample, resumed.act_nact, resumed.nact) == ("act-walk", 10, 2)


@pytest.mark.parametrize("method", ["rwalk", "act-walk", "rwalk_dynesty"])
def test_rough_walk_saves_matching_posterior_and_method(tmp_path, monkeypatch, method):
    dynesty = pytest.importorskip("dynesty")
    if method != "rwalk_dynesty":
        pytest.importorskip("bilby.core.sampler.dynesty3_utils")
    original = dynesty.NestedSampler
    seen = {}

    def force_walk(*args, **kwargs):
        # Exercise actual walk proposals even for this small, easy target.
        kwargs["first_update"] = {"min_ncall": 0, "min_eff": 100.0}
        seen["sample"] = kwargs["sample"]
        return original(*args, **kwargs)

    monkeypatch.setattr(dynesty, "NestedSampler", force_walk)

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
    args = arguments(
        tmp_path,
        "--sample",
        method,
        "--act-nact",
        "10",
        "--nact",
        "2",
        "--nlive",
        "20",
        "--rough-dlogz",
        "0.5",
        "--rough-maxcall",
        "3000",
        "--no-verbose",
    )
    training, info = demo.run_rough(
        model, Priors(x=SimpleNamespace(boundary=None)), args, tmp_path, "model"
    )
    assert info["sample"] == method and info["act_nact"] == 10
    assert info["nact"] == 2 and info["n_likelihood_calls"] > 20
    assert info["reached_target"] == (info["final_remaining_dlogz"] < 0.5)
    with np.load(tmp_path / "rough.npz") as archive:
        np.testing.assert_array_equal(archive["training"], training)
        assert np.isclose(archive["weights"].sum(), 1)
        assert tuple(archive["parameter_names"]) == ("x",)
    if method == "act-walk":
        # Dynesty reconstructs internal samplers from their input_kwargs.
        clone = seen["sample"]._new_from_template({"ndim": 1, "ncdim": 1})
        assert clone.sampler_kwargs["act_nact"] == 10


def test_act_chain_target_shortens_chain_independently_of_thinning(
    tmp_path, monkeypatch
):
    pytest.importorskip("bilby.core.sampler.dynesty3_utils")
    adapter = load_script("lvk_act_walk")
    walk = adapter.ConfigurableACTWalk
    monkeypatch.setattr(walk, "_calculate_act", staticmethod(lambda **kwargs: 4.0))
    # A deterministic always-accepted proposal isolates the stopping logic.
    monkeypatch.setattr(
        adapter, "_get_proposal_kwargs", lambda args: (["test"], {}, {"test": {}})
    )
    monkeypatch.setitem(adapter.proposal_funcs, "test", lambda u: np.array([0.5]))
    counts = []
    for target, thin in ((10, 2), (50, 2), (10, 1)):
        calls = []
        walk(act_nact=target, nact=thin)
        args = SimpleNamespace(
            u=np.array([0.5]),
            loglstar=-1.0,
            prior_transform=lambda u: 10 * u,
            loglikelihood=lambda v, calls=calls: calls.append(v.copy()) or 0.0,
            kwargs={"act": 1, "act_nact": target, "thin": thin, "maxmcmc": 1000},
        )
        walk.build_cache(args)
        cache = list(walk._cache)
        assert sum(state[3] for state in cache) == len(calls)
        assert sum(len(state[5]) for state in cache) == len(calls)
        assert all(state[2] > args.loglstar for state in cache)
        for state in cache:
            for item in state[5]:
                np.testing.assert_allclose(item.v, 10 * item.u)
        counts.append((len(calls), len(cache)))
    assert counts[0][0] < counts[1][0]
    assert counts[0][0] == counts[2][0]
    assert counts[0][1] < counts[2][1]


def test_act_cache_filters_new_contour_and_preserves_call_counts(monkeypatch):
    pytest.importorskip("bilby.core.sampler.dynesty3_utils")
    walk = load_script("lvk_act_walk").ConfigurableACTWalk
    walk(act_nact=10)
    walk._cache = [
        (np.array([0.1]), np.array([0.1]), 0.0, 13, {"act": 2, "accept": 5}, []),
        (np.array([0.9]), np.array([0.9]), 1.0, 0, {"act": 2, "accept": 5}, []),
    ]
    result = walk.sample(SimpleNamespace(loglstar=0.0, kwargs={}))
    assert result.logl == 1.0 and result.ncalls == 13
    assert result.tuning_info["remaining"] == 0


@pytest.mark.parametrize("training_source", ["rwalk", "pocomc"])
@pytest.mark.parametrize("adaptive_moves", [False, True])
def test_main_preserves_experiment_and_restores_walk_settings(
    tmp_path,
    monkeypatch,
    training_source,
    adaptive_moves,
):
    for name in ("injections.csv", "pp.prior"):
        (tmp_path / name).touch()
    outdir = tmp_path / "run"
    samples = np.random.default_rng(10).normal(size=(30, 2))
    model = SimpleNamespace(parameter_names=("x", "y"))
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
    monkeypatch.setattr(demo, "model_fingerprint", lambda *args: "model")

    def snapshot(outdir, stem, **info):
        info.update(index=9, fingerprint="model", seconds=1.0, n_likelihood_calls=30)
        np.savez(outdir / f"{stem}.npz", training=samples, parameter_names=("x", "y"))
        demo.write_json(outdir / f"{stem}.json", info)
        return samples, info

    def run_rough(model, priors, args, output, fingerprint):
        assert args.sample == "act-walk" and args.act_nact == 10
        return snapshot(
            output,
            "rough",
            nlive=args.nlive,
            sample=args.sample,
            nact=args.nact,
            act_nact=args.act_nact,
        )

    monkeypatch.setattr(demo, "run_rough", run_rough)
    if training_source == "pocomc":
        pocomc_dir = tmp_path / "outdir/seed_9/pocomc"
        pocomc_dir.mkdir(parents=True)
        for name in ("posterior_samples.txt", "evidence.txt"):
            (pocomc_dir / name).touch()
        monkeypatch.setattr(
            demo,
            "prepare_pocomc_training",
            lambda source, output, *args: snapshot(output, "training", source="pocomc"),
        )
    monkeypatch.setattr(
        demo.MorphImportance,
        "fit",
        lambda points, **kwargs: SimpleNamespace(metadata={}),
    )
    sampler_calls = []
    result = SimpleNamespace(
        termination_reason="dlogz",
        logz=-1.0,
        logzerr=0.1,
        n_likelihood_calls=10,
        dead_theta=samples,
        runtime_seconds=1.0,
        move_settings={"final_weights": {}, "morph_phase": {}},
        importance_diagnostics={},
        save=lambda path: None,
    )
    monkeypatch.setattr(
        demo,
        "NestedImportanceSampler",
        lambda **kwargs: (
            sampler_calls.append(kwargs) or SimpleNamespace(run=lambda **kw: result)
        ),
    )
    monkeypatch.setattr(demo, "save_equal_weight_posterior", lambda *args: samples)
    monkeypatch.setattr(demo, "save_importance_samples", lambda *args: samples)
    monkeypatch.setattr(demo, "save_early_importance_comparison", lambda *args: None)
    monkeypatch.setattr(demo, "save_corner_plots", lambda *args, **kwargs: None)
    monkeypatch.setattr(demo, "version", lambda _: "test")
    move_flags = (
        ["--move-weights", "0.8", "0", "0.2", "--move-adapt"] if adaptive_moves else []
    )
    expected_weights = (
        {"de": 0.8, "stretch": 0.0, "rwalk": 0.2}
        if adaptive_moves
        else demo.LOCAL_MOVE_WEIGHTS
    )
    assert (
        demo.main(
            [
                "9",
                "--analysis-dir",
                str(tmp_path),
                "--output-dir",
                str(outdir),
                "--nis-samps",
                training_source,
                "--sample",
                "act-walk",
                "--act-nact",
                "10",
                "--nis-nlive",
                "40",
                "--bw",
                "4",
                "--morph-phase",
                *move_flags,
            ]
        )
        == 0
    )
    settings = (outdir / "settings.json").read_bytes()
    report = json.loads((outdir / "summary.json").read_text())
    assert report["nis_samps"] == training_source
    assert report["nismo"]["bw"] == 4
    assert sampler_calls[0]["move_weights"] == expected_weights
    assert sampler_calls[0]["move_adapt"] is adaptive_moves
    assert report["nismo"]["move_weights"] == expected_weights
    assert report["nismo"]["move_adapt"] is adaptive_moves
    assert sampler_calls[0]["morph_phase"] is True
    assert sampler_calls[0]["nlive"] == 40
    if training_source == "rwalk":
        assert report["rough"]["act_nact"] == 10
    (outdir / "summary.json").unlink()
    monkeypatch.setattr(
        demo, "run_rough", lambda *args: pytest.fail("pilot reran on resume")
    )
    monkeypatch.setattr(
        demo,
        "prepare_pocomc_training",
        lambda *args: pytest.fail("pocoMC reloaded on resume"),
    )
    assert (
        demo.main(
            [
                "9",
                "--analysis-dir",
                str(tmp_path),
                "--output-dir",
                str(outdir),
                "--resume",
            ]
        )
        == 0
    )
    assert (outdir / "settings.json").read_bytes() == settings
    assert sampler_calls[1]["nlive"] == 40
    assert sampler_calls[1]["move_weights"] == expected_weights
    assert sampler_calls[1]["move_adapt"] is adaptive_moves


def test_early_plot_labels_act_walk_training(tmp_path, monkeypatch):
    np.savez(
        tmp_path / "rough.npz",
        samples=np.ones((3, 1)),
        weights=np.full(3, 1 / 3),
        parameter_names=["x"],
    )
    demo.write_json(tmp_path / "rough.json", {"sample": "act-walk"})
    monkeypatch.setattr(demo, "load_truth", lambda *args: {"x": 0.0})
    labels = []
    monkeypatch.setattr(
        demo,
        "save_importance_comparison",
        lambda *args, **kwargs: labels.append(kwargs["training_label"]),
    )
    demo.save_early_importance_comparison(
        tmp_path,
        tmp_path,
        tmp_path,
        9,
        ("x",),
        np.ones((4, 1)),
        "png",
    )
    assert labels == ["Rough act-walk posterior"]
