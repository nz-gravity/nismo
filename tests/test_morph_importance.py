from sys import version_info

import numpy as np
import pytest

from nismo import (
    Model,
    MorphImportance,
    NestedImportanceSampler,
)


@pytest.fixture(scope="module")
def fitted(morph_dependency):
    rng = np.random.default_rng(34)
    samples = rng.multivariate_normal(
        [1, -2, 3],
        [[1, 0.8, 0], [0.8, 1, 0], [0, 0, 2]],
        size=400,
    )
    return MorphImportance.fit(
        samples, parameter_names=("z", "a", "m"), seed=73
    ), samples


def test_morph_coordinates_metadata_and_reproducibility(fitted):
    q, training = fitted
    first = q.sample(13, np.random.default_rng(44))
    np.testing.assert_array_equal(first, q.sample(13, np.random.default_rng(44)))
    assert first.shape == (13, 3)
    assert q.sample(0, np.random.default_rng(0)).shape == (0, 3)
    assert q.log_prob(np.empty((0, 3))).shape == (0,)
    assert q.log_prob(first[0]).shape == ()
    np.testing.assert_allclose(q.log_prob(first), [q.log_prob(row) for row in first])
    # Nonalphabetical names and nonsquare batches catch hidden transposition/order bugs.
    np.testing.assert_allclose(q.log_prob(first), q._backend.logpdf(first.T))
    assert all(not np.any(np.all(training == row, axis=1)) for row in first)
    assert q.metadata["morph_version"] == (None if version_info < (3, 10) else "0.4.4")
    assert q.metadata["selected_groups"] == [["a", "z"]]
    assert q.metadata["single_parameters"] == ["m"]
    assert q.metadata["morph_configuration"]["shuffle_samples"] is False
    assert q.metadata["n_training_samples"] == 400
    assert q.diagnostics["n_validation_samples"] == 64
    assert set(q.diagnostics["log_q_training"]) == {
        "min",
        "median",
        "mean",
        "max",
        "std",
    }
    changed = q.metadata
    changed["parameter_names"][0] = "changed"
    assert q.parameter_names == ("z", "a", "m")


def test_morph_does_not_change_global_rng(fitted):
    q, _ = fitted
    before = np.random.get_state()
    q.sample(5, np.random.default_rng(4))
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_cached_scalar_density_matches_morph_including_tails(fitted):
    q, training = fitted
    draws = q.sample(200, np.random.default_rng(819))
    points = np.concatenate((training[:20], draws, draws * 20))
    expected = q._backend.logpdf(points.T)
    actual = np.array([q.log_prob(point) for point in points])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_cached_scalar_density_uses_actual_kde_weights_and_covariance():
    from types import SimpleNamespace

    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(73)
    data = rng.normal(size=(2, 70))
    data[1] = 0.999 * data[0] + 0.01 * data[1]
    pair = scipy_stats.gaussian_kde(data, weights=np.arange(1, 71))
    single = scipy_stats.gaussian_kde(rng.normal(size=43))
    backend = SimpleNamespace(
        group_kdes=[{"indices": [2, 0], "kde": pair}],
        single_kdes={"b": {"index": 1, "kde": single}},
    )
    q = MorphImportance(backend, ("a", "b", "c"), {}, None)
    for point in rng.normal(size=(30, 3)):
        expected = pair.logpdf(point[[2, 0]])[0] + single.logpdf(point[[1]])[0]
        assert q.log_prob(point) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_morph_fit_is_reproducible_and_does_not_mutate_training(fitted):
    q, training = fitted
    before = training.copy()
    refit = MorphImportance.fit(training, parameter_names=q.parameter_names, seed=73)
    np.testing.assert_array_equal(training, before)
    np.testing.assert_array_equal(
        refit.sample(17, np.random.default_rng(9)),
        q.sample(17, np.random.default_rng(9)),
    )
    assert refit.metadata == q.metadata


def test_default_thinning_caps_fit_at_1000_evenly_spaced_rows(morph_dependency):
    training = np.linspace(-3, 3, 2501)[:, None]
    original = training.copy()
    q = MorphImportance.fit(training, parameter_names=("x",))
    expected = training[np.linspace(0, len(training) - 1, 1000, dtype=int)]
    np.testing.assert_array_equal(
        q._backend.single_kdes["x"]["kde"].dataset.T, expected
    )
    np.testing.assert_array_equal(training, original)
    assert q.metadata["n_input_samples"] == 2501
    assert q.metadata["n_training_samples"] == 1000
    assert q.metadata["thin"] is None
    assert q.metadata["training_sample_cap"] == 1000
    assert q.diagnostics["n_training_samples"] == 1000


def test_explicit_thinning_uses_stride_without_automatic_cap(morph_dependency):
    training = np.linspace(-3, 3, 2101)[:, None]
    q = MorphImportance.fit(training, parameter_names=("x",), thin=2)
    np.testing.assert_array_equal(
        q._backend.single_kdes["x"]["kde"].dataset.T, training[::2]
    )
    assert q.metadata["n_training_samples"] == 1051
    assert q.metadata["thin"] == 2
    assert q.metadata["training_sample_cap"] is None
    for bad in (True, 0, -1, 1.5, "2"):
        with pytest.raises(ValueError, match="thin"):
            MorphImportance.fit(training, parameter_names=("x",), thin=bad)
    with pytest.raises(ValueError, match="fewer than 3"):
        MorphImportance.fit(training[:5], parameter_names=("x",), thin=3)


@pytest.mark.parametrize("ndim, cap", [(15, 1000), (60, 629), (100, 300), (120, 300)])
def test_default_training_cap_decreases_with_dimension(ndim, cap, morph_dependency):
    training = np.random.default_rng(872).normal(size=(1101, ndim))
    names = tuple(f"x{i}" for i in range(ndim))
    q = MorphImportance.fit(training, parameter_names=names)
    expected = training[np.linspace(0, len(training) - 1, cap, dtype=int)]
    assert q.metadata["training_sample_cap"] == cap
    assert q.metadata["n_training_samples"] == cap
    assert q.metadata["n_input_samples"] == len(training)
    for block in q._backend.group_kdes:
        np.testing.assert_array_equal(
            block["kde"].dataset.T, expected[:, block["indices"]]
        )
    for block in q._backend.single_kdes.values():
        np.testing.assert_array_equal(
            block["kde"].dataset.T, expected[:, [block["index"]]]
        )


def test_morph_sample_density_moments_match_normalized_kde_factors(fitted):
    q, training = fitted
    draws = q.sample(18000, np.random.default_rng(17))
    expected_cov = np.zeros((3, 3))
    for entry in q._backend.group_kdes:
        idx = list(entry["indices"])
        expected_cov[np.ix_(idx, idx)] = (
            np.cov(training[:, idx], rowvar=False, ddof=0) + entry["kde"].covariance
        )
    for info in q._backend.single_kdes.values():
        i = info["index"]
        expected_cov[i, i] = training[:, i].var() + info["kde"].covariance.item()
    np.testing.assert_allclose(draws.mean(axis=0), training.mean(axis=0), atol=0.06)
    np.testing.assert_allclose(np.cov(draws, rowvar=False), expected_cov, atol=0.1)
    assert np.corrcoef(draws[:, :2], rowvar=False)[0, 1] > 0.65


def test_morph_1d_density_integrates_to_one(morph_dependency):
    q = MorphImportance.fit(np.linspace(-2, 2, 80)[:, None], parameter_names=("x",))
    grid = np.linspace(-10, 10, 10001)
    integral = np.exp(q.log_prob(grid[:, None])).sum() * (grid[1] - grid[0])
    assert integral == pytest.approx(1, abs=1e-8)


def test_bandwidth_scale_widens_kernels_and_keeps_density_normalized(morph_dependency):
    samples = np.linspace(-2, 2, 80)[:, None]
    ordinary = MorphImportance.fit(samples, parameter_names=("x",))
    wide = MorphImportance.fit(samples, parameter_names=("x",), bandwidth_scale=2.0)
    ordinary_kde = ordinary._backend.single_kdes["x"]["kde"]
    wide_kde = wide._backend.single_kdes["x"]["kde"]
    assert wide_kde.factor == pytest.approx(2 * ordinary_kde.factor)
    grid = np.linspace(-15, 15, 15001)
    integral = np.exp(wide.log_prob(grid[:, None])).sum() * (grid[1] - grid[0])
    assert integral == pytest.approx(1, abs=1e-8)
    draws = wide.sample(20, np.random.default_rng(5))
    np.testing.assert_allclose(wide.log_prob(draws), wide._backend.logpdf(draws.T))
    assert wide.metadata["bandwidth_scale"] == 2.0
    with pytest.raises(ValueError, match="bandwidth_scale"):
        MorphImportance.fit(samples, parameter_names=("x",), bandwidth_scale=0)


def test_fixed_bandwidth_scalar_and_per_parameter_array(fitted):
    _, samples = fitted
    names = ("z", "a", "m")
    scalar = MorphImportance.fit(samples, parameter_names=names, seed=73, bw=0.5)
    per_parameter = MorphImportance.fit(
        samples, parameter_names=names, seed=73, bw=np.array([0.2, 0.8, 0.6])
    )
    assert scalar._backend.group_kdes[0]["kde"].factor == pytest.approx(0.5)
    assert scalar._backend.single_kdes["m"]["kde"].factor == pytest.approx(0.5)
    assert per_parameter._backend.group_kdes[0]["kde"].factor == pytest.approx(0.4)
    assert per_parameter._backend.single_kdes["m"]["kde"].factor == pytest.approx(0.6)
    assert scalar.metadata["bw"] == 0.5
    assert per_parameter.metadata["bw"] == [0.2, 0.8, 0.6]
    assert per_parameter.metadata["morph_configuration"]["kde_bw"] == {
        "z": 0.2,
        "a": 0.8,
        "m": 0.6,
    }
    draws = per_parameter.sample(20, np.random.default_rng(5))
    np.testing.assert_allclose(
        per_parameter.log_prob(draws), per_parameter._backend.logpdf(draws.T)
    )


@pytest.mark.parametrize(
    "bw",
    [
        0,
        -0.1,
        np.inf,
        np.nan,
        True,
        "0.5",
        [],
        [0.2, 0.4],
        [0.2, np.nan, 0.6],
        [[0.2, 0.4, 0.6]],
    ],
)
def test_fixed_bandwidth_rejects_invalid_values(bw):
    samples = np.random.default_rng(4).normal(size=(30, 3))
    with pytest.raises(ValueError, match="bw"):
        MorphImportance.fit(samples, parameter_names=("x", "y", "z"), bw=bw)


def test_fixed_bandwidth_cannot_be_scaled():
    samples = np.linspace(-2, 2, 30)[:, None]
    with pytest.raises(ValueError, match="bw and bandwidth_scale"):
        MorphImportance.fit(
            samples, parameter_names=("x",), bw=0.5, bandwidth_scale=2.0
        )


@pytest.mark.parametrize("ndim", [3, 15])
def test_python39_morph_matches_morphz_proposals(ndim, monkeypatch):
    if version_info < (3, 10):
        pytest.skip("Comparing backends requires MorphZ 0.4.4 on Python 3.10+")
    pytest.importorskip("morphZ")
    from nismo import importance

    names = tuple(f"p{index:02}" for index in reversed(range(ndim)))
    training = np.random.default_rng(23).normal(size=(350, ndim))
    training[:, 1::2] += training[:, : ndim - 1 : 2]
    bw_settings = (
        {"bandwidth_scale": 1.2} if ndim == 3 else {"bw": np.linspace(0.2, 0.6, ndim)}
    )
    options = dict(parameter_names=names, seed=93, thin=1, **bw_settings)
    morphz = MorphImportance.fit(training, **options)
    monkeypatch.setattr(importance, "version_info", (3, 9, 18))
    scipy = MorphImportance.fit(training, **options)
    assert scipy.metadata["morph_configuration"]["class"] == "SciPyMorphGroup"
    assert scipy.metadata["selected_groups"] == morphz.metadata["selected_groups"]
    assert scipy.metadata["single_parameters"] == morphz.metadata["single_parameters"]
    draws = morphz.sample(19, np.random.default_rng(21))
    np.testing.assert_allclose(
        scipy.sample(19, np.random.default_rng(21)), draws, rtol=1e-12, atol=1e-12
    )
    points = np.concatenate((draws, 20 * draws))
    np.testing.assert_allclose(
        scipy.log_prob(points), morphz.log_prob(points), rtol=1e-12, atol=1e-12
    )


def test_morph_support_leakage_is_handled_by_sampler(morph_dependency):
    training = np.linspace(0, 1, 100)[:, None]

    def domain(theta):
        return 0 <= theta[0] <= 1

    q = MorphImportance.fit(training, parameter_names=("x",), in_domain=domain)
    draws = q.sample(2000, np.random.default_rng(9))
    assert np.any((draws < 0) | (draws > 1))  # No hidden clipping/truncation.
    assert np.all(np.isfinite(q.log_prob(draws)))
    model = Model(("x",), lambda x: 0.0, lambda x: 0.0 if domain(x) else -np.inf)
    result = NestedImportanceSampler(model=model, importance=q, nlive=32, seed=9).run(
        print_progress=False
    )
    assert result.n_prior_rejected > 0
    assert np.isfinite(result.logz)
    posterior = result.resample_posterior(100, seed=1)
    assert np.all((posterior >= 0) & (posterior <= 1))


@pytest.mark.parametrize(
    "samples,names",
    [
        ([[1], [2]], ("x",)),
        ([[1], [2], [np.nan]], ("x",)),
        ([[1, 2], [2, 3], [4, 5]], ("x",)),
        ([[1, 2], [2, 3], [4, 5]], ("x", "x")),
    ],
)
def test_invalid_morph_training(samples, names):
    with pytest.raises(ValueError):
        MorphImportance.fit(samples, parameter_names=names)


@pytest.mark.statistical
def test_morph_fitted_gaussian_nis(tmp_path, morph_dependency):
    from nismo import GaussianProposal, NISResult

    prior = GaussianProposal([0], [[4]])
    likelihood = GaussianProposal([1], [[1]])
    posterior = GaussianProposal([0.8], [[0.8]])
    training = posterior.sample(256, np.random.default_rng(101))
    q = MorphImportance.fit(training, parameter_names=("x",), seed=1)
    result = NestedImportanceSampler(
        model=Model(("x",), likelihood.log_prob, prior.log_prob),
        importance=q,
        nlive=48,
        seed=26,
    ).run(dlogz=0.1, max_iterations=1000)
    exact = -0.5 * (np.log(2 * np.pi * 5) + 0.2)
    assert result.termination_reason == "dlogz"
    assert result.logz == pytest.approx(exact, abs=0.15)
    assert result.posterior_weights @ result.samples[:, 0] == pytest.approx(
        0.8, abs=0.25
    )
    assert all(not np.any(np.all(training == row, axis=1)) for row in result.samples)
    assert result.importance["importance_type"] == "Morph"
    assert result.importance_diagnostics["initial_live_logpsi_std"] > 0
    assert result.importance_diagnostics["n_support_leaks"] == 0
    result.save(tmp_path)
    restored = NISResult.load(tmp_path)
    assert restored.importance_diagnostics == result.importance_diagnostics
    np.testing.assert_array_equal(
        restored.dead_log_importance_ratio, result.dead_log_importance_ratio
    )
