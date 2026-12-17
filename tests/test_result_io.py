import csv
import json
from dataclasses import fields

import numpy as np
import pytest

from nismo import EvaluatedPoint, NISResult, Replacement, RunTrace


def point(x, log_psi):
    return EvaluatedPoint(np.array([x]), log_psi - 2.0, -1.0, -3.0, log_psi)


def cached_result():
    live = [point(0, -2.0), point(1, -1.0), point(2, 0.0)]
    trace = RunTrace(("mass",))
    dead = [live[0]]
    replacement = Replacement(
        point=point(3, 0.5),
        start_index=1,
        start_theta=live[1].theta,
        n_proposed=1000,
        n_prior_rejected=100,
        n_constraint_passed=500,
        n_mh_accepted=200,
        squared_displacement=4.0,
        standardized_squared_displacement=2.0,
        likelihood_calls=900,
    )
    live[0] = replacement.point
    trace.record(dead=dead[0], replacement=replacement, live=live)
    return NISResult.from_points(
        parameter_names=("mass",),
        dead=dead,
        final_live=live,
        trace=trace,
        seed=123,
        n_likelihood_calls=903,
        n_prior_calls=1003,
        n_prior_rejected=100,
        runtime_seconds=0.5,
    )


def test_output_tables_and_authoritative_npz(tmp_path):
    result = cached_result()
    result.save(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {
        "summary.json",
        "dead_points.csv",
        "replacements.csv",
        "result.npz",
    }
    summary = json.loads((tmp_path / "summary.json").read_text())
    for key in (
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
        "runtime_seconds",
        "morph_description",
        "morph_version",
        "termination_reason",
    ):
        assert key in summary
    assert summary["niter"] == 1
    assert summary["nlive"] == 3
    for filename, expected in (
        ("dead_points.csv", result.trace.dead_columns),
        ("replacements.csv", result.trace.replacement_columns),
    ):
        with (tmp_path / filename).open(newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == expected
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["iteration"] == "1"
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        assert all(archive[name].dtype.kind != "O" for name in archive.files)
        np.testing.assert_array_equal(archive["dead_theta"], result.dead_theta)
    # Loading and recomputation must not depend on the human-readable files.
    for filename in ("summary.json", "dead_points.csv", "replacements.csv"):
        (tmp_path / filename).unlink()
    restored = NISResult.load(tmp_path)
    for field in fields(result):
        expected = getattr(result, field.name)
        actual = getattr(restored, field.name)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual == expected
    recomputed = restored.recompute()
    assert recomputed.logz == restored.logz
    assert recomputed.information == restored.information
    np.testing.assert_array_equal(
        recomputed.log_posterior_weights, restored.log_posterior_weights
    )


def test_replacement_fractions_and_post_replacement_live_stats():
    result = cached_result()
    row = result.trace.replacements[0]
    assert row["constraint_pass_fraction"] == 0.5
    assert row["mh_acceptance_fraction"] == 0.4
    assert row["overall_acceptance_fraction"] == 0.2
    assert row["start_theta_mass"] == 1
    assert row["replacement_theta_mass"] == 3
    assert row["live_logpsi_min"] == -1
    assert row["live_logpsi_max"] == 0.5
    assert row["live_logpsi_std"] == pytest.approx(np.std(result.final_live_log_psi))
    dead = result.trace.dead_points[0]
    assert dead["log_evidence_contribution"] == pytest.approx(
        result.dead_log_weights[0]
    )


def test_no_dead_points_still_exports_table_headers(tmp_path):
    result = NISResult.from_points(
        parameter_names=("x",),
        dead=[],
        final_live=[point(0, 0)],
        trace=RunTrace(("x",)),
    )
    result.save(tmp_path)
    assert (tmp_path / "dead_points.csv").read_text().startswith("iteration,theta_x,")
    assert (
        (tmp_path / "replacements.csv")
        .read_text()
        .startswith("iteration,start_live_index,")
    )
    loaded = NISResult.load(tmp_path)
    assert loaded.dead_theta.shape == (0, 1)
    assert loaded.trace.dead_points == loaded.trace.replacements == []


def test_missing_trace_is_rejected():
    with pytest.raises(ValueError, match="one dead"):
        NISResult.from_points(
            parameter_names=("x",),
            dead=[point(0, 0)],
            final_live=[point(1, 1)],
            trace=RunTrace(("x",)),
        )


def test_legacy_archive_can_be_loaded_and_resaved(tmp_path):
    result = cached_result()
    result.save(tmp_path)
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        legacy = {name: archive[name].copy() for name in archive.files}
    for name in (
        "dead_log_importance_ratio",
        "final_live_log_importance_ratio",
        "final_live_log_weights",
    ):
        legacy.pop(name)
    old_columns = [
        "iteration",
        "theta_mass",
        "log_likelihood",
        "log_prior",
        "log_q",
        "log_psi",
        "log_x",
        "log_delta_x",
        "log_evidence_contribution",
        "logz_dead",
        "logz_live_estimate",
        "remaining_dlogz",
    ]
    legacy["dead_points"] = legacy["dead_points"][old_columns]
    metadata = json.loads(legacy["metadata_json"].item())
    for name in ("importance", "importance_diagnostics", "max_iterations"):
        metadata.pop(name)
    legacy["metadata_json"] = np.array(json.dumps(metadata))
    legacy["format_version"] = np.array(1)
    np.savez_compressed(tmp_path / "result.npz", **legacy)
    restored = NISResult.load(tmp_path)
    assert restored.logz == result.logz
    np.testing.assert_array_equal(
        restored.dead_log_importance_ratio, result.dead_log_importance_ratio
    )
    restored.save(tmp_path / "resaved")
    assert NISResult.load(tmp_path / "resaved").logz == result.logz
