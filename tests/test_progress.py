import re
from types import SimpleNamespace

import numpy as np
import pytest

from nismo import (
    ConstrainedSamplingError,
    GaussianProposal,
    Model,
    NestedImportanceSampler,
)
from nismo.progress import RunProgress


def problem():
    prior = GaussianProposal([0.0], [[4.0]])
    likelihood = GaussianProposal([1.0], [[1.0]])
    return Model(("x",), likelihood.log_prob, prior.log_prob), prior


@pytest.mark.parametrize("morph_phase", [False, True])
def test_progress_reports_final_evidence_and_does_not_change_run(capsys, morph_phase):
    model, prior = problem()
    results = []
    for enabled in (True, False):
        results.append(
            NestedImportanceSampler(
                model=model,
                importance=prior,
                nlive=8,
                seed=12,
                morph_phase=morph_phase,
                morph_batch_size=12,
            ).run(max_iterations=3, dlogz=1e-12, print_progress=enabled)
        )
        output = capsys.readouterr().err
        if enabled:
            final = output.split("\r")[-1].strip()
            fields = dict(re.findall(r"(\w+)=(-?[\d.]+)", final))
            result = results[-1]
            assert float(fields["logZ"]) == pytest.approx(result.logz, abs=5e-7)
            assert float(fields["H"]) == pytest.approx(result.information, abs=5e-7)
            assert float(fields["remaining_logZ"]) == pytest.approx(
                np.logaddexp.reduce(result.final_live_log_weights), abs=5e-7
            )
            assert "max_iterations" in final
            assert output.endswith("\n")
        else:
            assert output == ""
    np.testing.assert_array_equal(results[0].samples, results[1].samples)
    np.testing.assert_array_equal(
        results[0].posterior_weights, results[1].posterior_weights
    )
    assert results[0].trace == results[1].trace
    assert results[0].n_likelihood_calls == results[1].n_likelihood_calls


@pytest.mark.parametrize("morph_phase", [False, True])
def test_initialization_reports_completed_samples(monkeypatch, capsys, morph_phase):
    clock = [0.0]
    monkeypatch.setattr("nismo.progress.perf_counter", lambda: clock[0])
    q = GaussianProposal([0.0], [[1.0]])

    def likelihood(theta):
        clock[0] += 1.0
        return 4.0

    sampler = NestedImportanceSampler(
        model=Model(("x",), likelihood, q.log_prob),
        importance=q,
        nlive=8,
        seed=2,
        morph_phase=morph_phase,
        morph_batch_size=12,
    )
    result = sampler.run()
    output = capsys.readouterr().err
    batch = "morph" if morph_phase else "live"
    total = 12 if morph_phase else 8
    for name, size in (("validation", 64), (batch, total)):
        counts = re.findall(rf"batch={name} \| evaluated=(\d+)/(\d+)", output)
        assert counts == [(str(i), str(size)) for i in range(size + 1)]
    assert result.niter == 0
    assert result.n_likelihood_calls == 64 + total


def test_initialization_throttles_but_always_shows_batch_boundaries(capsys):
    with RunProgress(True, interval=1e9) as progress:
        args = dict(total=3, batch="morph")
        progress.update_initialization(evaluated=0, **args)
        assert "evaluated=0/3" in capsys.readouterr().err
        progress.update_initialization(evaluated=1, **args)
        assert capsys.readouterr().err == ""
        progress.update_initialization(evaluated=3, **args)
        assert "evaluated=3/3" in capsys.readouterr().err
        progress.update_initialization(evaluated=0, total=8, batch="live")
        assert "batch=live | evaluated=0/8" in capsys.readouterr().err


def test_flat_integrand_prints_final_update_without_iterations(capsys):
    q = GaussianProposal([0.0], [[1.0]])
    model = Model(("x",), lambda x: 4.0, q.log_prob)
    result = NestedImportanceSampler(model=model, importance=q, nlive=8, seed=2).run()
    output = capsys.readouterr().err
    assert result.niter == 0
    assert "logZ=4.000000" in output
    assert "remaining_logZ=4.000000" in output
    assert "H=0.000000" in output
    assert "flat_log_psi" in output


def test_failed_run_closes_progress_and_preserves_exception(monkeypatch, capsys):
    model, prior = problem()

    def fail(**kwargs):
        raise ConstrainedSamplingError("test movement failure")

    monkeypatch.setattr("nismo.sampler.draw_constrained_de", fail)
    with pytest.raises(ConstrainedSamplingError, match="test movement failure"):
        NestedImportanceSampler(model=model, importance=prior, nlive=8, seed=2).run()
    output = capsys.readouterr().err
    assert output.endswith("\n")
    assert output.rstrip().endswith(
        "failed: ConstrainedSamplingError: test movement failure"
    )


def test_progress_throttles_and_handles_zero_mass(capsys):
    with RunProgress(True, interval=1e9) as progress:
        args = dict(
            dead=[], live=[SimpleNamespace(log_psi=-np.inf)], ncall=0, dlogz=0.1
        )
        progress.update(**args)
        assert "H=nan" in capsys.readouterr().err
        progress.update(**args)
        assert capsys.readouterr().err == ""
        progress.update(**args, status="test_complete")
        assert "test_complete" in capsys.readouterr().err


def test_dlogz_termination_is_shown(capsys):
    model, prior = problem()
    result = NestedImportanceSampler(
        model=model, importance=prior, nlive=8, seed=12
    ).run(dlogz=100, max_iterations=2)
    assert result.termination_reason == "dlogz"
    assert capsys.readouterr().err.strip().endswith("| dlogz")
