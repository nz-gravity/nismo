# NISMO 0.2 migration guide

The distribution and import name are both `nismo`. Version 0.2 replaces the 0.1
sampler API. For an old analysis, install `python -m pip install nismo==0.1.4`
in its own environment. For exact reproduction of experiments from the
pre-migration main branch, use commit `bc59ac7` with its original lockfile.
The [previous examples](../legacy/examples) and [benchmarks](../legacy/benchmarks)
use that implementation. The existing `analysis/` directory also targets the old API.

## Quick start

From this checkout, install with `python -m pip install -e .`. This example
uses a normalized Gaussian prior and likelihood. Its posterior is known, so
it also provides a check on the evidence calculation.

```python
import numpy as np
from nismo import GaussianProposal, Model, NestedImportanceSampler

prior = GaussianProposal([0.0], [[4.0]])
likelihood = GaussianProposal([1.0], [[1.0]])
posterior = GaussianProposal([0.8], [[0.8]])
model = Model(("x",), likelihood.log_prob, prior.log_prob)
result = NestedImportanceSampler(
    model=model, importance=posterior, nlive=64, seed=42
).run(dlogz=0.1, max_iterations=2000, print_progress=False)
np.testing.assert_allclose(result.logz, -0.5 * (np.log(10 * np.pi) + 0.2))
print(result.logz, result.logzerr, result.termination_reason)
```

For an unknown posterior, see the [Morph fit](../examples/gaussian_morph_nis.py)
and [study guide](../examples/README.md).

## Updating 0.1 programs

| 0.1 | 0.2 |
| --- | --- |
| `CallableModel` with vectorized callbacks | `Model(names, log_likelihood, log_prior)` with one vector in and one scalar out |
| `MorphProposal.fit` | `MorphImportance.fit(samples, parameter_names=names, seed=0)` |
| `NISMOSampler(importance_morph=q, n_live=n, rng=42, model=model)` | `NestedImportanceSampler(importance=q, nlive=n, seed=42, model=model)` |
| `run(progress=True)` | `run(print_progress=True)` |
| `result.success` | Check `result.termination_reason` for `dlogz` or `flat_log_psi` |
| `output_path` and run history files | `result.save(directory)` and `NISResult.load(directory)` |

The fixed beta=1 algorithm defaults to constrained differential evolution.
Set `move_weights` for stretch or random-walk mixtures. Previous proposal schemes,
tempering, parallel replacement queues and stopping policies have no direct
equivalent. Set `dlogz` explicitly when comparing results. See the
[methodology](../METHODOLOGY.md) for assumptions and limitations.

## Development snapshots

Replace `from morphnis import ...` with `from nismo import ...`. The existing
development `result.npz` formats 1 and 2 remain readable. Old public 0.1 run
histories require the original software. The shell CSV reader and LVK demo
plotters recognize the previous development label. New LVK commands use
`--nismo-seed` and write under `nismo/`. Keep historical files unchanged and
start fresh output directories when the sampler version or settings change.
