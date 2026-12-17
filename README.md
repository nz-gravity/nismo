# NISMO

**Version 0.2 changes the public API.** See the [migration guide and quick start](docs/index.md) and [studies, benchmarks and notebooks](examples/README.md).

A small Python implementation of nested importance sampling with a fixed,
normalized importance density `q` and `beta = 1`.

Implemented:

- `Model`, the `Proposal` protocol, and a normalized `GaussianProposal` for tests.
- `MorphImportance.fit`, a validated adapter to MorphZ's normalized KDE groups.
- `NestedImportanceSampler`, the fixed-live driver with constrained DE replacements.
- A prior-first `Evaluator` with cached `EvaluatedPoint` values and call counters.
- A single frozen-live-bank Differential Evolution constrained walk.
- A weighted DE/stretch/rwalk mixture with fixed-length walks and per-move diagnostics.
- An internal exact rejection oracle for independent validation.
- Deterministic expected NS volumes, stable log-space quadrature, posterior
  weights, information relative to `q`, and the usual NS error estimate.
- `Replacement`, `RunTrace`, and `NISResult`, including the required dead-point
  and replacement tables and lossless NPZ export/reload.

Examples include a Morph-fitted Gaussian, a physical-coordinate Gaussian-shell test,
and an LVK injection demo using the public sampler. Tempering, refitting, parallel
replacements, and checkpoint/restart are future work. The existing standalone
Gaussian-proposal shell benchmark is retained separately.

## Install and test

Requires Python 3.9 or later. NumPy is the only core runtime dependency.
The optional Morph extra uses MorphZ 0.4.4 on Python 3.10 and later, and the
bundled SciPy implementation of the same pairwise KDE proposal on Python 3.9.
From an activated Conda environment, install with `python -m pip install -e '.[morph]'`.
The repository lockfile `uv.lock`
records exact dependency versions and should be committed to version control.

```console
python -m pip install --user uv
python -m uv sync --locked --extra dev
python -m uv run --locked --extra dev python -m pytest
```

These commands install the editable project plus its test, Morph, and benchmark
extras into `.venv`. No environment activation is needed. `python -m uv` also
works when the uv executable is not on PATH; if it is, you can use `uv` directly.
For a minimal test environment, replace `--extra dev` with `--extra test`.
After intentionally changing dependencies in `pyproject.toml`, run
`python -m uv lock` and sync again.

For just the fast deterministic checks:
`python -m uv run --locked --extra dev python -m pytest -m "not statistical"`.
The complete suite also runs independent constrained DE chains against direct
rejection draws. These tests check means, variances, and quantiles using fixed
seeds and conservative sampling-error bounds. They take longer and are
statistical checks, not proofs of convergence for arbitrary models.

The LVK injection demo requires Python 3.10 or later and Linux or macOS because
the locked LALSuite release has no Windows wheel. From the repository root:

```console
python -m uv sync --locked --extra lvk --extra morph
python -m uv run --locked --extra lvk --extra morph python examples/lvk_injection.py --reference-profile fast
```

Use `--mode reference` for Bilby-Dynesty alone or `--mode nis` for the cheap
Dynesty training run followed by nismo. The nismo stage uses a DE/stretch
move mixture of 0.8/0.2 with adaptive DE.

For the eight-parameter PP injection campaign that starts from a saved Dynesty
posterior, use [the LVK PP comparison](examples/lvk/README.md). It uses the same
DE/stretch and adaptive DE settings.

## Complete Morph-NIS run

```python
from nismo import Model, MorphImportance, NestedImportanceSampler

# Posterior rows are (n_samples, ndim), in exactly parameter_names order.
model = Model(parameter_names, log_likelihood, log_prior)
importance = MorphImportance.fit(
    posterior_samples,
    parameter_names=parameter_names,
    seed=0,
)
result = NestedImportanceSampler(
    model=model,
    importance=importance,
    nlive=500,
    seed=1234,
).run(dlogz=0.1, max_iterations=100_000)
print(result.logz, result.logzerr, result.termination_reason)
result.save("out/my_run")
weighted_samples = result.samples
weights = result.posterior_weights
equal_weight_samples = result.resample_posterior(2000, seed=42)
```

Live updates are enabled by default, including in the three example notebooks:

```python
result = sampler.run(dlogz=0.1, max_iterations=100_000, print_progress=True)
```

During initialization, the line shows `batch=validation`, followed by `batch=live`
or `batch=morph`, with `evaluated=123/1000` counting completed samples out of that
batch's total (including samples rejected by the prior). Updates refresh at most
twice per second, with each batch's start and completion always shown.
The line then refreshes after completed replacements, at most twice per second, and
always prints a final status. `logZ` includes accumulated dead and estimated
remaining live evidence. `remaining_logZ = log(X * mean(psi_live))` is the
remaining evidence estimate; `dlogZ = log(1 + Z_live/Z_dead)` is the stopping
quantity. `H` uses the same dead-plus-live posterior weights as the final result
and measures information relative to `q` (draft Eq. 11). These are provisional
estimates during the run. The display uses cached values only. Set
`print_progress=False` for silent operation. Failures end the line with an error;
`max_iterations` is reported explicitly when the tolerance was not reached.

Run the self-contained unbounded Gaussian example:

```console
python -m uv run --locked --extra morph python examples/gaussian_morph_nis.py
```

On Python 3.10 and later, the adapter fits `morphZ.Morph_Group(data, param_names=..., n_order=2,
kde_bw="silverman", top_k_greedy=1, shuffle_samples=False, random_state=seed,
param_tc=None, verbose=False)`. Groups are selected in memory. Disabling column
shuffling preserves posterior correlations. By default, `MorphImportance.fit`
uses evenly spaced training rows with a cap of 1,000 at 15 dimensions or fewer,
decreasing linearly to 300 at 100 dimensions or more (629 at 60 dimensions).
Pass `thin=1` to use every row, or a larger integer to use every `thin`-th row
without the automatic cap. Metadata records the applied `training_sample_cap`.
To set a fixed KDE bandwidth factor, pass `bw=0.5` for every block or
`bw=np.array([0.2, 0.8, 0.6])` for one value per parameter in
`parameter_names` order. MorphZ uses the geometric mean of the values in each
selected group. `bw` and a nondefault `bandwidth_scale` cannot be combined;
without `bw`, `bandwidth_scale` multiplies the Silverman factor.
Metadata records both input and fitted row counts. Sampling calls
`resample(n, random_state=...)` with an integer from the supplied RNG and
preserves NumPy's global RNG state. Batch density evaluation calls
`logpdf(theta.T)`: this adapts the actual 0.4.4 batch convention, which differs
from its docstring. Scalar density evaluation stacks cached fitted KDE data,
weights and Cholesky factors, evaluating the same normalized Gaussian mixtures
without a separate SciPy call per block. It is checked against Morph's evaluator
at fit validation and in central/tail regression tests. Only this adapter knows
MorphZ internals; the driver uses `sample`/`log_prob`.

`q` is a product of normalized Gaussian KDEs over disjoint parameter blocks.
Sampling and density evaluation use the same fitted factors, with no clipping,
rejection, truncation, or normalization estimate. The supported coordinates are
identity coordinates in **R^ndim**, shared by training data and model densities.
The importance density must cover the target support. Model callbacks, training rows,
and returned samples stay in the original parameter coordinates. The examples
do not remap parameters or add Jacobians to the prior or likelihood.

Gaussian KDE draws may fall outside bounded priors. Such points receive
`log_psi = -inf` without evaluating the likelihood. Validation does not abort;
initial zero-density points are replaced by independent rejection draws before
DE nesting. Ordinary DE proposals outside the prior are rejected automatically.
The optional `in_domain` predicate is available for explicit inspection through
`in_domain`/`check_domain`; fitting and sampling do not enforce it.

The proposal remains the original normalized, untruncated KDE. If `k` of `N`
initial live draws have zero target density, their zero-weight plateau leaves
estimated q-volume `(N-k)/N`; positive levels then use standard exponential
shrinkage. This avoids silently treating the prior-conditioned proposal as
normalized. An entirely zero-density initial live set still fails, and rejection
replacement has a finite proposal budget. The usual `sqrt(H/N)` error estimate
remains approximate, including for this initial mass estimate.

Fit validation checks finite shapes/densities, RNG replay and scalar/batch
agreement. The driver repeats these checks and draws a separate live set.
Training rows never enter the live set directly. Nested weights use
`log_volume + log_psi` exactly once, including `X_final/nlive` per final point;
there is no further `pi/q` correction.

## One constrained replacement

```python
import numpy as np
from nismo import Evaluator, GaussianProposal, Model, draw_constrained_de
from nismo.constrained import draw_constrained_rejection

rng = np.random.default_rng(1234)
q = GaussianProposal(np.zeros(2), np.eye(2))
model = Model(
    parameter_names=("x", "y"),
    log_prior=lambda theta: float(q.log_prob(theta)),
    log_likelihood=lambda theta: float(theta[0]),
)
evaluate = Evaluator(model, q)

# Here log_psi = x. Build a test live set with one point at threshold zero.
live = [evaluate([0.0, 0.0])]
live += [
    draw_constrained_rejection(threshold=0.0, evaluate=evaluate, rng=rng)
    for _ in range(64)
]
replacement = draw_constrained_de(
    live=live,
    worst=0,
    threshold=0.0,
    evaluate=evaluate,
    rng=rng,
)
assert replacement.point.log_psi > 0.0
print(replacement.n_mh_accepted, replacement.standardized_squared_displacement)
```

## Scientific choices and assumptions

For `beta = 1`, `log_psi = log_likelihood + log_prior - log_q` and the
constrained target is `q(theta) I[log_psi > threshold]`. Other beta values raise
`NotImplementedError`. `q` must be normalized, fixed, in the same coordinates
and parameter order as the model, and cover its target support.

**Chain length correction approved during implementation:** the original brief
asked for stopping at a fixed number of accepted moves. This observes the jump
chain, whose invariant density is proportional to target density times escape
probability, and generally biases the returned points. See Proposition 5 of
[Rosenthal et al., Jump Markov chains and rejection-free Metropolis algorithms](https://probability.ca/jeff/ftpdir/rejectionfreepub.pdf).
By default, each walk performs `5 * max(60, 2 * ndim)` proposal attempts,
including rejections, then requires at least five accepted moves by default.
The configurable hard lower limit remains one.
The default proposal scale is `2.38 / sqrt(2 * ndim)`.

Tune DE directly in the sampler constructor:

```python
sampler = NestedImportanceSampler(
    model=model,
    importance=importance,
    nlive=500,
    seed=42,
    de_n_steps=3000,
    de_min_accepted=1,
    de_gamma=None,
    de_jitter=1e-6,
)
result = sampler.run()
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `de_n_steps` | `None`: `5 * max(60, 2*ndim)` | Fixed proposal attempts per replacement, including rejections |
| `de_min_accepted` | `None`: `5` | Positive minimum accepted moves checked after the full walk; zero is invalid |
| `de_gamma` | `None`: `2.38 / sqrt(2*ndim)` | Positive absolute multiplier of the DE difference vector |
| `de_jitter` | `1e-6` | Nonnegative multiplier of each survivor-coordinate standard deviation |

Defaults resolve independently: lowering `de_min_accepted` does not shorten the
walk. `de_min_accepted` cannot exceed `de_n_steps`. Numerical jitter floors remain
active even at zero jitter. Every walk runs its planned length without extension
or early stopping. Failed walks can trigger bounded recovery attempts with a
different live start. Adaptive tuning changes subsequent walks. Initial zero-density replacements
use independent rejection and are unaffected by these DE settings.

`result.de_settings` and saved result metadata contain both requested and
resolved values. For standalone kernel calls, pass
`de=DESettings(n_steps=3000, min_accepted=1, gamma=None, jitter=1e-6)` to
`draw_constrained_de`; `DESettings` is available from `nismo`.

### Mixing DE, stretch, and rwalk moves

Select a move independently at **each proposal attempt** within the replacement
walk. DE remains the default when `move_weights` is omitted. For a DE-dominated
three-move mixture, start with:

```python
sampler = NestedImportanceSampler(
    model=model,
    importance=importance,
    nlive=100,
    seed=42,
    move_weights={"de": 0.7, "stretch": 0.2, "rwalk": 0.1},
    stretch_scale=1.5,
    rwalk_scale=1.0,
    rwalk_adapt=True,
    rwalk_target_acceptance=0.25,
    walk_n_steps=300,
    walk_min_accepted=1,
    de_retries=0,
)
result = sampler.run()
```

Weights are finite, nonnegative relative weights, normalized internally; at
least one must be positive. Missing entries and zero weights disable a move.
`MoveWeights(de=7, stretch=2, rwalk=1)` is equivalent to the dictionary above.
`walk_n_steps` and `walk_min_accepted` are aliases for `de_n_steps` and
`de_min_accepted`; supply only one spelling of each. Their counts include
all enabled move types. Existing dimension-based defaults still apply if omitted.
The 70/20/10 split is a starting configuration, not an empirically optimal choice.

`rwalk` draws an independent standard normal for each coordinate and proposes
`theta_new = theta + rwalk_scale * survivor_std * normal`. The per-coordinate
spread is frozen for the entire walk; no dense proposal covariance or Cholesky
factor is formed. The proposal is symmetric, so its Hastings correction is zero.
Numerical floors on the survivor spread keep collapsed coordinates movable.
The same strict constraint and `q` Metropolis check apply as for DE.

When `rwalk_adapt=True` (the default), its scale changes **between successful
walks**, using only rwalk proposals and accepted moves. The target acceptance is
`rwalk_target_acceptance=0.25`; the scale changes by at most about 28% per update
and stays within 0.05 to 20 times its initial value. A walk with no rwalk
proposals makes no acceptance-based update. Retry attempts can halve the scale
after a failed walk, with the same lower bound. Set `rwalk_adapt=False` for a
fixed scale.
`result.move_settings` records the initial and final scales, the adaptation
history, and per-move counts. For rwalk-enabled runs, standardized displacement
uses a diagonal metric to avoid the dense covariance solve used by older walks.

Set `move_adapt=True` to adjust the DE/rwalk split between completed walks;
both moves must have positive initial weights. The score is the sum of accepted
squared jumps in survivor-standard-deviation units, capped at `4 * ndim` per
jump, divided by proposal attempts for that move. If one move's smoothed score
exceeds the other's by 25%, its share of the DE/rwalk weight rises by 0.1 for
the next walk. Stretch's share stays fixed, and each local move retains an
exploration floor. Selection weights stay fixed throughout each walk and its
retries. `move_settings["weight_history"]` records scores and weight changes;
`final_weights` reports the final mix. The score is a movement heuristic, not a
guarantee of independent constrained draws.

Stretch uses `theta_new = partner + z * (theta - partner)`, with density
`g(z) proportional to z**(-1/2)` on `[1/a, a]`, where `a=stretch_scale > 1`.
After the strict pseudo-likelihood constraint passes, its log acceptance ratio
is `min(0, log_q_new - log_q_old + (ndim - 1) * log(z))`.
DE uses the same target with zero Hastings correction.

When stretch is enabled, the fixed complementary bank excludes the original
starting survivor and the discarded point. DE donors and stretch partners come
from this bank; DE jitter geometry is also frozen from it. A DE/stretch mixture
requires at least four live points. Pure stretch (`{"stretch": 1}`) requires
the complementary partners themselves to span the parameter space, including
`nlive >= ndim + 3`. Otherwise it can be confined to a subspace or one side of
the partners' hyperplane. DE-only runs retain their original bank and
random-number sequence. These are single-walker replacement walks; there is no
split-ensemble evolution or parallel walker update.

The move formulas and weighted-selection design follow the
[nismo ensemble walker](https://github.com/nz-gravity/nismo/blob/bc59ac7/src/nismo/mcmc.py)
and the [Goodman--Weare stretch move](https://msp.org/camcos/2010/5-1/camcos-v5-n1-p04-p.pdf).
No nismo or emcee dependency is required.

With `de_adapt=True`, DE's own acceptance rate controls gamma, while pooled
acceptance controls the next walk's length. A walk with no DE proposals does
not update gamma. Stretch scale remains fixed; weights remain fixed unless
`move_adapt=True`. Both remain fixed within a walk and its recovery attempts;
`de_retries` and `de_max_steps` govern the entire walk. Recovery still carries
the selection-bias limitation described below.

`result.move_settings` records requested and normalized weights, stretch scale,
and a `history` of per-replacement `moves`. Each move records `n_proposed`,
`n_prior_rejected`, `n_constraint_passed`, `n_mh_accepted`, and `likelihood_calls`.
Counts include failed recovery attempts and sum to the corresponding replacement
table totals. Initial independent zero-density rejection replacements have no
move-history entry. Mixed per-attempt counters are also recorded in
`result.de_settings["recovery"]["attempts"]`. The metadata is preserved in
`summary.json` and the authoritative NPZ; older results load with empty
`move_settings`. Total displacement remains in the replacement table.

For standalone walks, use `draw_constrained_mixture(..., move_weights=...,
stretch_scale=1.5, rwalk_scale=1.0,
de=DESettings(n_steps=300, min_accepted=1))`; its returned
`Replacement.move_stats` holds the per-move counters, including on movement
failure through `ConstrainedSamplingError.replacement`.

### One-time Morph proposal phase

Enable a pre-evaluated pool before the DE/stretch walks with two arguments:

```python
sampler = NestedImportanceSampler(
    model=model,
    importance=importance,
    nlive=250,
    seed=42,
    morph_phase=True,
    morph_batch_size=20_000,
    move_weights={"de": 0.8, "stretch": 0.2},
    de_adapt=True,
)
```

`morph_phase=False` is the default. `morph_batch_size=1000` is the default
pool size; it must be a positive integer and, when enabled, at least `nlive`.
The size includes the initial live set: the sampler draws the whole pool once,
evaluates it through the prior-first evaluator, randomly selects `nlive` points,
and retains the rest in random order. Validation draws remain separate.

At each iteration, the first unused proposal strictly above the current
`log_psi = log_likelihood + log_prior - log_q` threshold replaces the worst
live point. Failed proposals are discarded; passing proposals need no MH test.
The pool is never sorted by likelihood, reused, or refilled. Random consumption
preserves ordinary rejection sampling and the existing fixed-live volume weights.
Each accepted proposal completes one NS iteration without a new likelihood call
or a local walk. The upfront batch cost is included in the total likelihood count.

When the pool is exhausted, the sampler permanently switches to the configured
DE/stretch walks (DE-only if `move_weights` is omitted). Normal stopping rules
still apply, so a converged run can leave unused proposals. Initial zero-density
points use the pool first, then the existing zero-plateau rejection handling.
The pool does not train the DE adaptation controller.

`result.move_settings["morph_phase"]` records generated, initial-live, consumed,
accepted, rejected, prior-rejected and unused counts, upfront likelihood calls,
and the first fallback iteration (`switch_iteration`, or `None` if never used).
Generated = initial-live + consumed + unused; consumed = accepted + rejected.
`move_settings["history"]` records each replacement source and its pool usage.
Pool replacements have `start_live_index=-1`, zero MH accepts, zero standardized
walk displacement, and zero incremental likelihood calls. Cached rejections
before a fallback are included in that replacement's proposal counts.

Morph is no longer a move-weight option. Replace `move_weights={"morph": ...}`
and the old `morph_adapt`, `morph_local_weights`, `morph_min_attempts`,
`morph_window_attempts`, and `morph_disable_below` controls with the phase above.

### Adapting walk length and DE scale

Enable adaptation directly on the sampler:

```python
sampler = NestedImportanceSampler(
    model=model,
    importance=importance,
    nlive=50,
    seed=42,
    de_adapt=True,
    de_n_steps=3000,
    de_min_accepted=1,
    de_target_acceptance=0.2,
    de_max_steps=30000,
)
```

Adaptive mode changes gamma and the proposal budget **between completed DE
walks**, using actual accepted moves divided by all proposal attempts. Gamma,
jitter and the survivor bank remain fixed throughout each individual walk. Low smoothed
acceptance reduces gamma and can increase the next budget; high acceptance can
increase gamma and reduce the budget. The acceptance statistic uses an exponential
moving average with weight 0.2 for the latest walk. The target rate is a tuning
heuristic, not evidence that mixing is adequate.

- `de_adapt=False` disables tuning. In either mode, an omitted
  `de_min_accepted` resolves to 5; explicit values must be positive.
- `de_target_acceptance=0.2` controls scale adjustment and must lie in (0, 1).
- `de_max_steps=None` resolves to ten times the initial proposal budget. An
  explicit maximum must be at least the initial budget.
- Gamma stays within 0.05 to 2 times its initial value and changes by at most
  a factor of `exp(0.25)` per walk. Jitter stays fixed.
- The desired next length is `1.5 * max(20, 2*ndim, min_accepted) / smoothed_rate`,
  with a rate floor of `1e-6`. Length increases by at most 25 percent or decreases
  by at most 20 percent relative to the preceding walk, bounded by the initial
  and maximum budgets. The desired move count is a tuning target, not a hard
  acceptance requirement.
- `result.de_settings["history"]` records settings used, acceptance, constraint
  passes, displacement, and the next settings for each completed DE walk.
  `planned_n_steps` and `n_steps` are equal for completed fixed-length walks.

Initial zero-density rejection draws do not train the controller. Adaptive DE
remains an approximate constrained sampler: settings inferred from previous
walks do not guarantee independent replacements or discovery of missing modes.
After the planned number of proposals, a walk below `de_min_accepted` fails.
The sampler now attempts recovery instead of immediately aborting:

- `de_retries=3` permits up to three additional walks; set it to zero to fail
  immediately. Recovery is available in both static and adaptive modes.
- Each retry selects a different surviving live point, avoiding starts already
  tried until all have been used. The discarded point is never a start.
- Each retry halves gamma, with a floor of 0.05 times the initial gamma, and
  doubles its proposal budget, capped by `de_max_steps`.
- Every attempt runs its full fixed budget. The successful attempt must meet
  the configured accepted-move minimum by itself. Counts from failed attempts
  do not satisfy that minimum. Only one final replacement is inserted.
- Structural errors (such as invalid survivors) propagate immediately. Exhausted
  recovery raises an error reporting total work and the last failure.

Neither the pseudolikelihood threshold nor `dlogz` is relaxed. Constraint passes
alone are not accepted moves: the MH check must pass and the point must change.

`result.de_settings["recovery"]["attempts"]` records settings, start index,
acceptances, constraint passes, costs and success for every attempt. Replacement
trace counters include all attempts; displacement and start refer to the final
attempt. Adaptive tuning uses the successful attempt's own statistics.

**Retry-on-failure can bias the returned distribution**, even when each attempt
has fixed length and every returned point passes the constraint. This recovery
policy improves robustness but is not a proof of accurate evidence or adequate
mixing. Use `de_retries=0` to retain fail-fast behavior and compare evidence and
posterior results against reference runs when enabling recovery.

The finite survivor bank also depends on the chosen start, so a fixed-time
endpoint should be treated as an approximate constrained draw, not an exact
independent one. The rejection oracle is the exact reference.

All DE survivors must be strictly above the threshold. Ties or prior-invalid
survivors raise an explicit error. A numerically constant finite live set finishes
with remaining-live quadrature, labelled `flat_log_psi`, so the exact-posterior
limit needs no transition. Its tolerance is 32 machine epsilons times
`max(1, max(abs(log_psi_live)))`. This assumes a continuous pseudo-likelihood or
a globally constant remaining integrand. General discrete/partial plateaus,
including multiple zero-likelihood points, remain unsupported. A flat live set
cannot prove global flatness.
DE needs at least three live points. The bank includes all survivors and is
never changed during a replacement; ordered donor pairs are uniform and distinct.
The original dead point is excluded. Tiny Gaussian jitter uses the frozen
sample standard deviation, floored at `1e-12 * max(1, max(abs(theta)))` per
coordinate, then multiplied by `1e-6`.
Jitter itself has a floor of 32 machine epsilons times the coordinate scale
so it remains representable. Numerically unchanged proposals do not count as
accepted moves.

The evaluator accepts `-inf` prior/likelihood as zero target density. It rejects
NaN, positive infinity, malformed shapes, and nonfinite `log_q` inside the prior.
Outside the prior it skips both `q` and the likelihood; their cached values are
NaN to mean **not evaluated**, and `log_psi = -inf`. Callback exceptions remain
visible. Model callbacks receive read-only parameter vectors.

Quadrature uses `log_X_i = -i/nlive`, rectangular dead-point contributions,
and equal remaining volume for final live points. An all-zero integral raises
an error because posterior weights would be undefined. `H` is relative to `q`;
`sqrt(H/nlive)` does not include MCMC correlation or other systematic errors.

## Diagnostics and cached results

After each replacement, call `trace.record(dead=..., replacement=..., live=...)`
with the updated live set. `start_live_index` indexes the original live list.
`constraint_pass_fraction` is constraint passes / proposals;
`mh_acceptance_fraction` is acceptances / constraint passes;
`overall_acceptance_fraction` is acceptances / proposals. Standardized squared
displacement uses the frozen survivor covariance with a `1e-8` diagonal ridge
in standardized coordinates. Live log-psi standard deviation is NaN if any
live log-psi is nonfinite.

`NISResult.from_points(parameter_names=..., dead=..., final_live=..., trace=...)`
assembles cached values and computes quadrature. Supply run metadata such as
`seed`, `n_prior_calls`, `n_likelihood_calls`, and `runtime_seconds` as keywords;
the driver collects these automatically. `importance` metadata contains the
Morph version, configuration, groups, names, fit seed, coordinate system and
training count. `importance_diagnostics` holds training/validation log-q summaries
and initial/final live spreads. The dead table includes live log-q/log-psi
summaries and the diagnostic-only `delta_log_target`. Explicit importance ratios
and final-live evidence contributions are cached in the NPZ.
`result.save("out")` creates:

```text
out/
  summary.json
  dead_points.csv
  replacements.csv
  result.npz
```

The NPZ contains every cached array, both diagnostic tables, and summary metadata
without pickled objects. `NISResult.load("out").recompute()` reproduces the
evidence and posterior weights without a model or the CSV/JSON files. Posterior
weights are ordered as dead points followed by final live points. Export replaces
existing files with those four names; it does not save sampler state.
Format 2 adds the importance fields; format 1 results can still be read/resaved
with unavailable historical diagnostics marked NaN. Results labelled
`max_iterations` include the final live contribution but have not met the
requested evidence stopping tolerance.

The methodology reference is the supplied **Nested Importance Sampling for
gravitational wave models** draft (`Nested_Importance_Sampling.pdf`), Section II.
See [the implementation-to-draft mapping](METHODOLOGY.md) for the implemented
beta=1 scope and unresolved quadrature notation. The
[MorphZ paper](https://arxiv.org/abs/2512.10283) and
[MorphZ implementation](https://github.com/EL-MZ/MorphZ) describe the fitted proposal. The old nismo quadrature was consulted
as a mathematical reference only; nismo neither imports it nor copies its architecture.

## 30-dimensional Gaussian-shell test with Morph

After generating the Dynesty pilots with the standalone benchmark below, run:

```console
python -m uv run --locked --extra morph --extra benchmark python examples/benchmark_shell_morph_nis.py --nlive 50 100
```

This uses `MorphImportance.fit` and `NestedImportanceSampler.run` with unchanged
DE settings. It reuses the saved repeat-zero Dynesty posterior for each live
count, thinned by 10, and records its original likelihood cost. All repeats at
that live count share one fixed Morph fit. The saved pilot is training input,
not a reference posterior; a pilot that missed a mode can impair the test.

The model is evaluated directly in physical coordinates: two shells in the
uniform `[-6,6]^30` prior. Morph fits the saved physical posterior rows using
parameter names `x0` through `x29`. The original prior and likelihood callbacks
are used without coordinate maps or Jacobians. The Gaussian KDE can draw outside
the prior; the existing support guard reports `support_mismatch` and saves the
failure without an evidence estimate. No conditioning or normalization
correction is inferred from rejected draws.

Outputs default to `out/gaussian_shell_morph_30d/`. They include configuration,
source and pilot hashes, physical training data, Morph fit metadata,
`corner_check_<nlive>.png`, its plotted samples and numerical KS diagnostics,
and `runs.csv`. The corner check overlays the physical-coordinate posterior
training rows and 5,000 fresh Morph draws for `x0` through `x4`; its independent
seed does not advance the sampler RNG. Completed driver results include normal result exports and a
weighted physical-coordinate posterior. A failed movement or support check is
saved in `failure.json` and labelled failed, without retrying. The public driver returns
no partial result on failure, so failed runs have no evidence estimate. Choose
a fresh `--output-dir` for another test. This is a seeded smoke benchmark;
single repeats cannot establish bias or error calibration.

## Legacy Gaussian-proposal shell benchmark

`examples/benchmark_gaussian_shell.py` adapts the supplied repeated benchmark to
this checkout. It uses the same two shells (centers +/-3.5 on the first axis,
radius 2, width 0.1) and uniform prior on [-6, 6]^30. Run:

```console
python -m uv run --locked --extra benchmark python examples/benchmark_gaussian_shell.py --nlive 50 100 --repeats 1
```

Each live-point count gets an independent Dynesty `rwalk` pilot, which is also
the first Dynesty repeat. Its equal-weight posterior, thinned by 10, fits a
fixed full-covariance `GaussianProposal` with a 1e-6 covariance ridge. All
current-code repeats at that live-point count share this proposal. This tests
the existing DE kernel, evaluator, trace, quadrature, and result export through
a benchmark-local loop. It does **not** implement or test `MorphProposal.fit` or
the older `nismo` package. A poor pilot can produce a poor proposal.

Initial Gaussian draws outside the prior are retained as zero-contribution dead
points and replaced by exact rejection until all survivors are valid. This
preserves the proposal's initial mass rather than silently conditioning it on
the prior. Subsequent replacements use the unchanged DE kernel. Failed movement
checks abort immediately without retry; their diagnostics and partial results
are saved and labelled incomplete. The default per-run time limit for nismo
is 1,800 seconds, checked between replacements.

Outputs in `out/gaussian_shell_30d/` include `runs.csv`, configuration and package
versions, fitted proposals, Dynesty samples, current-code results and traces,
and `comparison.png`. Choose a fresh `--output-dir` for a new run. Direct and
cold-start likelihood counts separate the pilot cost. KL relative to the prior
and posterior mass at x0>0 are recorded; no classifier JSD/reference-posterior
run is performed. The radial evidence reference is approximately -60.12777;
the saved conservative box-truncation bound is below 0.0001 in log evidence.
An incomplete evidence estimate is provisional. A single repeat cannot measure
bias, scatter, or error-bar calibration, and the reported NS error ignores
MCMC correlation.
