# NANOGrav NISMO evidence

From the repository root, activate a Python environment with Enterprise, TEMPO2
and the NISMO morph and benchmark extras. Set TEMPO2 to the installation's
share/tempo2 directory if your environment does not already set it.

```bash
export NANOGRAV_DIR=/path/to/Nanograv
PY=python

"$PY" examples/benchmark_nanograv.py --help
"$PY" examples/benchmark_nanograv.py --model irn --max-samples 16 --audit-only
"$PY" examples/benchmark_nanograv.py --model curn --morph-workers 4
"$PY" examples/benchmark_nanograv.py --model hd --morph-workers 4
"$PY" examples/benchmark_nanograv.py --model irn --morph-workers 4
```

The three PTA/chain functions are adapted from
`MAX/nano_lnlike.py`.
Its SHA256 is recorded in the script and each run's configuration. The original
script is neither imported nor modified.

## Exact target and input selection

- Sorted `hdf5/*.hdf5` and `15yr_wn_dict.json` under
  `$NANOGRAV_DIR/15yr_stochastic_analysis/tutorials/data`.
- Enterprise marginalized SVD timing model; fixed backend white noise and ECORR.
- Independent pulsar red noise: 30 Fourier components, global data Tspan,
  uniform log10 amplitude [-20, -11], uniform gamma [0, 7].
- CURN: 14 common-spectrum components without spatial correlation.
  HD: 14 common components with Hellings–Downs correlation.
  Both use uniform common log10 amplitude [-18, -14] and gamma [0, 7].
- IRN/CURN/HD cold posterior directories: `irn_100k`, `curn_100k`,
  `HD_100k`; `pars.txt` determines input order. Only a unique temperature-1
  chain is accepted. Model-specific legacy GW names are aligned to
  `pta.param_names`, with missing/duplicate parameters rejected.
- Same CLI defaults as MAX: burn 0, thin 10, no retained-row limit.
  Override with `--burn`, `--thin`, `--max-samples`, `--chain-dir`, `--datadir`.
- NISMO uses `pta.get_lnlikelihood` and a wrapper around `pta.get_lnprior`.
  The wrapper replaces `-inf` with `-1e-10`, giving points outside the original
  prior bounds finite weight. The resulting target differs from MAX's
  normalized target. The chain audit still uses the original Enterprise prior.

This changes the evidence estimator to fixed-q nested importance sampling.
Unlike MAX's bridge fit/held-out split, NISMO fits q to all selected posterior
rows; `MorphImportance.fit(thin=1)` prevents an additional dimension-based cap.
It preserves physical parameter order and normalized untruncated q.

## Settings and outputs

Default benchmark move mix is DE 0.7 / random walk 0.3, with DE/move adaptation,
three retries, stretch scale 1.3, nlive 100, dlogz 0.1, seed 0.
Morph phase is enabled, batch size 5000. `--morph-workers N` parallelizes
prior-valid Morph-batch likelihoods using spawned workers, one Enterprise PTA
per worker and one numerical thread per process. Initialization validation and
post-batch walks use scalar callbacks. Use `--no-morph-phase` for local walks.

CLI exposes live count, stopping tolerance, iteration cap, seed, bandwidth,
Morph batch/workers, walk length, move weights, retries, adaptation and progress.
Existing output directories are refused.

Default output: `out/nanograv/MODEL/nlive_N_seed_S/`.
The existing `run_nismo` benchmark helper saves the native `NISResult` in that
directory. `configuration.json` records arguments, parameter order, data files,
white-noise hash and source hash. `benchmark.json` adds logZ, logZ uncertainty,
sampler likelihood calls, termination, proposal-fit time and total runtime.
Total likelihood calls also include the one-point audit. Sampling/fit failures
save `failure.json`. A capped, unconverged run returns exit code 1 and retains
its native result with `success=false`; do not report it as a reliable evidence.

## Validation commands

```bash
"$PY" -m py_compile examples/benchmark_nanograv.py
"$PY" examples/benchmark_nanograv.py --model irn --max-samples 16 --audit-only
"$PY" examples/benchmark_nanograv.py --model curn --max-samples 16 --nlive 4 --bw 0.01   --morph-batch-size 8 --morph-workers 2 --max-iterations 1 --no-progress   --output-dir out/nanograv/smoke_curn_bw001_20261201
```

The smoke command deliberately caps the run at one iteration. It checks real
PTA construction, physical-column alignment, Morph fitting, spawned batch
likelihoods and native result serialization, not scientific convergence.
A full HD evidence run has not been validated by this smoke test.
Running the conda Python directly requires the TEMPO2 setting above (ordinary
conda activation normally supplies it).
Validation observed on 2026-12-01:
- Compilation and CLI help passed.
- AST comparison against MAX passed for all three copied functions.
- Real IRN/CURN/HD cold-chain loading and legacy-name alignment passed
  (134 / 136 / 136 parameters).
- IRN one-point PTA audit passed: logL 7973118.375492321,
  log prior -277.59002666823267; normalized target agrees with chain -4
  to approximately 3.5e-7.
- CURN one-point audit passed: logL 7973094.186286242,
  log prior -280.92223117840786.
- The first tiny default-bandwidth CURN smoke run failed at initialization:
  all four initial live pseudo-likelihoods were zero. Its configuration and
  failure are retained in `out/nanograv/smoke_curn_20261201/`.
  The documented smoke retry uses `--bw 0.01` only to check execution with a
  very small training set; that bandwidth is not a production recommendation.

- The narrow-bandwidth CURN smoke completed: logZ 7972425.780529,
  logZ uncertainty 0.646910, 55 sampler likelihood calls (56 including audit),
  114.217 seconds total. Termination was max_iterations, success=false,
  with expected exit code 1. These numbers are execution diagnostics only.
- Evidence recomputation from saved log-psi arrays matched exactly.
- Existing Morph-phase regression tests: 27 passed. Exact command:
  "$PY" -m pytest tests/test_morph_phase.py -q
- MAX source SHA256 remained unchanged after validation.

Known existing native-loader limitation: NISResult.load rejects the 136D
structured CSV-table array's 15,478-byte NumPy header, exceeding NumPy's default
10,000-byte limit. Saving succeeds. The new example does not modify the existing
result loader. The smoke archive was independently verified without pickle via
np.load(path, allow_pickle=False, max_header_size=65536), followed by exact
finalize_quadrature(dead_log_psi, final_live_log_psi) recomputation.
Native NISResult.load needs a bounded-header-limit adjustment before loading
these high-dimensional results through that convenience API.

## CURN live-point initialization

For the CURN run with 1,000 training rows, seed 0, 50 live points and a
50,000-draw Morph batch, the default bandwidth produced 120 in-prior batch
draws. The 50 randomly selected live points included zero in-prior draws.
All 1,000 aligned training rows were inside the prior. Each live point has to
satisfy all 136 bounds, so modest leakage per parameter compounds across the
model. Increasing only the batch size leaves the initial live count unchanged.

The saved 136-dimensional MAX bridge runs had proposal support fractions of
0.36% to 0.44%. Bridge sampling also uses held-out posterior points and can
proceed when there is overlap anywhere in the proposal batch. NISMO needs a
positive-weight point in its initial live set to start this quadrature.

For a short retry that preserves the same training rows and live count, use:

```bash
"$PY" examples/benchmark_nanograv.py --model curn --seed 0 --max-samples 1000 \
  --nlive 50 --bandwidth-scale 0.4 --morph-batch-size 64 --max-iterations 1 \
  --output-dir "out/nanograv/curn_support_$(date +%Y%m%d_%H%M%S)"
```

This seed and batch size gave 5 in-prior live draws using the original hard
prior, before the finite fallback was added. The one-iteration cap makes this
a startup check.
