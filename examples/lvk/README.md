# LVK posterior-predictive comparison

## pocoMC for one injection

`pocomc_analysis.py` samples one row of `injections.csv` using the likelihood,
sampled prior, and fixed extrinsics from `pp_setup.py`. It uses the same Bilby
model wrapper and component-mass constraint check as `rslice_morph_demo.py`.
From the repository root, run with the `lvk` and `pocomc` extras:

```bash
uv run --locked --extra lvk --extra pocomc python examples/lvk/pocomc_analysis.py 48
```

The `pocomc` extra selects the CPU build of PyTorch. Running this command
syncs the environment against `uv.lock`, replacing an incompatible CUDA build
such as `torch+cu130` on older GPUs.

Use `--n-effective`, `--n-active`, `--n-total`, and `--n-evidence` to control
the pocoMC run, and `--sampler-seed` to change its random seed. The default
`--n-total` is 3000. Immediately after sampling, the script writes
`examples/lvk/outdir/seed_48/pocomc/posterior_samples.txt` with 3000
equal-weight rows by default (`--text-samples` changes this). Its columns are
the sampled parameters, `log_likelihood`, `log_prior`, and
`log_pdf = log_likelihood + log_prior - log_evidence`. `evidence.txt` contains
the log evidence and its error; `summary.json` records the run settings.

The script refuses to reuse an existing run directory for a new run; choose
`--label` for another run. `--output-root` changes the seed directory root.

`nismo_computation.py` ports the Dynesty/MorphZ/NISMO comparison to this
repository's `MorphImportance` and `NestedImportanceSampler`. It fits the
importance density from the stored Dynesty posterior, reconstructs the Bilby
injection, checks its prior and likelihood against saved posterior values, and
runs nismo with 80% DE, 20% stretch moves, and adaptive DE. The nismo run
uses the same number of live points as its Dynesty training result.

Place these inputs in this folder:

- `pp_setup.py` and `pp.prior` (already present)
- `injections.csv`
- `outdir/seed_<index>/dynesty_result.json` for a 2,000-live-point result

For another Dynesty live-point count, use
`outdir/seed_<index>/dynesty_nlive<N>/dynesty_nlive<N>_result.json` and pass
`--dynesty-nlive <N>`. Existing Dynesty checkpoints are never read.

From the repository root on Linux or macOS:

```bash
uv sync --locked --extra lvk --extra morph
uv run --locked --extra lvk --extra morph \
  python examples/lvk/nismo_computation.py 48
```

Use `--analysis-dir` and `--result-root` when the inputs are stored elsewhere.
The script writes `result.npz`, `summary.json`, trace CSVs, and
`nismo_dynesty_comparison.json` to a new, settings-specific directory under
`outdir/seed_<index>/`. The comparison JSON includes the existing MorphZ evidence
when `seed_<index>_lnz_comparison.csv` is present.

The current nismo sampler runs replacements serially. A result that ends at
`max_iterations` has not met the requested `dlogz` tolerance.

## Rough rslice then nismo

To train Morph on the saved pocoMC posterior for the requested injection,
pass `--nis-samps pocomc`:

```bash
uv run --locked --extra lvk --extra benchmark --extra morph \
  python examples/lvk/rslice_morph_demo.py 9 \
  --nis-samps pocomc --output-dir out/lvk-seed-9-pocomc-nis
```

This searches `examples/lvk/outdir/seed_9/pocomc/` for
`posterior_samples.txt` and `evidence.txt`. The seed comes from the positional
injection index; use `--pocomc-dir PATH` to override the directory. Run
`pocomc_analysis.py` for that seed first. Missing files raise an error;
this mode skips rslice and uses all exported equal-weight pocoMC rows to fit
Morph. The default `--nis-samps rslice` retains the original pilot workflow.
Cached likelihood and prior values are checked against the reconstructed model
before fitting.

The run saves `training.npz` and `training.json` with the pocoMC samples and
their source. `--resume` restores this snapshot and saved settings without
requiring the original pocoMC export. `--plots-only` also uses the snapshot.
The plots compare NIS with Dynesty (when available), NIS with pocoMC, and
the pocoMC training posterior with Morph importance draws. `--show-rslice`
only applies to runs trained on rslice. `--rough-from` cannot be combined
with `--nis-samps pocomc`.

`rslice_morph_demo.py` runs a small Dynesty `rslice` pilot, resamples its
posterior to fit a fixed Morph importance density, widens each fitted KDE
kernel by a factor of 20 by default, then runs nismo on the same PP likelihood and
sampled prior. It uses `pp_setup.py`, `pp.prior`, and `injections.csv` in this
folder, so the injection, noise, waveform, detectors, and eight sampled
coordinates match the other LVK analysis. Its nismo stage uses fixed weights
of 70% DE, 5% stretch, and 25% rwalk. DE and rwalk scales adapt separately. Add
`--morph-phase` to begin with one fully evaluated Morph pool before switching
permanently to those local walks.
The other `nismo_computation.py` script is unchanged.

```bash
uv run --locked --extra lvk --extra benchmark --extra morph \
  python examples/lvk/rslice_morph_demo.py 48 --output-dir /tmp/lvk-rslice
```

The pilot defaults to 100 rough live points, 250 NISMO live points, rough
`dlogz=0.1`, Morph kernel `bandwidth-scale=20`, and NISMO `dlogz=0.1`.
Pass `--bw 4` to use the fixed Morph KDE factor 4 instead of scaling the
Silverman bandwidth. `--bw` and `--bandwidth-scale` are mutually exclusive. Use
`--rough-from PATH` to reuse a prior `rough.npz` and `rough.json` only when
the index, model fingerprint, live-point count, and parameter order match.
Use `--morph-phase --morph-batch-size 2000` for one pool of 2000 proposals,
including the initial live points. The batch size defaults to 500000 and must
be at least `--nis-nlive` (250 by default) when enabled. Unused proposals are consumed in random
order; the first satisfying the current pseudo-likelihood constraint is used.
There are no refills or adaptive Morph weights. Saved results report pool usage
and the fallback iteration.
Both sampling stages show live iteration, likelihood-call, evidence, and
remaining-evidence progress by default. Pass `--no-verbose` to hide the live
updates from both stages; final stage summaries still print.
The new run directory receives the rough samples and status, proposal
metadata, nismo result files, and a pipeline summary. A nismo run
ending at `max_iterations` exits with status 2 and records the partial result.

If rslice has finished and the run stopped before saving a NISMO result,
continue in the same output directory with `--resume`:

```bash
uv run --locked --extra lvk --extra benchmark --extra morph \
  python examples/lvk/rslice_morph_demo.py 48 --output-dir /tmp/lvk-rslice --resume
```

This loads `rough.npz` and `rough.json`, restores the saved sampling settings,
and verifies the injection index, model fingerprint, live-point count, and
parameter order before fitting NISMO. The rough files and `settings.json`
remain intact. `--resume` refuses to overwrite an existing NISMO result;
it resumes after rslice, not inside an interrupted NISMO sampler.

The script writes an eight-parameter `plots/corner_comparison.png` showing the
equal-weight NISMO posterior, the matching
Dynesty reference from `post_comp/seed_<index>_dynesty_result.json` (when
present), and injected truth. Add `--show-rslice` to include the training rslice
posterior in this plot; it is hidden by default. The corner panels use translucent filled density
regions in distinct colors. The legend shows each run's log-evidence and
uncertainty, marking estimates that did not reach their stopping target.
An inset in the same figure compares the NISMO and reference posterior log
PDF distributions, computed as `log_likelihood + log_prior - log_evidence`
from cached evaluations and weighted by each run's posterior weights. The
reference calculation restores Bilby's noise evidence to its stored relative
log likelihood. `--show-rslice` includes the rslice log PDF in the inset too.
When `outdir/seed_<index>/pocomc/posterior_samples.txt` and `evidence.txt`
exist under the analysis directory, the script also writes
`plots/corner_pocomc_comparison.png`. This separate figure compares only the
NISMO and PocoMC posteriors, with their log PDF distributions in its inset.
The Dynesty comparison remains in `corner_comparison.png`. Use
`--pocomc-dir PATH` when the PocoMC text files were saved elsewhere. `--plots-only` can
create both figures from saved results without rerunning either sampler.
It also writes `plots/corner_importance_comparison.png`, a separate corner plot
of the weighted rslice posterior and unconditioned draws from the fitted Morph
importance distribution. This plot is saved after the Morph fit, before the
NISMO sampler starts, so it can be inspected while sampling runs. The proposal draws are saved in
`importance_samples.npz` so `--plots-only` reproduces the same comparison.
Use `--reference-dir PATH` for another reference
directory and `--plot-format pdf` or `--plot-format both` when needed. Only the
equal-weight NISMO posterior is plotted; its samples are saved as
`nismo/equal_weight_posterior.npz` using `--posterior-seed` (default `91023`).
Use `--plots-only` with the same index and output directory to recreate the
comparison without likelihood sampling. This also removes plot files produced
by older versions of the demo. If an older result lacks the equal-weight file,
this mode creates it from the saved weighted NISMO result.

## Rough random walk then NISMO

`rwalk_morph_demo.py` is a separate copy of the rslice experiment driver.
It uses the same injection/model, Morph fit, NIS move settings, saved artifacts,
reference comparisons, and pocoMC training option. Only the rough pilot method
changes. The defaults inherited from the current script are 100 pilot and
100 NIS live points, bandwidth scale 2, and a Morph pool of 200000 when enabled.
Use the same explicit experiment flags as for your rslice runs.

Run a Bilby acceptance-tracking random walk pilot:

```bash
uv run --locked --extra lvk --extra benchmark --extra morph \
  python examples/lvk/rwalk_morph_demo.py 48 \
  --sample rwalk --nact 2 --output-dir out/lvk-rwalk-48
```

Run cached `act-walk` with a shorter chain target of 10 autocorrelation times:

```bash
uv run --locked --extra lvk --extra benchmark --extra morph \
  python examples/lvk/rwalk_morph_demo.py 48 \
  --sample act-walk --act-nact 10 --nact 2 \
  --output-dir out/lvk-act10-48
```

`--act-nact` controls the ACT-tracked chain target (default 50).
`--nact` controls cache thinning for `act-walk` (default 2); lowering it alone
keeps the same chain length and returns more cached points. The thinning must
be smaller than the chain target. With `--sample rwalk`, `--nact` instead
controls the acceptance-based ACT multiplier, as in Bilby's historical rwalk.
Both Bilby modes use differential-evolution walk proposals. To use native
Dynesty fixed-step random walks, pass `--sample rwalk_dynesty --walks 25`.
`--maxmcmc` defaults to 5000: this caps the Bilby rwalk, while the act-walk
cap is `maxmcmc * act_nact`. The act-walk adapter uses the locked Bilby 2.8.2 /
Dynesty 3 interface and leaves the installed libraries unchanged.

A shorter chain gives a noisier ACT estimate; compare posterior/evidence results
with the 50-ACT baseline before treating a shorter setting as reliable.
`--rough-maxcall` can stop a pilot early; `rough.json` records whether the evidence
target was reached. ACT targets and call caps are checked between evaluations or
chains, so they are not exact limits on total likelihood calls.

The pilot method, ACT target, thinning, step settings, and seeds are recorded in
`settings.json` and `rough.json`. Use a separate output directory per experiment.
`--resume` restores those settings and resumes after a completed pilot;
`--rough-from PATH` reuses a matching saved pilot for a new Morph/NIS experiment.
Use `--show-rwalk` to include the rough posterior in the reference comparison;
plots identify the actual pilot method, including `act-walk`.
`--plots-only`, `--bw`, `--nis-nlive`, and `--morph-phase` work as in the rslice
version. `--nis-samps pocomc` still trains from the saved pocoMC posterior and
skips the pilot entirely.
