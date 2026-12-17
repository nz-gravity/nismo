# Gshell campaign on OzSTAR / Ngarrgu Tindebeek

The migrated script is `examples/benchmark_gshell_diagnostics.py`. It preserves
the pasted benchmark's repeated Dynesty comparison, physical posterior/prior KL,
classifier JSD, caches, CSV summaries and figures. It follows
`examples/notebooks/gaussian shell.ipynb` and the **local** `nismo` API.

## API and experimental design

- `CallableModel` becomes `Model(parameter_names, log_likelihood, log_prior)`.
- `MorphProposal.fit` becomes `MorphImportance.fit`, with `parameter_names`,
  an explicit fit seed, and `thin=1` because the benchmark already thins its data.
  Second-order groups and Silverman bandwidth are the adapter defaults;
  `--bandwidth-scale` or `--bw` control bandwidth. Old Morph grouping flags are removed.
- `NISMOSampler` becomes `NestedImportanceSampler(model=..., importance=...,
  nlive=..., seed=...)`. The default matches the notebook's 70% DE / 30% rwalk,
  DE adaptation and move adaptation, with the initial Morph pool disabled.
  Use `--move-weights DE STRETCH RWALK` to choose another mixture.
- `run(print_progress=...)` accepts dlogz and max_iterations. Old ensemble,
  tie-policy, worker-pool, likelihood-budget and wall-time flags have no equivalent
  here and are removed. Slurm supplies the wall-time limit. This sampler is serial;
  parallelism comes from independent array tasks. No GPU is needed.
- Physical KL is computed using `E_p[log L] - log Z`; `NISResult.information`
  refers to the importance density q and must not be substituted for physical KL.
- Each repeat retains scalar estimates and information/JSD diagnostics in CSV.
  `dlogz` and `flat_log_psi` count as convergence; incomplete/failed repeats are
  excluded from aggregates and cause a nonzero process exit.

For each (dimension, nlive), run one Dynesty pilot, count it as Dynesty repeat 0,
fit one proposal, then run the remaining 99 Dynesty repeats and all 100 NIS repeats.
Repeats have independent sampling seeds but NIS repeats share training data and
the fitted q. Their spread is conditional on that pilot; it does not measure
variation across independently trained proposals. Keep all 100 repeats together in each nlive job.

Direct, amortized (pilot calls / repeats) and cold-start likelihood costs are all
stored; sampler runtime excludes training and classifier diagnostics. Morph fit
time is recorded separately. `raw_runs.csv` stores `kl_posterior_prior` for
both methods and `kl_posterior_proposal` for NISMO (blank/NaN for Dynesty).
The latter is the physical posterior's information relative to the fixed fitted
q, from `NISResult.information`. `summary.csv` keeps mean, standard deviation,
standard error and finite-value count for each KL and JSD metric.
Only the one Dynesty training seed (repeat 0) is saved per nlive: its weighted
and equal-weight posterior, likelihoods, prior densities and evidence are in
`nlive_N/repeat_0/dynesty/posterior.npz`, with an equal-weight training cache for
resume. Other Dynesty posteriors and all NISMO posteriors are used in memory to
compute KL and classifier JSD, then discarded. The shared reference posterior
is retained once per dimension for JSD. Replotting uses saved scalar JSD values;
changing/recomputing the classifier later requires rerunning the discarded runs. Classifier JSD is a finite-classifier diagnostic,
not a certified distance or proof of convergence. The reference is an independent
high-accuracy Dynesty run, not exact posterior truth. Evidence references in the
script are rounded literature values for the default shell geometry; changing
geometry requires supplying an appropriate `--true-logz`.

## 1. Prepare a reproducible environment

Transfer this checkout, including the migrated script and current source, to your
chosen OzSTAR/NT project directory. Do not transfer the Windows virtual environment.
On the chosen cluster, inspect `module spider python`, then select a Python >=3.10
module and use the same module when creating the environment and running jobs:

```bash
export GSHELL_PYTHON_MODULE='YOUR_AVAILABLE_PYTHON_MODULE'
export GSHELL_VENV='/absolute/project/path/venvs/gshell'
export GSHELL_OUTPUT='/absolute/project/path/results/gshell-campaign-01'
export GSHELL_NDIM=60  # choose the dimension for this set of nlive jobs
module load "$GSHELL_PYTHON_MODULE"
python -m venv "$GSHELL_VENV"
source "$GSHELL_VENV/bin/activate"
python -m pip install -e '.[morph,benchmark,test]' scikit-learn
mkdir -p logs "$GSHELL_OUTPUT"
git rev-parse HEAD > "$GSHELL_OUTPUT/git-revision.txt"
git diff > "$GSHELL_OUTPUT/checkout-changes.patch"
python -m pip freeze > "$GSHELL_OUTPUT/requirements-frozen.txt"
module list 2> "$GSHELL_OUTPUT/modules.txt"
```

Run from the repository root. Use project paths suitable for your account; the
template deliberately supplies no guessed project/account/module names. Add
`--account=...` to sbatch if your allocation needs it. Do not specify a partition;
the cluster selects one. Use the login node for the cluster you intend to use.
The source is recorded in each benchmark configuration, and changed benchmark/API
source prevents resuming into an existing results directory.

## 2. Smoke test and size the jobs

```bash
sbatch --time=01:00:00 examples/ozstar/gshell.sbatch smoke
```

Check the CSV for four successful rows (two per sampler), finite KL/JSD, the saved pilot posterior and generated plots. Then run a representative D=60 or D=100
case on a compute node before committing to the grid. The template's one CPU,
4 GiB and 12 hours are initial requests, not measured requirements. Inspect actual
time and peak memory with `sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS` and
adjust requests. The 1000-live-point D=100 reference may need a much longer job.

## 3. Prepare references, then launch the array

```bash
ref_job=$(sbatch --parsable examples/ozstar/gshell.sbatch reference)
sbatch --dependency=afterok:${ref_job%%;*} --array=0-5%6 \
  examples/ozstar/gshell.sbatch benchmark
```

This creates **six separate jobs**, one for each nlive = 50, 100, 200, 300, 400,
500, at the chosen `GSHELL_NDIM` (default 60). Each job runs **100 estimates per
sampler**: 200 measured runs per nlive, 1200 total, including the six training
pilots. One extra Dynesty reference job supplies the diagnostic posterior shared
by all six jobs. Change `GSHELL_NDIM` and submit another reference/array pair to
study another dimension; their results use separate directories.

Only **one Dynesty seed/run per nlive** supplies NISMO training data: Dynesty
repeat 0. Fit q once from that posterior, then reuse that exact fitted proposal
for all 100 NISMO estimates. The other 99 Dynesty estimates are comparison runs
and never contribute training samples. Each NISMO estimate uses a distinct
sampling seed. The raw CSV records the same `training_pilot_seed` and
`training_pilot_repeat=0` on all 100 NISMO rows, alongside their distinct `seed`
values. The separate diagnostic reference run is also excluded from training.

You can also submit individual live-point jobs, with separate resource requests:

```bash
sbatch --dependency=afterok:${ref_job%%;*} --time=24:00:00 \
  examples/ozstar/gshell.sbatch benchmark 100
sbatch --dependency=afterok:${ref_job%%;*} --time=48:00:00 \
  examples/ozstar/gshell.sbatch benchmark 500
```

Those time requests are examples to adjust after profiling. The six-index array
already runs each nlive independently; use either the array or individual
submissions for a given nlive, avoiding duplicate writers. Reference jobs write
one cache per dimension; benchmark workers only read it. Each worker owns a
separate `dD/nN` directory and CSV. All 100 NISMO estimates in that job share
one pilot-trained q, with independent sampling seeds. The count of 100 is
configured in the template's `common` arguments and is also the Python default.
The smoke stage deliberately uses only two repeats.

## 4. Monitor, resume and analyse

Use `squeue -u "$USER"` and inspect `logs/gshell-JOB_TASK.out` / `.err`.
Re-submit failed array indices with the same command/settings/output directory;
successful rows and pilot/reference samples are reused. Scalar diagnostics are saved after each completed repeat. An interrupted
in-flight sampler has no checkpoint and
will restart. Resume refits q deterministically from cached pilot samples.
Use a new campaign directory after changing source, dependencies or numerical
settings. An allocation timeout can interrupt a reference or pilot before saving.

Each job writes `raw_runs.csv`, `summary.csv`, figures and the single pilot
posterior/cache. Compare convergence counts before comparing averages. Inspect mode
coverage as well as evidence and JSD, especially with low nlive at high dimension.

## 5. Plot across the independent nlive jobs

After all six jobs finish, run this on a compute node with the same environment:

```bash
python examples/benchmark_gshell_diagnostics.py \
  --aggregate-from "$GSHELL_OUTPUT" --ndim "$GSHELL_NDIM" --repeats 100 \
  --nlive 50 100 200 300 400 500 \
  --output-dir "$GSHELL_OUTPUT/summary/d$GSHELL_NDIM"
```

This reads the separate job CSVs, checks they have matching dimension, repeat
count, evidence reference, source and numerical settings, then produces combined
CSV files and PNG/PDF plots, without running any sampler:

- `posterior_jsd_to_reference_vs_nlive`: both methods versus the **same reference
  posterior**, with mean and standard deviation across successful repeats.
- `posterior_prior_kl_vs_nlive`: posterior || prior for Dynesty and NISMO.
- `posterior_proposal_kl_vs_nlive`: NISMO posterior || fitted proposal q.
- `dynesty_rwalk_vs_nismo`: evidence and likelihood-call comparison.

For a smaller campaign, pass only the nlive folders that were run. The collector
requires each requested folder and rejects mixed configurations rather than
silently pooling them. It prints incomplete-run counts; failed/incomplete rows
stay in the combined raw CSV but are excluded from mean/std plots.
`--plot-only` regenerates these plots from an existing combined raw CSV; use the
same `--ndim`, `--repeats` and `--nlive` arguments. JSD is the classifier estimate
in nats, not pairwise Dynesty-versus-NISMO JSD. With only one successful estimate,
empirical standard deviation is reported as zero; inspect success counts.
Do not merge different dimensions into one raw CSV: row keys do not include D.

Official references: [Python environments](https://supercomputing.swin.edu.au/docs/2-ozstar/Python.html),
[job resources and partitions](https://supercomputing.swin.edu.au/docs/2-ozstar/oz-partition.html),
[Slurm arrays and dependencies](https://slurm.schedmd.com/job_array.html).
