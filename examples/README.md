# Studies and benchmarks

Run from the repository root. For the analytical examples, install
`python -m pip install -e '.[benchmark,morph]'`. Use a separate output directory
for each configuration. The benchmark scripts accept `--help` for run controls.

## Interactive studies

Install `python -m pip install -e '.[notebooks]'` in your Jupyter kernel and
open a notebook inside this checkout. Run cells in order. The full settings
can take substantial compute time. Change the configuration cell before running
a smaller pilot. Outputs go under `out/notebooks/`.

- [Eggbox](notebooks/eggbox.ipynb) uses the two-dimensional multimodal model.
- [Twin Gaussian shells](notebooks/gaussian%20shell.ipynb) defaults to 60 dimensions.
- [Gaussian–LogGamma](notebooks/gaussian_loggamma_dynesty_nismo.ipynb) defaults
  to 30 dimensions and requires an even dimension.

## Analytical and performance studies

| Question | Entry points |
| --- | --- |
| Does the sampler recover analytic Gaussian evidence? | `gaussian_morph_nis.py` |
| Does a frozen DE walk recover correlated targets? | `de_multidimensional_reference.py` |
| How do Gaussian and Morph proposals compare on shells? | `benchmark_gaussian_shell.py`, `benchmark_shell_morph_nis.py` |
| How do evidence, calls and posterior diagnostics scale? | `benchmark_gshell_diagnostics.py`, [OzSTAR jobs](ozstar/README.md), `plot_combined.py` for saved D=60 jobs |
| How sensitive are results to KDE bandwidth? | `benchmark_gshell_bandwidth_sweep.py`, `benchmark_gshell_bandwidth_repeats.py` |
| How fast is density evaluation? | `benchmark_morph_logpdf.py` |

## Gravitational-wave studies

Install `.[lvk,morph,benchmark]` on Linux or macOS with Python 3.10 or newer.
Start with `lvk_injection.py` or the [LVK guide](lvk/README.md) for posterior
training, PP injections, batch evaluation and the rslice and rwalk demos.
The optional pocoMC runs need the `pocomc` extra.

The November BBH campaign is a historical reproduction. Its shell runner
and `bbh_nis_campaign.py` require access to the pinned study, benchmark and
development repositories. Set `BBH_SAMPLER_SOURCE` to the path of a local
checkout containing the historical revision before running the reproduction
script. Its external worker still imports the old package.
Use `bash examples/lvk/reproduce_bbh_20261106.sh --help` for setup, then
`run_bbh_nis_100.sh` for the campaign. To plot a previously downloaded study CSV,
run `python examples/lvk/plot_evidence.py --results /path/to/main_results.csv`.

## Pulsar timing studies

Use a separate Enterprise environment with the corresponding observational
data and posterior chains. These external inputs are not distributed here.

- [NANOGrav](README_nanograv.md) covers the IRN, CURN and HD studies. Read the
  prior-support caveat before interpreting the estimates.
- Set `NANOGRAV_DIR` and run `python examples/benchmark_single_pulsar_noise.py --list`.
  Compare using `benchmark_single_pulsar_morphz.py` and inspect the saved chain
  with `plot_single_pulsar_logposterior.py`.
- Set `EPTA_ROOT` to the directory containing `EPTA-DR2/` and
  `epta_posteriors/` for `benchmark_epta_dr2full_curn.py`. Use the script's
  directory flags for alternative layouts.
