#!/bin/bash
#SBATCH --job-name=gshell
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/gshell-%A_%a.out
#SBATCH --error=logs/gshell-%A_%a.err

set -euo pipefail
# Submit from the repository root. Load the SAME modules used to create GSHELL_VENV.
: "${GSHELL_PYTHON_MODULE:?Set GSHELL_PYTHON_MODULE to an available Python module}"
: "${GSHELL_VENV:?Set GSHELL_VENV to the absolute Linux virtual environment path}"
: "${GSHELL_OUTPUT:?Set GSHELL_OUTPUT to an absolute persistent results directory}"
module load "$GSHELL_PYTHON_MODULE"
source "$GSHELL_VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

# The first argument is reference, benchmark, or smoke.
stage=${1:-benchmark}
dim=${GSHELL_NDIM:-60}
live_points=(50 100 200 300 400 500)
index=${SLURM_ARRAY_TASK_ID:-0}
common=(--repeats 100 --seed 20260805 --dlogz 0.1 --training-thin 5
        --reference-nlive 1000 --reference-dlogz 0.01 --no-progress)
case "$stage" in
  reference)
    srun python examples/benchmark_gshell_diagnostics.py "${common[@]}" \
      --ndim "$dim" --reference-only --output-dir "$GSHELL_OUTPUT/reference/d$dim"
    ;;
  benchmark)
    (( index >= 0 && index < ${#live_points[@]} )) || exit 2
    nlive=${2:-${live_points[$index]}}
    srun python examples/benchmark_gshell_diagnostics.py "${common[@]}" \
      --ndim "$dim" --nlive "$nlive" \
      --reference-cache-dir "$GSHELL_OUTPUT/reference/d$dim" \
      --output-dir "$GSHELL_OUTPUT/d$dim/n$nlive"
    ;;
  smoke)
    srun python examples/benchmark_gshell_diagnostics.py \
      --ndim 10 --nlive 50 --repeats 2 --reference-nlive 100 \
      --reference-dlogz 0.1 --jsd-samples 100 --jsd-classifier-max-iter 10 \
      --max-training-samples 100 --no-progress --output-dir "$GSHELL_OUTPUT/smoke"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
