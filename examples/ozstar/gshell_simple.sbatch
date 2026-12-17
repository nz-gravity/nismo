#!/bin/bash
#SBATCH --job-name=gshell
#SBATCH --output=logs/gshell-%j.out
#SBATCH --error=logs/gshell-%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -eo pipefail

module purge
ml -q load conda
conda activate ppta

# Conda activation hooks may read unset environment variables.
set -u

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# Submit with: sbatch examples/ozstar/gshell_simple.sbatch 500
# Prepare the shared reference once first, using argument "reference".
nlive=${1:-500}
ndim=60
output_root="${GSHELL_OUTPUT:-$PWD/out/gshell_runs}"
reference_dir="$output_root/reference/d$ndim"

common=(--ndim "$ndim" --repeats 100 --seed 20260805
        --reference-nlive 1000 --reference-dlogz 0.01 --no-progress)

if [[ "$nlive" == reference ]]; then
    srun python examples/benchmark_gshell_diagnostics.py "${common[@]}" \
        --reference-only --output-dir "$reference_dir"
else
    srun python examples/benchmark_gshell_diagnostics.py "${common[@]}" \
        --nlive "$nlive" --reference-cache-dir "$reference_dir" \
        --output-dir "$output_root/d$ndim/n$nlive"
fi
