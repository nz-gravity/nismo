#!/usr/bin/env bash
# Reproduce the 6 November BBH NIS campaign for selected injection IDs on WSL/Linux.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash examples/lvk/reproduce_bbh_20261106.sh [--audit-only] [--morph-pool-size N] [--bandwidth-scale SCALE] [--move-adapt] [EVENT ...]' \
        'Default events: 40 35 30 32. Requires git, uv and curl (or authenticated gh).' \
        'Default sampler settings: 100000 Morph proposals and fixed 80/20 DE/rwalk weights.' \
        '--bandwidth-scale multiplies the Silverman KDE bandwidth (demo default: 2).' \
        'BBH_SAMPLER_SOURCE points to the local historical sampler checkout.' \
        'BBH_RUN_ROOT overrides the default output and cache directory $HOME/bbh-20261106.'
}

audit_only=false
morph_pool_size=100000
bandwidth_scale=
move_adapt=false
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --audit-only) audit_only=true; shift ;;
        --morph-pool-size)
            if [[ ! ${2:-} =~ ^[1-9][0-9]{2,}$ ]]; then
                printf '%s\n' '--morph-pool-size requires an integer of at least 100.' >&2
                exit 2
            fi
            morph_pool_size=$2
            shift 2 ;;
        --bandwidth-scale)
            if [[ ! ${2:-} =~ ^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ || ! ${2%%[eE]*} =~ [1-9] ]]; then
                printf '%s\n' '--bandwidth-scale requires a finite positive number.' >&2
                exit 2
            fi
            bandwidth_scale=$2
            shift 2 ;;
        --move-adapt) move_adapt=true; shift ;;
        *) break ;;
    esac
done
if (( $# == 0 )); then
    set -- 40 35 30 32
fi
declare -A seen=()
for event in "$@"; do
    if [[ ! $event =~ ^(0|[1-9][0-9]?)$ || ${seen[$event]+set} ]]; then
        printf 'Expected distinct injection IDs from 0 to 99. Invalid ID: %s\n' "$event" >&2
        exit 2
    fi
    seen[$event]=1
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg

study_slug=nz-gravity/bbh_nismo_simulation_study
study_commit=b0ebff81e8746251c1e2a92b496051e2ae623103
benchmark_commit=de448a58fe27fec2a705dc9683f453ef18f98554
nismo_commit=1c0b92a4c2db7174f34afd566049961d6fbdb0bf
release_tag=dynesty-baselines-2026-11-04
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
run_root=${BBH_RUN_ROOT:-"$HOME/bbh-20261106"}
mkdir -p -- "$run_root"
run_root=$(cd -- "$run_root" && pwd)
study="$run_root/bbh_nismo_simulation_study"
benchmark="$run_root/bbh_sampler_benchmarks"
nismo="$run_root/historical-sampler"
nismo_source=${BBH_SAMPLER_SOURCE:-$nismo}
if ! git -C "$nismo_source" cat-file -e "$nismo_commit^{commit}" 2>/dev/null; then
    echo "Set BBH_SAMPLER_SOURCE to a local checkout containing the historical sampler revision." >&2
    exit 1
fi

checkout() {
    local directory=$1 source=$2 commit=$3 head
    if [[ ! -d $directory/.git ]]; then
        git init -q "$directory"
    fi
    head=$(git -C "$directory" rev-parse --verify HEAD 2>/dev/null || true)
    if [[ -z $head ]]; then
        git -C "$directory" fetch --depth=1 "$source" "$commit"
        git -C "$directory" checkout --detach "$commit"
        head=$(git -C "$directory" rev-parse HEAD)
    fi
    if [[ $head != "$commit" || -n $(git -C "$directory" status --porcelain) ]]; then
        printf 'Expected a clean checkout at %s in %s\n' "$commit" "$directory" >&2
        return 1
    fi
}

checkout "$study" "https://github.com/$study_slug.git" "$study_commit"
checkout "$benchmark" https://github.com/nz-gravity/bbh_sampler_benchmarks.git "$benchmark_commit"
checkout "$nismo" "$nismo_source" "$nismo_commit"

download="$run_root/baselines"
mkdir -p -- "$download" "$run_root/runs"
cheap="$download/bbh_100_cheap_dynesty_nlive100_compact_20261104_v1.zip"
reference="$download/bbh_100_reference_dynesty_nlive2000_compact_20261104_v1.zip"
download_baseline() {
    local archive=$1 filename=${1##*/} temporary
    [[ ! -f $archive ]] || return 0
    temporary=$(mktemp "$archive.part-XXXXXXXX")
    if curl --fail --location --silent --show-error \
        "https://github.com/$study_slug/releases/download/$release_tag/$filename" --output "$temporary" \
        || gh release download "$release_tag" --repo "$study_slug" --pattern "$filename" \
            --output "$temporary" --clobber; then
        mv -- "$temporary" "$archive"
    else
        rm -f -- "$temporary"
        printf 'Download %s from release %s and save it at %s\n' "$filename" "$release_tag" "$archive" >&2
        return 1
    fi
}
download_baseline "$cheap"
download_baseline "$reference"

python="$run_root/.venv/bin/python"
if [[ ! -x $python ]]; then
    uv venv --python 3.12 "$run_root/.venv"
fi
(cd -- "$study" && uv pip install --python "$python" -r campaign/requirements.txt)
"$python" "$study/scripts/verify_results.py" "$cheap"
"$python" "$study/scripts/verify_results.py" "$reference"

run=$(mktemp -d "$run_root/runs/run-XXXXXXXX")
printf 'Run directory: %s\n' "$run"
common=(--cheap "$cheap" --reference "$reference" --benchmark-repo "$benchmark" --nismo-repo "$nismo")
"$python" "$study/scripts/probe_local_reconstruction.py" "${common[@]}" \
    --output "$run/reconstruction" --all-cheap-rows --events "$@"
if $audit_only; then
    exit 0
fi

worker="$study/scripts/local_morphnis.py"
sampler_command=("$python" "$worker")
worker_options=()
if $move_adapt; then
    worker_options+=(--move-adapt)
fi
if [[ -n $bandwidth_scale ]]; then
    worker_options+=(--bandwidth-scale "$bandwidth_scale")
fi
if (( ${#worker_options[@]} )); then
    sampler_command=("$python" "$project_root/examples/lvk/bbh_move_adapt_worker.py" "${worker_options[@]}" "$worker")
fi
printf 'Morph pool: %s proposals. Bandwidth scale: %s. Move-weight adaptation: %s.\n' \
    "$morph_pool_size" "${bandwidth_scale:-demo default}" "$move_adapt"

failed=0
for event in "$@"; do
    printf -v label 'event_%03d' "$event"
    reconstructed="$run/reconstruction/$label"
    if ! "${sampler_command[@]}" "$event" "${common[@]}" \
        --data "$reconstructed/strain.npz" \
        --reconstruction-audit "$reconstructed/reconstruction_validation.json" \
        --output "$run/$label" --fit-seed "$((20261104 + event))" --seed "$((20262104 + event))" \
        --demo-settings --morph-phase --demo-pool-size "$morph_pool_size" --demo-moves de-rwalk \
        --nlive 100 --dlogz 0.1 --max-iterations 10000 --de-retries 3 --allow-heuristic-recovery; then
        printf 'Event %s did not complete normally. See %s/%s\n' "$event" "$run" "$label" >&2
        failed=1
    fi
done
printf 'Outputs: %s\n' "$run"
exit "$failed"
