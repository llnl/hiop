#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"
DRIVER_DIR=$(cd -- "$DRIVER_DIR" && pwd)
[[ -f "$DRIVER_DIR/BnBBoDriverEX_clean.py" ]] || { echo "Driver missing: $DRIVER_DIR" >&2; exit 1; }
[[ ${#DIMS[@]} -gt 0 && ${#KERNELS[@]} -gt 0 && ${#SEEDS[@]} -gt 0 && $P -gt 0 ]]
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT=$(cd -- "$OUTPUT_ROOT" && pwd)
campaign=$(mktemp -d "$OUTPUT_ROOT/bo_scalability_dim_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$campaign/scaling" "$campaign/logs"
cp "$HERE/config.sh" "$HERE/run.sbatch" "$campaign/"
printf '%s\n' "$DRIVER_DIR" > "$campaign/driver_dir.txt"
# Freeze the actual Python executable in use, including a virtual environment.
command -v "$PYTHON" > "$campaign/python.txt"
git -C "$DRIVER_DIR" rev-parse HEAD > "$campaign/git_commit.txt" 2>/dev/null || true
git -C "$DRIVER_DIR" status --short > "$campaign/git_status.txt" 2>/dev/null || true
printf 'kernel,nx,p,seed,bo_maxiter\n' > "$campaign/expected_runs.csv"
for d in "${DIMS[@]}"; do
    for kernel in "${KERNELS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            printf '%s,%s,%s,%s,%s\n' "$kernel" "$d" "$P" "$seed" "$BOITER" >> "$campaign/expected_runs.csv"
        done
    done
done
n=$(( ${#KERNELS[@]} * ${#SEEDS[@]} ))
extra=()
[[ $EXCLUSIVE == 0 ]] || extra+=(--exclusive)
[[ -z $ACCOUNT ]] || extra+=(--account="$ACCOUNT")
printf 'Campaign: %s\nSubmitting %d runs (%d arrays of %d tasks), p=%d\n' \
    "$campaign" "$((n * ${#DIMS[@]}))" "${#DIMS[@]}" "$n" "$P"
for d in "${DIMS[@]}"; do
    sbatch --parsable --job-name="bo_scalability_dim_d${d}" \
        --partition="$PARTITION" --time="$WALLTIME" \
        --nodes=1 --ntasks=1 --cpus-per-task="$((P + MASTER_CPUS))" \
        --array="0-$((n-1))%${ARRAY_LIMIT}" \
        --output="$campaign/logs/d${d}_%A_%a.out" \
        --error="$campaign/logs/d${d}_%A_%a.err" \
        "${extra[@]}" "${SBATCH_EXTRA[@]}" \
        "$campaign/run.sbatch" "$campaign" "$d" | tee -a "$campaign/job_ids.txt"
done
printf '\nAnalyze with:\n  python %q %q /path/to/bo_scalability_comp_campaign\n' "$HERE/summarize.py" "$campaign"
