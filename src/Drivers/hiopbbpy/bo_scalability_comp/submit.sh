#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"

# A fresh campaign avoids mixing experiments with different settings.
DRIVER_DIR=$(cd -- "$DRIVER_DIR" && pwd)
[[ -f "$DRIVER_DIR/BnBBoDriverEX_clean.py" ]] || { echo "Driver missing: $DRIVER_DIR" >&2; exit 1; }
[[ ${#WORKERS[@]} -gt 0 && ${#KERNELS[@]} -gt 0 && ${#SEEDS[@]} -gt 0 ]]
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT=$(cd -- "$OUTPUT_ROOT" && pwd)
campaign=$(mktemp -d "$OUTPUT_ROOT/bo_scalability_comp_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$campaign/scaling" "$campaign/logs"
cp "$HERE/config.sh" "$HERE/run.sbatch" "$campaign/"
printf '%s\n' "$DRIVER_DIR" > "$campaign/driver_dir.txt"
# Store exact checkout identity when available; not a guarantee of a clean tree.
git -C "$DRIVER_DIR" rev-parse HEAD > "$campaign/git_commit.txt" 2>/dev/null || true
git -C "$DRIVER_DIR" status --short > "$campaign/git_status.txt" 2>/dev/null || true

echo 'kernel,p,seed,bo_maxiter' > "$campaign/expected_runs.csv"
for p in "${WORKERS[@]}"; do
    for kernel in "${KERNELS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            printf '%s,%s,%s,%s\n' "$kernel" "$p" "$seed" "$BOITER" >> "$campaign/expected_runs.csv"
        done
    done
done
n=$(( ${#KERNELS[@]} * ${#SEEDS[@]} ))
extra=()
[[ $EXCLUSIVE == 0 ]] || extra+=(--exclusive)
[[ -z $ACCOUNT ]] || extra+=(--account="$ACCOUNT")
printf 'Campaign: %s\n' "$campaign"
printf 'Submitting %d runs (%d arrays of %d tasks)\n' "$((n * ${#WORKERS[@]}))" "${#WORKERS[@]}" "$n"


for p in "${WORKERS[@]}"; do
    walltime="${WALLTIME_BY_P[$p]:-$WALLTIME}"

    echo "Submitting p=${p} with walltime=${walltime}"

    sbatch --parsable --job-name="bo_scalability_comp_p${p}" \
        --partition="$PARTITION" --time="$walltime" \
        --nodes=1 --ntasks=1 --cpus-per-task="$((p + MASTER_CPUS))" \
        --array="0-$((n-1))%${ARRAY_LIMIT}" \
        --output="$campaign/logs/p${p}_%A_%a.out" \
        --error="$campaign/logs/p${p}_%A_%a.err" \
        "${extra[@]}" "${SBATCH_EXTRA[@]}" \
        "$campaign/run.sbatch" "$campaign" "$p" | tee -a "$campaign/job_ids.txt"
done
printf '\nAnalyze with:\n  python %q %q\n' "$HERE/summarize.py" "$campaign"
