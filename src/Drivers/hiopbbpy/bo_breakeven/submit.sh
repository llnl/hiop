#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"
DRIVER_DIR=$(cd -- "$DRIVER_DIR" && pwd)
[[ -f "$DRIVER_DIR/BnBBoDriverEX_clean.py" ]] || { echo "Driver missing: $DRIVER_DIR" >&2; exit 1; }
[[ ${#WORKERS[@]} -gt 0 && ${#KERNELS[@]} -gt 0 && ${#SEEDS[@]} -gt 0 ]]
[[ $MS_BATCH_SIZE -ge 1 && $BATCH_MAX_ADD -ge 1 ]]
PYTHON=$(command -v "$PYTHON")
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT=$(cd -- "$OUTPUT_ROOT" && pwd)
campaign=$(mktemp -d "$OUTPUT_ROOT/bo_breakeven_${PROBLEM}_d${NX}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$campaign/timings" "$campaign/logs"
cp "$HERE/config.sh" "$HERE/run.sbatch" "$HERE/summarize.py" "$campaign/"
printf '%s\n' "$DRIVER_DIR" > "$campaign/driver_dir.txt"
printf '%s\n' "$PYTHON" > "$campaign/python.txt"
git -C "$DRIVER_DIR" rev-parse HEAD > "$campaign/git_commit.txt" 2>/dev/null || true
git -C "$DRIVER_DIR" status --short > "$campaign/git_status.txt" 2>/dev/null || true

echo 'kernel,p,seed,algorithm,bo_maxiter,problem,nx,nsamples' > "$campaign/expected_runs.csv"
for p in "${WORKERS[@]}"; do
  for algo in bnb multistart; do
    for kernel in "${KERNELS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$kernel" "$p" "$seed" "$algo" "$BOITER" "$PROBLEM" "$NX" "$NSAMPLES" >> "$campaign/expected_runs.csv"
      done
    done
  done
done
n=$(( ${#KERNELS[@]} * ${#SEEDS[@]} ))
extra=()
[[ $EXCLUSIVE == 0 ]] || extra+=(--exclusive)
[[ -z $ACCOUNT ]] || extra+=(--account="$ACCOUNT")
printf 'Campaign: %s\n' "$campaign"
printf 'Submitting %d runs (%d arrays of %d tasks)\n' "$((2*n*${#WORKERS[@]}))" "$((2*${#WORKERS[@]}))" "$n"
# Each method runs in its own Slurm job, never --bnb_compare.
for p in "${WORKERS[@]}"; do
  for algo in bnb multistart; do
    walltime=${WALLTIME_BY_P[$p]:-$WALLTIME}
    [[ $algo == bnb ]] || walltime=$MS_WALLTIME
    sbatch --parsable --job-name="be_${PROBLEM}_d${NX}_${algo}_p${p}" \
      --partition="$PARTITION" --time="$walltime" \
      --nodes=1 --ntasks=1 --cpus-per-task="$((p+MASTER_CPUS))" \
      --array="0-$((n-1))%${ARRAY_LIMIT}" \
      --output="$campaign/logs/${algo}_p${p}_%A_%a.out" \
      --error="$campaign/logs/${algo}_p${p}_%A_%a.err" \
      "${extra[@]}" "${SBATCH_EXTRA[@]}" \
      "$campaign/run.sbatch" "$campaign" "$p" "$algo" | tee -a "$campaign/job_ids.txt"
  done
done
printf '\nAnalyze with:\n python %q %q\n' "$HERE/summarize.py" "$campaign"
