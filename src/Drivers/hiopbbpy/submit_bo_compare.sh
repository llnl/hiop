#!/usr/bin/env bash
# Usage: ./submit_bo_compare.sh PROBLEM NSAMPLES MAXBOITER [NX]
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: $0 PROBLEM NSAMPLES MAXBOITER [NX]" >&2; exit 2
fi
problem=$1; nsamples=$2; boiter=$3
case "$problem" in
  Branin) fixed_nx=2 ;;
  Hartmann|HartmannLike) fixed_nx=6 ;;
  Shekel) fixed_nx=4 ;;
  SparseActive) fixed_nx=10 ;;
  *) fixed_nx=0 ;;
esac
nx=${4:-${fixed_nx}}
if [[ $nx == 0 ]]; then nx=2; fi
if (( fixed_nx > 0 )) && [[ $nx != "$fixed_nx" ]]; then
  echo "$problem requires NX=$fixed_nx" >&2; exit 2
fi

# ===================== EDIT EXPERIMENT SETTINGS HERE =====================
seed0=${SEED0:-42}
nseeds=${NSEEDS:-10}
read -r -a kernels <<< "${KERNELS:-se matern12 matern32 matern52}"
workers=${WORKERS:-2}
max_parallel=${MAX_PARALLEL:-8}
partition=${PARTITION:-pserial}
bank=${BANK:-}
maxiter=${BNB_MAXITER:-5000}
maxtime=${BNB_MAXTIME:-1800}
atol=${BNB_TOL:-0.01}
rtol=${REL_BNB_TOL:-0.01}
retrain=${NRETRAINGP:-1}
optmode=${OPT_MODE:-6}
# 0 = fixed BO budget. 0.01 restores the branch's native BnB-only stopping.
bo_stop_tol=${BO_STOP_TOL:-0}
# direct = evaluate the returned BnB minimizer. cv = native driver BnB-CV.
bnb_selection=${BNB_SELECTION:-direct}
# Common options for BOTH methods; e.g. for TiltedPeriodicTrend:
common_extra=(
  # --tilted_q 0.25
  # --tilted_theta 1.0
  # --tilted_c 0.15
  # --tilted_delta 0.01
)
# BnB-only and multistart-only options, if needed.
bnb_extra=(
  --no-bnb_warmstart
  # --diagnostics
)
ms_extra=()
# ========================================================================

[[ $problem =~ ^[A-Za-z][A-Za-z0-9_]*$ ]] || { echo 'Invalid problem name' >&2; exit 2; }
for v in "$nsamples" "$boiter" "$nx" "$workers" "$max_parallel" "$nseeds" "$maxiter" "$retrain"; do
  [[ $v =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer, got $v" >&2; exit 2; }
done
[[ $seed0 =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Invalid SEED0' >&2; exit 2; }
(( nsamples >= 2 && seed0+nseeds-1 <= 4294967295 )) || { echo 'Invalid sample count or seed range' >&2; exit 2; }
[[ $bnb_selection == direct || $bnb_selection == cv ]] || { echo 'BNB_SELECTION must be direct or cv' >&2; exit 2; }
(( ${#kernels[@]} > 0 )) || { echo 'No kernels specified' >&2; exit 2; }
for k in "${kernels[@]}"; do
  case "$k" in se|matern12|matern32|matern52) ;; *) echo "Invalid kernel: $k" >&2; exit 2;; esac
done
[[ $(printf '%s\n' "${kernels[@]}" | sort -u | wc -l) -eq ${#kernels[@]} ]] || { echo 'Duplicate kernel' >&2; exit 2; }
cpus=$((workers+1))
if [[ $partition == pserial ]] && (( cpus > 36 )); then
  echo 'Too many CPUs for Dane pserial' >&2; exit 2
fi
if [[ $partition == pdebug && -z ${WALLTIME:-} ]]; then
  echo 'For pdebug, set an explicit short WALLTIME; use pserial for normal campaigns.' >&2; exit 2
fi
# Accept decimal BnB time limits and compute a conservative integer budget.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=$(command -v "${PYTHON:-python}")
[[ $python == /* ]] || python="$PWD/$python"
seconds=$("$python" -c 'import math,sys; b,t,a,r,s=map(float,sys.argv[1:]); assert all(map(math.isfinite,(b,t,a,r,s))) and t>0 and min(a,r,s)>=0; print(math.ceil(b*t+3600))' "$boiter" "$maxtime" "$atol" "$rtol" "$bo_stop_tol")
if [[ -n ${WALLTIME:-} ]]; then
  walltime=$WALLTIME
else
  if [[ $partition == pserial ]] && (( seconds > 168*3600 )); then
    echo 'Estimated budget exceeds pserial limit; reduce BNB_MAXTIME or specify WALLTIME.' >&2; exit 2
  elif [[ $partition == pbatch ]] && (( seconds > 24*3600 )); then
    echo 'Estimated budget exceeds pbatch limit; use pserial or specify WALLTIME.' >&2; exit 2
  fi
  printf -v walltime '%d-%02d:%02d:%02d' "$((seconds/86400))" "$((seconds/3600%24))" "$((seconds/60%60))" "$((seconds%60))"
fi
driver=${DRIVER:-$PWD/BnBBoDriverEX_clean.py}
[[ -f $driver ]] || { echo "Driver not found: $driver (cd to driver directory or set DRIVER)" >&2; exit 2; }
driver=$(realpath "$driver")
repo=$(git -C "$(dirname "$driver")" rev-parse --show-toplevel)
head=$(git -C "$repo" rev-parse HEAD)
remote=$(git -C "$repo" rev-parse --verify refs/remotes/origin/branch-bound-multistart-comp 2>/dev/null || true)
if [[ -n $remote && $remote != "$head" ]]; then
  echo "WARNING: local HEAD differs from last fetched origin/branch-bound-multistart-comp; snapshotting local source." >&2
fi
root=${RESULTS_DIR:-$PWD/bo_results}
mkdir -p "$root"; root=$(cd "$root" && pwd -P)
campaign=$(mktemp -d "$root/${problem}_d${nx}_${nsamples}_${boiter}_XXXXXX")
mkdir -p "$campaign/logs"
"$python" "$script_dir/prepare_bo_campaign.py" "$repo" "$driver" "$campaign/source"
# Snapshot the job script and all option arrays: editing the originals later cannot change queued jobs.
cp "$script_dir/run_bo_compare.sbatch" "$campaign/run_bo_compare.sbatch"
{
  declare -p workers maxiter maxtime atol rtol retrain optmode bo_stop_tol bnb_selection common_extra bnb_extra ms_extra
} > "$campaign/driver_options.sh"
{
  printf 'commit=%s\nbranch=%s\ndriver=%s\npython=%s\npartition=%s\nwalltime=%s\n' "$head" "$(git -C "$repo" branch --show-current)" "$driver" "$python" "$partition" "$walltime"
  git -C "$repo" status --short -- src/hiopbbpy "${driver#"$repo"/}"
} > "$campaign/provenance.txt"
manifest="$campaign/manifest.csv"
printf '%s\n' 'task_id,problem,nx,nsamples,maxboiter,kernel,seed,method,relative_run_dir' > "$manifest"
task=0
for (( seed=seed0; seed<seed0+nseeds; seed++ )); do
  for kernel in "${kernels[@]}"; do
    for method in multistart bnb; do
      rel="seed_${seed}/${kernel}/${method}"
      mkdir -p "$campaign/$rel"
      printf '%s\n' "$task,$problem,$nx,$nsamples,$boiter,$kernel,$seed,$method,$rel" >> "$manifest"
      task=$((task+1))
    done
  done
done
account=(); if [[ -n $bank ]]; then account=(--account="$bank"); fi
printf 'Campaign: %s\nCommit: %s\nSubmitting %d jobs, %d simultaneous, %d CPUs/job, partition=%s, walltime=%s\n' "$campaign" "$head" "$task" "$max_parallel" "$cpus" "$partition" "$walltime"
if [[ ${DRY_RUN:-0} == 1 ]]; then
  echo 'DRY_RUN=1: campaign prepared, no Slurm submission.'; exit 0
fi
jobid=$(sbatch --parsable --array="0-$((task-1))%$max_parallel" --partition="$partition" \
  --time="$walltime" --cpus-per-task="$cpus" "${account[@]}" \
  --chdir="$campaign" --output="$campaign/logs/%A_%a.out" --error="$campaign/logs/%A_%a.err" \
  "$campaign/run_bo_compare.sbatch" "$campaign" "$(basename "$driver")" "$python")
printf '%s\n' "$jobid" > "$campaign/slurm_jobid.txt"
printf 'Slurm array: %s\n' "$jobid"
