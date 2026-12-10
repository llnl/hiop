#!/usr/bin/env bash
# Run from the directory containing BnBBoDriverEX_clean.py, or set DRIVER.

# Example with env vars:
# > BANK=hiop PARTITION=pdebug BNB_MAXTIME=25000 BNB_MAXITER=5000 BNB_TOL=0.01 REL_BNB_TOL=0.01 NRETRAINGP=1 OPT_MODE=6 WORKERS=2 MAX_PARALLEL=8 NSEED=4 ./submit_lcb_compare.sh Michalewicz 10 10 2
# >  BANK=hiop PARTITION=pserial BNB_MAXTIME=120 BNB_MAXITER=5000 BNB_TOL=1e-3 REL_BNB_TOL=1e-3 NRETRAINGP=1 OPT_MODE=6 WORKERS=2 MAX_PARALLEL=20  NSEED=4 WALLTIME=01:59:00 ./submit_lcb_compare.sh Hartmann 20 30 6
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: $0 PROBLEM NSAMPLES MAXBOITER NX" >&2
  exit 2
fi
problem=$1; nsamples=$2; boiter=$3; nx=$4
#case "$problem" in
#  Branin) fixed_nx=2 ;;
#  Hartmann|HartmannLike) fixed_nx=6 ;;
#  Shekel) fixed_nx=4 ;;
#  TiltedPeriodicTrend) fixed_nx=8 ;;
#  SparseActive) fixed_nx=10 ;;
#  QuadraticShift|Periodic|Michalewicz) fixed_nx=0 ;;
#  *) echo "Unknown problem: $problem" >&2; exit 2 ;;
#esac
#if (( fixed_nx > 0 )); then
#  nx=${4:-$fixed_nx}
#  [[ $nx == "$fixed_nx" ]] || { echo "$problem requires NX=$fixed_nx" >&2; exit 2; }
#else
#  nx=${4:-2}
#fi

workers=${WORKERS:-2}; parallel=${MAX_PARALLEL:-4}
seed0=${SEED0:-42}; nseed=${NSEED:-${NSEEDS:-10}}
maxiter=${BNB_MAXITER:-5000}; maxtime=${BNB_MAXTIME:-1800}
atol=${BNB_TOL:-0.01}; rtol=${REL_BNB_TOL:-0.01}
retrain=${NRETRAINGP:-5}; optmode=${OPT_MODE:-6}
partition=${PARTITION:-pserial}
for value in "$nsamples" "$boiter" "$nx" "$workers" "$parallel" "$maxiter" "$maxtime" "$retrain"; do
  [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer, got $value" >&2; exit 2; }
done
[[ $seed0 =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'SEED0 must be nonnegative integer' >&2; exit 2; }
[[ $nseed =~ ^[1-9][0-9]*$ ]] || {
  echo 'NSEED must be a positive integer' >&2
  exit 2
}
(( seed0 + nseed - 1 <= 4294967295 )) || {
  echo 'Seed range exceeds NumPy seed limit' >&2
  exit 2
}
(( nsamples >= 2 )) || { echo 'NSAMPLES must be >= 2' >&2; exit 2; }
if (( parallel > 4 * nseed )); then
  parallel=$((4 * nseed))
fi
# Reserve one core for the BO master and one for each worker.
cpus=$((workers + 1))
if [[ $partition == pserial ]] && (( cpus > 36 )); then
  echo 'Dane pserial allows at most 36 cores/job' >&2; exit 2
fi
# One BnB time budget per iteration, plus 1h for training, initialization, drain, etc.
seconds=$((boiter * maxtime + 3600))
if [[ -z ${WALLTIME:-} ]]; then
  if [[ $partition == pserial ]] && (( seconds > 168*3600 )); then
    echo 'Estimated time exceeds Dane pserial limit (168h); reduce BNB_MAXTIME or BO iterations, or explicitly set WALLTIME.' >&2; exit 2
  elif [[ $partition == pbatch ]] && (( seconds > 24*3600 )); then
    echo 'Estimated time exceeds Dane pbatch limit (24h); use pserial or explicitly set WALLTIME.' >&2; exit 2
  fi
  printf -v walltime '%d-%02d:%02d:%02d' "$((seconds/86400))" "$((seconds/3600%24))" "$((seconds/60%60))" "$((seconds%60))"
else
  walltime=$WALLTIME
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
driver=${DRIVER:-$PWD/BnBBoDriverEX_clean.py}
[[ -f $driver ]] || { echo "Driver not found: $driver (set DRIVER or cd to the driver directory)" >&2; exit 2; }
driver=$(realpath "$driver")
python=$(command -v "${PYTHON:-python}")
# Do not resolve a venv Python symlink: that could leave the virtual environment.
[[ $python == /* ]] || python="$PWD/$python"
[[ -x $python ]] || { echo "Python not executable: $python" >&2; exit 2; }
root=${RESULTS_DIR:-$PWD/lcb_results}
mkdir -p -- "$root"
root=$(cd -- "$root" && pwd -P)
campaign=$(mktemp -d "$root/${problem}_d${nx}_${nsamples}_${boiter}_XXXXXX")
mkdir -p "$campaign/logs"
manifest=$campaign/manifest.csv
printf '%s\n' 'task_id,problem,nx,nsamples,maxboiter,kernel,seed,nretraingp,optmode,bnbtol,relbnbtol,bnbmaxiter,bnbmaxtime,num_workers,n_start,beta,relative_csv' > "$manifest"
task=0
for (( seed=seed0; seed<seed0+nseed; seed++ )); do
  mkdir -p "$campaign/seed_$seed"
  for kernel in se matern12 matern32 matern52; do
    name="${problem}_${nsamples}_${boiter}_${kernel}.csv"
    printf '%s\n' "$task,$problem,$nx,$nsamples,$boiter,$kernel,$seed,$retrain,$optmode,$atol,$rtol,$maxiter,$maxtime,$workers,10,3,seed_$seed/$name" >> "$manifest"
    task=$((task + 1))
  done
done
# Record code provenance when the driver belongs to a git checkout.
{
  printf 'driver=%s\npython=%s\npartition=%s\nwalltime=%s\ncpus_per_task=%s\n' "$driver" "$python" "$partition" "$walltime" "$cpus"
  git -C "$(dirname "$driver")" rev-parse HEAD 2>/dev/null || true
  git -C "$(dirname "$driver")" status --short 2>/dev/null || true
} > "$campaign/provenance.txt"
account=()
if [[ -n ${BANK:-} ]]; then account=(--account="$BANK"); fi
printf 'Campaign: %s\n' "$campaign"
printf 'Submitting %s tasks (%s simultaneous), %s cores/task, partition=%s, walltime=%s\n' "$task" "$parallel" "$cpus" "$partition" "$walltime"
jobid=$(sbatch --parsable --array="0-$((task-1))%$parallel" --partition="$partition" \
  --time="$walltime" --cpus-per-task="$cpus" "${account[@]}" \
  --chdir="$(dirname "$driver")" \
  --output="$campaign/logs/%A_%a.out" --error="$campaign/logs/%A_%a.err" \
  "$script_dir/run_lcb_compare.sbatch" "$campaign" "$driver" "$python")
printf '%s\n' "$jobid" > "$campaign/slurm_jobid.txt"
printf 'Slurm array: %s\n' "$jobid"
