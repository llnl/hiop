#!/usr/bin/env bash
#SBATCH --job-name=bocmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --partition=pserial
#SBATCH --time=12:00:00
# Submit using submit_bo_compare.sh, which supplies array size/time/CPU count.
set -euo pipefail
campaign=$1; driver=$2; python=$3
source "$campaign/driver_options.sh"
line=$(sed -n "$((SLURM_ARRAY_TASK_ID+2))p" "$campaign/manifest.csv")
IFS=, read -r task problem nx nsamples boiter kernel seed method rel <<< "$line"
[[ $task == "$SLURM_ARRAY_TASK_ID" && -n $rel ]] || { echo 'Invalid manifest row' >&2; exit 2; }
(( SLURM_CPUS_PER_TASK >= workers+1 )) || { echo 'Insufficient allocated CPUs' >&2; exit 2; }
run="$campaign/$rel"
[[ ! -e $run/history.csv && ! -e $run/job_status.txt ]] || { echo "Refusing to overwrite $run" >&2; exit 2; }
printf 'running\n' > "$run/job_status.txt"
trap 'rc=$?; printf "exit:%s\n" "$rc" > "$run/job_status.txt"' EXIT
export BO_RUN_DIR="$run" BO_STOP_TOL="$bo_stop_tol" BO_BNB_SELECTION="$bnb_selection"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONHASHSEED="$seed" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$campaign/source${PYTHONPATH:+:$PYTHONPATH}"
case "$method" in
  multistart) method_opts=("${ms_extra[@]}" --no-bnb) ;;
  bnb) method_opts=("${bnb_extra[@]}" --bnb) ;;
  *) echo 'Invalid method' >&2; exit 2 ;;
esac
# Run each method in its own directory (driver creates relative data directories).
cd "$run"
cmd=("$python" -u "$campaign/source/$driver"
    "${common_extra[@]}" "${method_opts[@]}"
    --problem "$problem" --nx "$nx" --nsamples "$nsamples" --boiter "$boiter"
    --gp_kernel "$kernel" --seed "$seed" --nretraingp "$retrain"
    --optmode "$optmode" --bnbtol "$atol" --relbnbtol "$rtol"
    --bnbmaxiter "$maxiter" --bnbmaxtime "$maxtime" --num_workers "$workers"
    --bo_batch_size 1 --bo_bnb_batch_max_add 1 --no-bnb_compare --no-save_data --no-make_plts --no-mpimode)
printf '%q ' "${cmd[@]}" > command.sh; printf '\n' >> command.sh
printf 'Task %s: %s %s seed=%s, method=%s\n' "$task" "$problem" "$kernel" "$seed" "$method"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" "${cmd[@]}"
