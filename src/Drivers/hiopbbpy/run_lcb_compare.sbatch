#!/usr/bin/env bash
#SBATCH --job-name=lcbcmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --partition=pbatch
#SBATCH --time=02:00:00
# submit_lcb_compare.sh overrides array, walltime, CPU count and log paths.
set -euo pipefail
campaign=$1; driver=$2; python=$3
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$campaign/manifest.csv")
IFS=, read -r task problem nx nsamples boiter kernel seed retrain optmode atol rtol maxiter maxtime workers nstart beta relative_csv <<< "$line"
[[ $task == "$SLURM_ARRAY_TASK_ID" && -n $relative_csv ]] || { echo 'Invalid manifest row' >&2; exit 2; }
(( SLURM_CPUS_PER_TASK >= workers + 1 )) || { echo 'Insufficient allocated CPUs' >&2; exit 2; }
out="$campaign/$relative_csv"
status="$out.status"
# Do not overwrite previous data, including when a job is requeued.
[[ ! -e $out ]] || { echo "Refusing to overwrite $out; use a new campaign" >&2; exit 2; }
printf 'running\n' > "$status"
trap 'rc=$?; printf "exit:%s\n" "$rc" > "$status"' EXIT
# Each Python worker uses one BLAS/OpenMP thread, not a full node.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONHASHSEED="$seed"
cd -- "$(dirname "$driver")"
echo "Task $task: problem=$problem nx=$nx kernel=$kernel seed=$seed output=$out"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  "$python" -u "$driver" \
  --problem "$problem" --nx "$nx" --nsamples "$nsamples" --boiter "$boiter" \
  --gp_kernel "$kernel" --seed "$seed" --nretraingp "$retrain" \
  --optmode "$optmode" --bnbtol "$atol" --relbnbtol "$rtol" \
  --bnbmaxiter "$maxiter" --bnbmaxtime "$maxtime" --num_workers "$workers" \
  --bo_batch_size 1 --bnb_compare --no-bnb --no-bnb_warmstart \
  --no-save_data --no-make_plts --bnb_compare_file "$out" --n_start 100
