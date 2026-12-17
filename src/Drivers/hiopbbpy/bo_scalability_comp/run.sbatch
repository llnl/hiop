#!/usr/bin/env bash
set -euo pipefail
campaign=$1
p=$2
HERE=$campaign
source "$campaign/config.sh"
cd -- "$(cat "$campaign/driver_dir.txt")"

# Array mapping: kernel outer loop, seed inner loop.
id=${SLURM_ARRAY_TASK_ID:?Missing array task ID}
ns=${#SEEDS[@]}
kernel=${KERNELS[$((id / ns))]}
seed=${SEEDS[$((id % ns))]}

# Avoid nested thread parallelism inside the p worker processes.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1
export HIOP_BO_STOP_TOL="$BO_STOP_TOL"

if [[ $WARMSTART == 1 ]]; then
    warm=(--bnb_warmstart --bnb_warmstart_nodes "$((WARMSTART_FACTOR * p))")
    tag=warmstart
else
    warm=(--no-bnb_warmstart)
    tag=coldstart
fi
csv="$campaign/scaling/${kernel}_p${p}_s${seed}_${tag}_${SLURM_JOB_ID}.csv"
echo "kernel=$kernel p=$p seed=$seed csv=$csv"
echo "python=$(command -v "$PYTHON")"

# The original driver writes the CSV on completion, not after every iteration.
# A marker records successful process exit, independently of CSV creation.
srun -N 1 -n 1 -c "${SLURM_CPUS_PER_TASK}" "${SRUN_EXTRA[@]}" \
    "$PYTHON" -u BnBBoDriverEX_clean.py \
    --bnb --no-bnb_compare \
    --problem "$PROBLEM" \
    --nx "$NX" --nsamples "$NSAMPLES" --boiter "$BOITER" \
    --gp_kernel "$kernel" --seed "$seed" \
    --nretraingp "$NRETRAINGP" --optmode "$OPTMODE" \
    --bnbtol "$BNBTOL" --relbnbtol "$RELBNBTOL" \
    --bnbmaxiter "$BNBMAXITER" --bnbmaxtime "$BNBMAXTIME" \
    --num_workers "$p" --bo_batch_size "$p" \
    --bo_bnb_batch_max_add "$BATCH_MAX_ADD" \
    "${warm[@]}" \
    --no-save_data --no-make_plts --no-mpimode \
    "${HIOP_EXTRA[@]}" \
    --bo_timing_file "$csv"
[[ -s "$csv" ]] || { echo "Missing timing CSV: $csv" >&2; exit 1; }
touch "$csv.done"
