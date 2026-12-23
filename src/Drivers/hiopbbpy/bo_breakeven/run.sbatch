#!/usr/bin/env bash
set -euo pipefail
campaign=$1
p=$2
algo=$3
HERE=$campaign
source "$campaign/config.sh"
cd -- "$(cat "$campaign/driver_dir.txt")"
PYTHON=$(cat "$campaign/python.txt")
id=${SLURM_ARRAY_TASK_ID:?Missing array task ID}
ns=${#SEEDS[@]}
kernel=${KERNELS[$((id / ns))]}
seed=${SEEDS[$((id % ns))]}
# Select kernel-specific BnB time limit
bnbmaxtime=${BNBMAXTIME_BY_KERNEL[$kernel]:-$BNBMAXTIME}

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1
export HIOP_BO_STOP_TOL="$BO_STOP_TOL"

cv_options=(--cv_delta "$CV_DELTA" --cv_duplicate_tol "$CV_DUPLICATE_TOL" --cv_variance_rtol "$CV_VARIANCE_RTOL")

if [[ $CV_EXCLUDE_TRAINING == 1 ]]; then
    cv_options+=(--cv_exclude_training)
else
    cv_options+=(--no-cv_exclude_training)
fi

case "$algo" in
    bnb)
        method=(--bnb --bo_batch_size "$p" --bo_bnb_batch_max_add "$BATCH_MAX_ADD" "${cv_options[@]}")
        if [[ $WARMSTART == 1 ]]; then
            method+=(--bnb_warmstart --bnb_warmstart_nodes "$((WARMSTART_FACTOR*p))")
        else
            method+=(--no-bnb_warmstart)
        fi
        method+=("${BNB_EXTRA[@]}")
        ;;
    multistart)
        method=(--no-bnb --no-bnb_warmstart --n_start "$((MS_START_FACTOR*p))")
        if [[ $MS_CV == 1 ]]; then
            method+=(--ms_cv --bo_batch_size "$p" --bo_bnb_batch_max_add "$BATCH_MAX_ADD" "${cv_options[@]}")
        else
            method+=(--no-ms_cv --bo_batch_size "$MS_BATCH_SIZE" --bo_bnb_batch_max_add 1)
        fi
        method+=("${MS_EXTRA[@]}")
        ;;
    *)
        echo "Unknown algorithm: $algo" >&2
        exit 1
        ;;
esac

csv="$campaign/timings/${kernel}_p${p}_s${seed}_${algo}_${SLURM_JOB_ID}.csv"
echo "problem=$PROBLEM nx=$NX kernel=$kernel p=$p seed=$seed algorithm=$algo csv=$csv"
echo "python=$PYTHON"
echo "Method options: ${method[*]}"
srun -N 1 -n 1 -c "${SLURM_CPUS_PER_TASK}" "${SRUN_EXTRA[@]}" \
  "$PYTHON" -u BnBBoDriverEX_clean.py \
  --no-bnb_compare --problem "$PROBLEM" --nx "$NX" \
  --nsamples "$NSAMPLES" --boiter "$BOITER" --gp_kernel "$kernel" --seed "$seed" \
  --nretraingp "$NRETRAINGP" --optmode "$OPTMODE" \
  --bnbtol "$BNBTOL" --relbnbtol "$RELBNBTOL" \
  --bnbmaxiter "$BNBMAXITER" --bnbmaxtime "$bnbmaxtime" \
  --num_workers "$p" "${method[@]}" \
  --no-save_data --no-make_plts --no-mpimode "${HIOP_EXTRA[@]}" \
  --bo_timing_file "$csv"
[[ -s "$csv" ]] || { echo "Missing timing CSV: $csv" >&2; exit 1; }
touch "$csv.done"
