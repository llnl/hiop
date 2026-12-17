# Edit this file before submitting.
WORKERS=(16 32 64)
KERNELS=(se matern12 matern32 matern52)  # e.g. (matern32) for only 30 jobs
SEEDS=(42 43 44 45 46)
PROBLEM=Michalewicz
NX=5
NSAMPLES=20
BOITER=30
NRETRAINGP=1
OPTMODE=6
BNBTOL=1e-2
RELBNBTOL=1e-2
BNBMAXITER=2000

# Default BnB time limit (seconds)
BNBMAXTIME=180
# Kernel-specific BnB time limits
declare -A BNBMAXTIME_BY_KERNEL=(
    [se]=180
    [matern12]=180
    [matern32]=180
    [matern52]=180
)

BATCH_MAX_ADD=1
WARMSTART=1
WARMSTART_FACTOR=2
BO_STOP_TOL=0

MS_START_FACTOR=4
MS_BATCH_SIZE=1
# Multistart batching strategy: 0 = original multistart / Kriging believer. 1 = conditional-variance batching
MS_CV=1

# Common CV settings for both BnB-CV and MS-CV.
CV_DELTA=0.25
CV_DUPLICATE_TOL=1e-2
CV_VARIANCE_RTOL=1e-2
CV_EXCLUDE_TRAINING=0

HIOP_EXTRA=()  # e.g. (--bbob_instance 1) or (--tilted_q 0.25)
BNB_EXTRA=()
MS_EXTRA=()

# Slurm options, same defaults as bo_scalability_comp.
PARTITION=pbatch
ACCOUNT=hiop
WALLTIME=05:00:00
MS_WALLTIME=02:00:00
# Override BnB walltime by worker count if needed.
declare -A WALLTIME_BY_P=([16]=04:00:00 [32]=03:30:00 [64]=03:00:00)
ARRAY_LIMIT=20  # per worker-count/algorithm array
EXCLUSIVE=1
MASTER_CPUS=1
SBATCH_EXTRA=()
SRUN_EXTRA=(--cpu-bind=cores)
DRIVER_DIR=${DRIVER_DIR:-$HERE/..}
PYTHON=${PYTHON:-python}
OUTPUT_ROOT=${OUTPUT_ROOT:-$HERE/results}
