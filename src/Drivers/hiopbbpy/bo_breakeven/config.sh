# Edit this file before submitting.
WORKERS=(16 32 64)
KERNELS=(se matern12 matern32 matern52)  # e.g. (matern32) for only 30 jobs
SEEDS=(42 43 44 45 46)
PROBLEM=Shekel
NX=4
NSAMPLES=20
BOITER=30
NRETRAINGP=1
OPTMODE=6
BNBTOL=1e-2
RELBNBTOL=1e-2
BNBMAXITER=2000
BNBMAXTIME=30
BATCH_MAX_ADD=1
WARMSTART=1
WARMSTART_FACTOR=2
BO_STOP_TOL=0  # requires boalgorithm.py to honor HIOP_BO_STOP_TOL
MS_START_FACTOR=4
MS_BATCH_SIZE=1
HIOP_EXTRA=()  # e.g. (--bbob_instance 1) or (--tilted_q 0.25)
BNB_EXTRA=()
MS_EXTRA=()

# Slurm options, same defaults as bo_scalability_comp.
PARTITION=pbatch
ACCOUNT=hiop
WALLTIME=03:00:00
MS_WALLTIME=01:00:00
# Override BnB walltime by worker count if needed.
declare -A WALLTIME_BY_P=([16]=03:00:00 [32]=02:00:00 [64]=02:00:00)
ARRAY_LIMIT=20  # per worker-count/algorithm array
EXCLUSIVE=1
MASTER_CPUS=1
SBATCH_EXTRA=()
SRUN_EXTRA=(--cpu-bind=cores)
DRIVER_DIR=${DRIVER_DIR:-$HERE/..}
PYTHON=${PYTHON:-python}
OUTPUT_ROOT=${OUTPUT_ROOT:-$HERE/results}
