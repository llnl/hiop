# Edit this file before submitting. Bash syntax; no sbatch directives needed.
# Experiment matrix
WORKERS=(1 4 16 64)
KERNELS=(se matern12 matern32 matern52)
SEEDS=(42 43 44 45 46)


# HiOp BO/BnB options
PROBLEM=TiltedPeriodicTrend
NX=8
NSAMPLES=20
BOITER=30
NRETRAINGP=1
OPTMODE=6
BNBTOL=1e-3
RELBNBTOL=1e-3
BNBMAXITER=2000
BNBMAXTIME=5000
BATCH_MAX_ADD=1
WARMSTART=1             # 1: enabled; 0: disabled
WARMSTART_FACTOR=2      # target partition size = factor * p
BO_STOP_TOL=0           # fixed BO iteration count; needs timing instrumentation
HIOP_EXTRA=()           # e.g. (--tilted_q 0.25 --tilted_theta 1.0)

# Slurm options (Dane defaults; adjust to site/allocation)
PARTITION=pbatch
ACCOUNT=hiop

WALLTIME=04:00:00       # default walltime
declare -A WALLTIME_BY_P=(
    [1]=18:00:00
    [4]=10:00:00
    [16]=04:00:00
    [64]=04:00:00
)

ARRAY_LIMIT=4           # at most this many active jobs PER worker-count array
EXCLUSIVE=1             # isolate timing runs; set 0 for shared nodes
MASTER_CPUS=1           # request p + MASTER_CPUS cores
SBATCH_EXTRA=()         # e.g. (--qos=normal --mem=32G)
SRUN_EXTRA=(--cpu-bind=cores)

# Invoke submit.sh from the directory containing BnBBoDriverEX_clean.py,
# or set DRIVER_DIR explicitly to that directory. Activate your venv first.
DRIVER_DIR=${DRIVER_DIR:-$PWD}
PYTHON=${PYTHON:-python}
OUTPUT_ROOT=${OUTPUT_ROOT:-$HERE/results}
