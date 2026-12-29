#!/bin/bash
# Runs a job on a Slurm cluster, one worker a node, each on all of its node's cores:
#
#     sbatch --nodes=100 tools/cluster.sbatch /shared/job
#
# Submit it again to finish what a crash or the time limit left; finished parts are kept.
#SBATCH --job-name=lagp
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
set -eu
dir=$1
export BIN=${LAGP_CLUSTER:-$PWD/bin/lagp-cluster}
# Slurm keeps the job id when it requeues, and a claim from before the restart would stand in the way.
export RUN=$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
# A dead node must not take the others with it.
srun --kill-on-bad-exit=0 --no-kill bash -c \
  'BLOOD_THREADS=${SLURM_CPUS_ON_NODE:-0} "$BIN" work "$1" "$RUN" "$SLURM_PROCID" "$SLURM_NTASKS"' _ "$dir" || true
"$BIN" join "$dir" "$dir/out.bin"
