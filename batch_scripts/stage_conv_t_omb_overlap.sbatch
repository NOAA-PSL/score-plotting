#!/bin/bash
#SBATCH --job-name=stage_conv_t_omb_overlap
#SBATCH --output=stage_conv_t_omb_overlap%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=3:00:00
#SBATCH --partition=batch
#SBATCH --mail-type=FAIL

# Stage one figure for the website (see cron/README.md, "Staging one figure for
# the website"): draw the conventional temperature O-B overlap figure, check it
# and its data coverage in score-db, and publish it with a manifest and checksums
# to $SCORE_PLOTTING_RESULTS/outbox/conv_t_omb_overlap/, where the on-prem pull
# (onprem/score_pull.sh) fetches it. Arguments after the script name go to
# stage_figure, e.g. sbatch ... stage_conv_t_omb_overlap.sbatch --allow-older
# A failed check fails the job, so Slurm sends the FAIL mail to the --mail-user
# given in SCORE_PLOTTING_SBATCH_OPTIONS (never written here).
# Partition batch: one small figure (minutes of work) should not wait behind
# the long figure jobs on the single, busy medmem node; the cost is the boot
# delay of the powered-down batch nodes, which does not count against the time
# limit.

source "$HOME/.bash_profile"
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

# run the code of the checkout that submitted the job (cron/submit.sh sets
# SCORE_PLOTTING), not whichever copy is installed in the environment
if [[ -n ${SCORE_PLOTTING:-} ]]; then
    export PYTHONPATH="$SCORE_PLOTTING/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# one MPI rank draws the figure; the exit status is the job's
mpiexec -n 1 python -m score_plotting.core_scripts.stage_figure "$@"
