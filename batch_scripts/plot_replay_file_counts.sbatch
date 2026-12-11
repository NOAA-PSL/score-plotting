#!/bin/bash
#SBATCH --job-name=replay_file_counts
#SBATCH --output=plot_replay_file_counts%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=2:00:00
#SBATCH --partition=medmem

# Replay file counts figures (score-db only). These used to run on the login node from
# cron; the script's output still goes to $SCORE_PLOTTING_RESULTS/logs/output_count.

source "$HOME/.bash_profile"
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

# run the code of the checkout that submitted the job (cron/submit.sh sets
# SCORE_PLOTTING), not whichever copy is installed in the environment
if [[ -n ${SCORE_PLOTTING:-} ]]; then
    export PYTHONPATH="$SCORE_PLOTTING/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# figures go under $SCORE_PLOTTING_RESULTS/figures (see cron/crontab)
RESULTS=${SCORE_PLOTTING_RESULTS:-/media/darr/results}
mkdir -p "$RESULTS/logs"
python -m score_plotting.core_scripts.plot_file_counts "$RESULTS/figures" > "$RESULTS/logs/output_count" 2>&1
