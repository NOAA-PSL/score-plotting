#!/bin/bash
#SBATCH --job-name=obs_usage_dashboard
#SBATCH --output=plot_obs_usage_dashboard%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=2:00:00
#SBATCH --partition=medmem

# Observation usage dashboards of the streams with an obs_usage experiment in
# src/score_plotting/plot_config.yaml, drawn from the records that the
# score-monitoring scout workflow's obs_usage task archives every cycle
# (score-monitoring #39). Only pages whose records changed are redrawn.

source "$HOME/.bash_profile"
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

# run the code of the checkout that submitted the job (cron/submit.sh sets
# SCORE_PLOTTING), not whichever copy is installed in the environment
if [[ -n ${SCORE_PLOTTING:-} ]]; then
    export PYTHONPATH="$SCORE_PLOTTING/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# figures go under $SCORE_PLOTTING_RESULTS/figures (see cron/crontab)
FIGURES=${SCORE_PLOTTING_RESULTS:-/media/darr/results}/figures

status=0
for stream in $(python -m score_plotting.core_scripts.plot_stream list); do
    python -m score_plotting.core_scripts.plot_stream obs_usage "$stream" "$FIGURES/obs_usage_dashboard_$stream" || status=1
done
exit $status
