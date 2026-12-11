#!/bin/bash
#SBATCH --job-name=scout_movies      # Name of the job
#SBATCH --output=scout_movies%j.log     # Output log file with job ID
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2           # Number of tasks (CPUs) per node
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1                      # Number of nodes (adjust based on your requirements)
#SBATCH --time=1:00:00                # Max wall time (adjust as needed)
#SBATCH --partition=medmem #batch              # Partition to use
#SBATCH --mail-type=ALL                # Send an email when the job starts, ends, or fails
#SBATCH --mail-user=Adam.Schneider@noaa.gov  # Email address for notifications

source $HOME/.bash_profile
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

# run the code of the checkout that submitted the job (cron/submit.sh sets
# SCORE_PLOTTING), not whichever copy is installed in the environment
if [[ -n ${SCORE_PLOTTING:-} ]]; then
    export PYTHONPATH="$SCORE_PLOTTING/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# Movies of the scout monitoring workflow's map frames, one line per movie:
#   movie NAME FRAMES   makes $RESULTS/NAME.mpg from the frames matching
#                       $SCOUT_WORK/FRAMES, in time order, and moves the
#                       previous movie to $RESULTS/movies/
# A movie is only replaced when the new one is made, so a failure (e.g. no
# frames) leaves yesterday's movie in place. See scout_movies.py for details.
RESULTS=${SCORE_PLOTTING_RESULTS:-/media/darr/results}
SCOUT_WORK=${SCOUT_WORK:-/media/f_input_reanal_prod_data/cylc-run/score-monitoring/cylc_scout_v2/scout_*_install*/run*/work/*}

status=0
movie() {
    python -m score_plotting.core_scripts.scout_movies --rate 25 --bitrate 2400k \
        --archive-dir "$RESULTS/movies" "$RESULTS/$1.mpg" "$SCOUT_WORK/$2" || status=1
}

movie fv3pwv    'fv3gfs_sfc_mapper/fv3pwv_*.png'
movie fv3nhsic  'fv3gfs_sfc_mapper/fv3nhsic_*.png'
movie fv3shsic  'fv3gfs_sfc_mapper/fv3shsic_*.png'
movie fv3nhsitk 'fv3gfs_sfc_mapper/fv3nhsitk_*.png'
movie fv3shsitk 'fv3gfs_sfc_mapper/fv3shsitk_*.png'
movie soca_sst  'soca_diags_mapper/sst_*_sfc.png'

exit $status
