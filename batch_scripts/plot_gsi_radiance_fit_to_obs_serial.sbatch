#!/bin/bash
#SBATCH --job-name=gsi_radiance_plots      # Name of the job
#SBATCH --output=plot_gsi%j_out.log     # Output log file with job ID
#SBATCH --error=plot_gsi%j_err.log     
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1           # Number of tasks (CPUs) per node
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1                      # Number of nodes (adjust based on your requirements)
#SBATCH --time=24:00:00                # Max wall time (adjust as needed)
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

# figures go under $SCORE_PLOTTING_RESULTS/figures (see cron/crontab)
FIGURES=${SCORE_PLOTTING_RESULTS:-/media/darr/results}/figures
#which mpirun
# Run the MPI Python script using mpiexec

# commented out sensors stopped working January 2026

# streams and their dates are set in src/score_plotting/plot_config.yaml
STREAMS=$(python -m score_plotting.core_scripts.plot_stream list)

for stream in $STREAMS; do
    for sensor in viirs-m mws; do
        mpiexec python -m score_plotting.core_scripts.plot_stream radiance $stream --sensor $sensor $FIGURES/brightness_temperature_error_timeseries_weakly_coupled_scout_$stream
        mpiexec python -m score_plotting.core_scripts.plot_stream radiance $stream --gsi_stage 2 --sensor $sensor $FIGURES/brightness_temperature_error_timeseries_weakly_coupled_scout_$stream
    done
done

#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor abi $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor ahi $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor seviri $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor imgr $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor cris $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor cris-fsr $FIGURES/brightness_temperature_error_timeseries
#mpiexec python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs --sensor iasi $FIGURES/brightness_temperature_error_timeseries
