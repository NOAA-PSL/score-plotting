#!/bin/bash
#SBATCH --job-name=gdas_ocean_diags_plots      # Name of the job
#SBATCH --output=plot_gdas_ocean_diags%j.log     # Output log file with job ID
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1           # Number of tasks (CPUs) per node
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1                      # Number of nodes (adjust based on your requirements)
#SBATCH --time=6:00:00                # Max wall time (adjust as needed)
#SBATCH --partition=medmem #batch              # Partition to use
#SBATCH --mail-type=ALL                # Send an email when the job starts, ends, or fails
#SBATCH --mail-user=Chesley.Mccoll@noaa.gov  # Email address for notifications

source $HOME/.bash_profile
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

# runs the score_plotting installed in this environment (see cron/README.md)

# figures go under $SCORE_PLOTTING_RESULTS/figures (see cron/crontab)
FIGURES=${SCORE_PLOTTING_RESULTS:-/media/darr/results}/figures
#which mpirun
# Run the MPI Python script using mpiexec: O-B (ombg), then O-A (oman, *_oma.png)
mpiexec python -m score_plotting.core_scripts.plot_soca_diags_fit_to_obs $FIGURES/gdas_ocean_diags_error_timeseries
mpiexec python -m score_plotting.core_scripts.plot_soca_diags_fit_to_obs --soca_stage 2 $FIGURES/gdas_ocean_diags_error_timeseries

#temporary copy to deliver SST results to web
#cp $FIGURES/gdas_ocean_diags_error_timeseries/gdas_ocean_seaSurfaceTemperature_omb.png $FIGURES/gdas_ocean_diags_error_timeseries/gdas_ocean_waterTemperature_omb.png

# streams and their dates are set in src/score_plotting/plot_config.yaml
STREAMS=$(python -m score_plotting.core_scripts.plot_stream list)

for stream in $STREAMS; do
    mpiexec python -m score_plotting.core_scripts.plot_stream soca $stream $FIGURES/gdas_ocean_diags_error_timeseries_$stream
    mpiexec python -m score_plotting.core_scripts.plot_stream soca $stream --soca_stage 2 $FIGURES/gdas_ocean_diags_error_timeseries_$stream
done
