#!/bin/bash
#SBATCH --job-name=gsi_conv_plots      # Name of the job
#SBATCH --output=plot_gsi_conv%j.log     # Output log file with job ID
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16           # Number of tasks (CPUs) per node
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1                      # Number of nodes (adjust based on your requirements)
#SBATCH --time=12:00:00                # Max wall time (adjust as needed)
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

# Run the MPI Python script using mpiexec
mpiexec python -m score_plotting.core_scripts.plot_gsi_conv_fit_to_obs_scout_v2 $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries
mpiexec python -m score_plotting.core_scripts.plot_gsi_conv_fit_to_obs_scout_v2 --gsi_stage 2 $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries

#cp $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/type_120_gdas_gsi_conv_asm_fit_t_data_omb.png $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/gdas_gsi_conv_asm_fit_t_data_omb.png
#cp $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/type_220_gdas_gsi_conv_asm_fit_uv_data_omb.png $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/gdas_gsi_conv_asm_fit_uv_data_omb.png
#cp $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/type_120_gdas_gsi_conv_asm_fit_q_data_omb.png $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries/gdas_gsi_conv_asm_fit_q_data_omb.png

# streams and their dates are set in src/score_plotting/plot_config.yaml
STREAMS=$(python -m score_plotting.core_scripts.plot_stream list)

for stream in $STREAMS; do
    mpiexec python -m score_plotting.core_scripts.plot_stream conv $stream $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries_$stream
    mpiexec python -m score_plotting.core_scripts.plot_stream conv $stream --gsi_stage 2 $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries_$stream
done

mpiexec python -m score_plotting.core_scripts.plot_gsi_conv_fit_to_obs_rod $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries_rod
mpiexec python -m score_plotting.core_scripts.plot_gsi_conv_fit_to_obs_rod --gsi_stage 2 $FIGURES/gdas_gsi_conv_fit2obs_error_timeseries_rod
