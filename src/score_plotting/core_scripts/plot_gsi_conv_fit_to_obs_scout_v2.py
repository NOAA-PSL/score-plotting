#!/usr/bin/env python

"""Wrapper that calls plot_gsi_conv_fit_to_obs.prun() for two sets of figures.

run() first makes figures for the experiments and variables of
plot_gsi_conv_fit_to_obs.config() (by default the surface pressure fit) and
then the pressure-bin figures of the wind, temperature and moisture fits for
3dvar_coupledreanl_scoutrun_v2 and cfsr; both use the start and stop dates
given to run().
"""

from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs

def run(experiment_list = [
            '3dvar_coupledreanl_scoutrun_v2',
            'cfsr',
        ],
        variable_list=[
            'fit_uv_data', # fit of u, v wind data (m/s)
            'fit_t_data', # fit of temperature data (K)
            'fit_q_data', # fit of moisture data (% of qsaturation guess)
        ],
        start_date='1990-10-01 00:00:00',
        stop_date='2026-10-01 00:00:00'):
    """Make the default figures and then the pressure-bin figures for one time range.

    The first plot_gsi_conv_fit_to_obs.prun() call passes only the dates, so the
    experiments, sensors and variables come from plot_gsi_conv_fit_to_obs.config().
    The second call passes experiment_list and variable_list with
    pressure_bins=True. Command-line options read by prun() (e.g.
    figure_output_path, --sensor, --variable, --gsi_stage) apply to both calls.

    Parameters:
        experiment_list: experiments of the pressure-bin figures; differences
            are shown for the first minus the second.
        variable_list: fit variables of the pressure-bin figures.
        start_date, stop_date: time range of both calls ('%Y-%m-%d %H:%M:%S').
    """

    plot_gsi_conv_fit_to_obs.prun(
        # Default is for fit of surface pressure data (hPa)
        start_date=start_date,
        stop_date=stop_date,
    )
    
    plot_gsi_conv_fit_to_obs.prun(
        variable_list=variable_list,
        experiment_list=experiment_list,
        start_date=start_date,
        stop_date=stop_date,
        pressure_bins=True
    )

def main():
    """Command-line entry point.

    Calls run() with its defaults; prun() reads the command-line options.
    """
    run()

if __name__=='__main__':
    main()
