#!/usr/bin/env python

"""
"""

import os
import pathlib
import warnings
import argparse
from datetime import datetime

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import pandas as pd
from mpi4py import MPI

from score_plotting.core_scripts import gsistats_timeseries
from score_plotting.core_scripts import plot_config
from score_plotting.core_scripts import figure_style
from score_plotting.core_scripts.instrument_channel_nums import get_instrument_channels
from score_plotting.core_scripts.instrument_channel_nums import get_instrument_longnames
from score_plotting.core_scripts import satellite_names

HOURS_PER_DAY = 24. # hours
ROW_HEIGHT = 2.75  # in: one row of panels and its three-line titles
TITLE_HEIGHT = 0.5  # in: the figure title
LABEL_WIDTH = 0.6  # in: tick labels and label left of each panel
# Radiance makes thousands of figures a day: PNG only unless $SCORE_FIGURE_FORMATS says
# otherwise (a PDF would add about 2 MB and 5 s per figure)
FIGURE_FORMATS = 'png'
# Running means of experiments drawn in the same or nearly the same color also get a marker
# (shape, and phase as a fraction of the marker spacing), so that they can be told apart in
# grayscale and where they coincide. Dashes stay reserved for monitored channels (dotted).
EXPERIMENT_MARKERS = {
    'scout_run_v1': ('o', 0.),  # black
    '3dvar_coupledreanl_scoutrun_v2_osst': ('s', 1 / 2),  # dark gray, as the two below
    '3dvar_coupledreanl_scoutrun_sfsv3': ('D', 1 / 4),
    '3dvar_coupledreanl_scoutrun_test3restart_v22': ('^', 3 / 4),
}
MARKERS_PER_PANEL = 10  # markers of each of these experiments along the time axis
MARKER_SIZE = 4.5  # pt

def config():
    """Add experiment name entries to experiment_list and
    experiment_plot_dict. The order of experiment_list is used
    to determine the order of plotting.
    """
    args = parse_arguments()
    config_dict = {
        'output_path': args.figure_output_path,
        'experiment_list': ['cfsr',
                            'GDAS',
                            'NASA_GEOSIT_GSISTATS',
                            'replay_observer_diagnostic_v1.1',
                            'scout_run_v1',
                            '3dvar_coupledreanl_scoutrun_v1_test1',
                            '3dvar_coupledreanl_scoutrun_v2',
                            '3dvar_coupledreanl_scoutrun_v2_osst',
                            #'3dvar_coupledreanl_scoutrun_restart_v21',
                            #'3dvar_coupledreanl_scoutrun_test3restart_v22',
                            '3dvar_coupledreanl_scoutrun_sfsv3',
                         ],
        
        'experiment_plot_dict': {
            'cfsr' :
               {'color' : '#901200',
                'ls': '-',
                'lw': 1.
            },
            
            'NASA_GEOSIT_GSISTATS' :
                {'color' : '#FC3D21',
                 'ls': '-',
                 'lw': 1.
            },
            'GDAS' : {
                'color' : '#003087',
                'ls': '-',
                'lw': 1.
            },
            'replay_observer_diagnostic_v1.1' : {
                'color' : '#0085CA', #'#0A3758',
                'ls': '-',
                'lw': 0.5
            },
            'scout_run_v1' : {
                'color' : '#000000',
                'ls': '-',
                'lw': 0.5
            },
            'replay_observer_diagnostic_overlap' : {
                'color' : '#0085CA',
                'ls': '-',
                'lw': 0.5
            },
            '3dvar_coupledreanl_scoutrun_v1_test1' : {
                'color' : '#9b8d62',
                'ls': '-',
                'lw': 0.5
            },
            '3dvar_coupledreanl_scoutrun_v2' : {
                'color' : '#9b8d62',
                'ls': '-',
                'lw': 0.5
            },
            '3dvar_coupledreanl_scoutrun_v2_osst' : {
                'color' : '#565A5C',
                'ls': '-',
                'lw': 0.5
            },
            '3dvar_coupledreanl_scoutrun_test3restart_v22' : {
                'color' : '#565A5C',
                'ls': '-',
                'lw': 0.5
            },
            '3dvar_coupledreanl_scoutrun_sfsv3' : {
                'color' : '#565A5C',
                'ls': '-',
                'lw': 0.5
            },
        },
        'sensor_list': get_instrument_channels().keys(),
        'start_date': '2022-10-01 00:00:00',
        'stop_date': '2025-10-01 00:00:00',
    }
    
    '''
    could this be done by string matching for the std/bias etc part? we could
    have a basic friendly dict for that
    '''
    friendly_names_dict={'cfsr': "CFSR",
                         "scout_run_v1": "scout-atm",
                         "NASA_GEOSIT_GSISTATS": "GEOS-IT",
                         "GDAS": "GDAS",
                         "replay_observer_diagnostic_v1.1": "Replay",
                         "replay_observer_diagnostic_overlap": "UFS-replay-overlap",
                         "3dvar_coupledreanl_scoutrun_v1_test1": "scout-1",
                         '3dvar_coupledreanl_scoutrun_v2': "scout-2",
                         '3dvar_coupledreanl_scoutrun_v2_osst': "scout-2-osst",
                         '3dvar_coupledreanl_scoutrun_test3restart_v22': "scout-2t3r",
                         '3dvar_coupledreanl_scoutrun_restart_v21': "scout-2r",
                         "std_GSIstage_1": "STD",
                         "variance_GSIstage_1": "obs error variance",
                         "bias_post_corr_GSIstage_1": "ME",
                         "sqrt_bias_GSIstage_1": "RMSE",
                         "3dvar_coupledreanl_scoutrun_sfsv3": "SFSv0.3"}
                         
    return plot_config.add_experiments(config_dict, friendly_names_dict, 'radiance')
    
def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Script to create GSI analysis timeseries figures for '
                    'radiance error monitoring')
    
    # Make figure_output_path optional (defaults to $HOME)
    parser.add_argument('figure_output_path', type=str, nargs='?',
                        default=pathlib.Path.home(),
                        help='Path to where figures will be saved')
    
    # Add an argument for interactive plotting
    parser.add_argument('--interactive', action='store_true',
                        help='Enable interactive plotting. If specified, plots will be displayed interactively.')
                        
    # Add optional argument for satellite
    parser.add_argument('--satellite', type=str, default='all',
                        help='Satellite name')
    
    # Add optional argument for channel
    parser.add_argument('--channel', type=int, default=9999,
                            help='Channel number (e.g., 1, 2, 3, ...)')
    
    # Add optional argument for sensor
    parser.add_argument('--sensor', type=str, default='all',
                        help='Sensor name (e.g., atms, amsua)')
                        
    parser.add_argument('--gsi_stage', type=int, default=1,
                        help='GSI analysis iteration')
                        
    # Add DA cycle as an argument (optional, default to 6.0)
    parser.add_argument('--da_cycle', type=float, default=6.,
                        help='The DA cycle duration in hours (default: 6.0)')
    
    # Add days to smooth as an argument (optional, default to 8.0)
    parser.add_argument('--days_to_smooth', type=float, default=8.,
                        help='Number of days to smooth (default: 8.0)')
                        
    parser.add_argument(
        '--dark_theme', 
        action='store_true',  # If this argument is provided, dark_theme will be True
        help="Enable dark theme (default is False)"
    )
    
    parser.add_argument(
        '--yaxis_obs_err_scaler',
        type=float,
        default=3.,
        help='Scale vertical limits of bias and RMSE plots by this amount (times the maximum obs error)',
        
    )
    parser.add_argument(
        '--rmse_legend',
        action='store_true',
        help='Enable RMSE legend'
    )
    
    args = parser.parse_args()

    return args

def get_data_frame(experiment_list, sensor_list,
                   start_date='1979-01-01 00:00:00',
                   stop_date='2026-01-01 00:00:00',
                   select_sat_name=False,
                   sat_name=None,
                   gsi_it=1):
        
    gsi_it = int(gsi_it)
    array_metric_list = list()
    for sensor in sensor_list:
        array_metric_list.append(f'{sensor}_bias_post_corr_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_std_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_variance_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_sqrt_bias_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_nobs_used_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_nobs_tossed_GSIstage_{gsi_it}')
        array_metric_list.append(f'{sensor}_use_GSIstage_None')
        
    return gsistats_timeseries.get_data_frame(
                               experiment_list,
                               array_metric_list,
                               start_date=start_date,
                               stop_date=stop_date,
                               select_sat_name=select_sat_name,
                               sat_name=sat_name)

class GSIRadianceFit2ObsFig(object):
    """
    """
    def __init__(self, data_frame=None, input_data_frame=False,
                 gsi_it=1):
        """
        """
        self.gsi_it = int(gsi_it)
        self.config_dict, self.friendly_names_dict = config()
        self.channel_dict = get_instrument_channels()
        self.channels_to_plot = self.channel_dict
        self.sensor_longnames = get_instrument_longnames()
        self.experiment_list = self.config_dict['experiment_list']
                
        if input_data_frame:
            self.data_frame = data_frame
        else:
            self.data_frame = get_data_frame(self.experiment_list,
                                             self.config_dict['start_date'],
                                             self.config_dict['stop_date'],
                                             gsi_it=self.gsi_it)
    
    def config_figure_params(self, days_to_smooth=1.):
        """Apply the figure style and set the colors, the smoothing window and the time grid.

        Applies figure_style.use_style (with the dark theme if self.dark_theme), replaces the
        experiment colors that are too dark for the dark theme
        (plot_config.use_dark_theme_colors) and sets default_plot_color (zero lines) and fill_color. window_size is days_to_smooth days,
        min_periods is the rounded number of DA cycles in that window, and time_domain is a
        NaN series every self.da_cycle hours from config_dict['start_date'] to
        config_dict['stop_date']. self.dark_theme and self.da_cycle must already be set
        (build_timeseries() sets them).
        """
        figure_style.use_style(dark=self.dark_theme)
        if self.dark_theme:
            plot_config.use_dark_theme_colors(self.config_dict)
            self.default_plot_color = figure_style.TEXT
            self.fill_color = figure_style.LAND
        else:
            self.default_plot_color = figure_style.CU['black']
            self.fill_color = figure_style.CU['light_gray']
        self.days_to_smooth = days_to_smooth

        self.window_size = pd.Timedelta(hours=HOURS_PER_DAY * days_to_smooth)
        self.min_periods = int(
            np.around(days_to_smooth * (HOURS_PER_DAY / self.da_cycle))
        )        
        
        self.time_domain = pd.Series(
            data = np.nan,
            index = pd.date_range(
                start = datetime.strptime(
                    self.config_dict['start_date'], '%Y-%m-%d %H:%M:%S'
                ),
                end = datetime.strptime(
                    self.config_dict['stop_date'], '%Y-%m-%d %H:%M:%S'
                ),
                freq = pd.Timedelta(hours = self.da_cycle)
            )
        )

    def marker_style(self, experiment, times):
        """Marker keywords of the running means of ``experiment``, drawn at ``times``.

        Experiments in EXPERIMENT_MARKERS get hollow markers at MARKERS_PER_PANEL times of
        the time grid, shifted by their phase, so that coincident running means still show
        the markers of each; the legend shows the same markers. Other experiments get none.
        """
        if experiment not in EXPERIMENT_MARKERS:
            return dict(marker='none')
        marker, phase = EXPERIMENT_MARKERS[experiment]
        grid = self.time_domain.index
        step = max(len(grid) // MARKERS_PER_PANEL, 1)
        return dict(marker=marker, markersize=MARKER_SIZE, markeredgewidth=0.75,
                    markerfacecolor=plt.rcParams['axes.facecolor'],
                    markevery=np.asarray(times.isin(grid[int(phase * step)::step])))
    
    def build_timeseries(self, interactive_figure=False,
                         da_cycle = 6., # hours
                         days_to_smooth = 1., # days
                         dark_theme=False,
                         yaxis_obs_err_scaler=3.,
                         rmse_legend=False):
        self.dark_theme = dark_theme
        self.da_cycle = da_cycle
        self.config_figure_params(days_to_smooth=days_to_smooth)
        self.yaxis_obs_err_scaler = yaxis_obs_err_scaler
        self.rmse_legend=rmse_legend
        
        for sensor, channel_list in self.channel_dict.items():
            if sensor in self.config_dict['sensor_list']:
                experiment_timeseries_datetime_init=None
                array_metric_list = [f'{sensor}_bias_post_corr_GSIstage_{self.gsi_it}',
                                     f'{sensor}_std_GSIstage_{self.gsi_it}',
                                     f'{sensor}_variance_GSIstage_{self.gsi_it}',
                                     f'{sensor}_sqrt_bias_GSIstage_{self.gsi_it}',
                                     f'{sensor}_nobs_used_GSIstage_{self.gsi_it}',
                                     f'{sensor}_nobs_tossed_GSIstage_{self.gsi_it}',
                                     f'{sensor}_use_GSIstage_None'
                                 ]
                                     
                self.experiment_timeseries_dict = dict()
                for experiment in self.experiment_list:
                    self.experiment_timeseries_dict[experiment] = dict()
                    for array_metric in array_metric_list:
                        try:
                            self.experiment_timeseries_dict[
                                experiment][array_metric] = gsistats_timeseries.GSIStatsTimeSeries(
                                                self.config_dict['start_date'],
                                                self.config_dict['stop_date'],
                                                data_frame=self.data_frame,
                                                input_data_frame=True,
                                                experiment_name=experiment,
                                                array_metric_types=array_metric)
                            experiment_timeseries_datetime_init = self.experiment_timeseries_dict[
                                experiment][array_metric].init_datetime
                            self.experiment_timeseries_dict[experiment][array_metric].build()
                        except KeyError: # remove array_metric from dict if no records returned
                            self.experiment_timeseries_dict[experiment].pop(
                                array_metric, None)
                            warnings.warn(f'missing {sensor} records for '
                                          f'{experiment} experiment: {array_metric}')
                
                self.db_name = os.getenv('SCORE_POSTGRESQL_DB_NAME')        
                self.make_figures(
                    sensor,
                    init_datetime=experiment_timeseries_datetime_init,
                    interactive=interactive_figure)
    
    def make_figures(self, sensor, ncols=3, init_datetime=None,
                     alpha_foreground=0.9,
                     alpha_background=0.3,
                     interactive=False):
        """Make one figure per channel of ``sensor`` in self.channels_to_plot.

        Each figure has one row per satellite and three columns: the mean and RMS
        differences (O-B, or O-A for gsi_it >= 2) and the number of observations used
        (positive) and tossed (negative) of every experiment, with centered running means
        (window_size, min_periods) over the values of each cycle. Running means are solid
        and 4 times the experiment's 'lw' wide where the channel is assimilated, and dotted
        and 'lw' wide where its use flag is below 1 (monitored, not assimilated). Running means
        of the experiments in EXPERIMENT_MARKERS (similar colors) also get sparse markers
        (marker_style).

        Figures are drawn at the AMS full-page width (figure_style), ROW_HEIGHT inches per
        row, with the experiment legend in the left panel of each row and no panel letters.
        They are shown if interactive is True; otherwise
        figure_style.save_figure writes them to {output_path}/{sensor}/ as
        gsi_radiance_{sensor}_ch{channel}_omb.png (_oma.png for O-A) at 600 ppi, with
        the caption (.txt, describe()) beside them.
        """
        
        sensor_longname = self.sensor_longnames[sensor]
        
        output_dir = os.path.join(self.config_dict['output_path'], f"{sensor}")
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        formatter = mdates.ConciseDateFormatter(locator)
        
        month_locator = mdates.MonthLocator(interval=1)
        
        # Check if the directory exists, and create it if it doesn't
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        nrows = 0
        sat_set = set()
        for experiment, timeseries_dict in self.experiment_timeseries_dict.items():
            for full_stat_name, timeseries_data in timeseries_dict.items():
                for stat_label, value_dict in timeseries_data.value_dict.items():
                    for sat_sensor in value_dict.keys():
                       sat_set.add(sat_sensor)
        
        for i, channel_num in enumerate(self.channels_to_plot[sensor]):
            channel_idx = np.argmin(np.abs(np.array(self.channel_dict[sensor]) - channel_num))
            if len(sat_set) > 0:
                max_yerr=0.5 # temperature (K)
                self.plotted_experiments = set()
                fig, axes = figure_style.subplots(
                    len(sat_set), ncols, height=ROW_HEIGHT * len(sat_set) + TITLE_HEIGHT,
                    dark=self.dark_theme, sharex=True, sharey=False, squeeze=False)
                # the layout leaves title widths out: wrap titles to the panel width
                title_width = fig.get_size_inches()[0] / ncols - LABEL_WIDTH
                
                if self.gsi_it == 1:
                    difference_str = "Ob - Bg"
                elif self.gsi_it >= 2:
                    difference_str = "Ob - Anal"
                
                sat_labels = []
                for row, sat_sensor in enumerate(sorted(sat_set)):
                    sat_short_name = sat_sensor.split('_')[:-1][0]
                    sat_label = satellite_names.get_longname(sat_short_name)
                    sat_labels.append(sat_label)
                    
                    # subplot titles: statistic and sensor, then channel and satellite
                    for col_idx, stat in enumerate((f"Mean {difference_str}",
                                                    f"RMS {difference_str}", "Nobs used")):
                        axes[row, col_idx].set_title(figure_style.wrap(
                            f"{stat}: {sensor_longname}\nchan {channel_num} ({sat_label})",
                            title_width))
                    
                    # vertical axes labels (brightness temperature: in the figure title)
                    axes[row, 0].set_ylabel(f'Mean {difference_str} (°C)')
                    axes[row, 1].set_ylabel(f'RMS {difference_str} (°C)')
                    axes[row, 2].set_ylabel('Obs used (+), tossed (−)')
                    axes[row, 0].axhline(color=self.default_plot_color, lw=0.75)
                    axes[row, 2].axhline(color=self.default_plot_color, lw=0.75)


                    # Set ticks on both left and right vertical axes
                    axes[row, 0].tick_params(axis='y', which='both', left=True, right=True)
                    axes[row, 1].tick_params(axis='y', which='both', left=True, right=True)
                    axes[row, 2].tick_params(axis='y', which='both', left=True, right=True)
                    
                    axes[row, 0].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)
                    axes[row, 1].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)
                    axes[row, 2].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)
                
                    for experiment, timeseries_dict in self.experiment_timeseries_dict.items():
                        for full_stat_name, timeseries_data in timeseries_dict.items():
                            for stat_label, value_dict in timeseries_data.value_dict.items():
                                if stat_label == f'bias_post_corr_GSIstage_{self.gsi_it}' and sat_sensor in timeseries_data.timestamp_dict[stat_label].keys():
                                    """ mean error plot
                                    """
                                    bias_timeseries = pd.Series(
                                        data=np.array(
                                            value_dict[sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_data.timestamp_dict[stat_label][sat_sensor]
                                    ).astype(float)
                                    
                                    std_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[f'{sensor}_std_GSIstage_{self.gsi_it}'].value_dict[
                                                f'std_GSIstage_{self.gsi_it}'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_std_GSIstage_{self.gsi_it}'].timestamp_dict[
                                            f'std_GSIstage_{self.gsi_it}'][sat_sensor]
                                    ).astype(float)
                                    
                                    nobs_used_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[f'{sensor}_nobs_used_GSIstage_{self.gsi_it}'].value_dict[
                                                f'nobs_used_GSIstage_{self.gsi_it}'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_nobs_used_GSIstage_{self.gsi_it}'].timestamp_dict[
                                            f'nobs_used_GSIstage_{self.gsi_it}'][sat_sensor]
                                    ).astype(float)
                                    
                                    use_flag_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[
                                                f'{sensor}_use_GSIstage_None'].value_dict[
                                                    'use_GSIstage_None'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_use_GSIstage_None'].timestamp_dict[
                                                'use_GSIstage_None'][sat_sensor]
                                    ).astype(float)

                                    standard_errs = std_timeseries / np.sqrt(nobs_used_timeseries)

                                    bias_timeseries = bias_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    use_flag_timeseries = use_flag_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    mean_values_smooth = bias_timeseries.rolling(
                                        window=self.window_size,
                                        min_periods=self.min_periods,
                                        center=True,
                                    ).mean()
                                    
                                    yerr_bot = (
                                        bias_timeseries - standard_errs
                                    ).combine_first(self.time_domain)
                                    yerr_top = (
                                        bias_timeseries + standard_errs
                                    ).combine_first(self.time_domain)
                                    
                                    self.plotted_experiments.add(experiment)
                                    axes[row, 0].fill_between(
                                        yerr_bot.index,
                                        yerr_top.values,
                                        y2=yerr_bot.values,
                                        lw=0,
                                        edgecolor='none',
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_background,
                                        zorder=2
                                    )
                                
                                    '''
                                    axes[row, 0].plot(
                                        bias_timeseries.index,
                                        bias_timeseries.values,
                                        marker='none',
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_background,
                                        lw=0.5,
                                        ls='-',
                                    )
                                    '''
                                    
                                    axes[row, 0].plot(
                                        mean_values_smooth.index,
                                        mean_values_smooth.where(
                                            use_flag_timeseries < 1
                                        ).values,
                                        **self.marker_style(experiment, mean_values_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_foreground,
                                        lw=self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=':',
                                       zorder=3, #label=self.friendly_names_dict[experiment]
                                    )
                                    
                                    axes[row, 0].plot(
                                        mean_values_smooth.index,
                                        mean_values_smooth.where(
                                            use_flag_timeseries > 0
                                        ).values,
                                        **self.marker_style(experiment, mean_values_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=1.0,
                                        lw=4.*self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=self.config_dict['experiment_plot_dict']
                                            [experiment]['ls'],
                                        label=self.friendly_names_dict[experiment],
                                        zorder=3
                                    )

                                    # framed: the data may lie under the legend
                                    axes[row,0].legend(loc='best', frameon=True)
                            
                                elif stat_label == f'sqrt_bias_GSIstage_{self.gsi_it}' and sat_sensor in timeseries_data.timestamp_dict[stat_label].keys():
                                    """RMS error plot
                                    """
                                    rmse_timeseries = pd.Series(
                                        data=np.array(
                                            value_dict[sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_data.timestamp_dict[stat_label][sat_sensor]
                                    ).astype(float)
                                    
                                    obs_err_var_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[f'{sensor}_variance_GSIstage_{self.gsi_it}'].value_dict[
                                                f'variance_GSIstage_{self.gsi_it}'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_variance_GSIstage_{self.gsi_it}'].timestamp_dict[
                                            f'variance_GSIstage_{self.gsi_it}'][sat_sensor]
                                    ).astype(float)
                                    
                                    use_flag_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[
                                                f'{sensor}_use_GSIstage_None'].value_dict[
                                                    'use_GSIstage_None'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_use_GSIstage_None'].timestamp_dict[
                                                'use_GSIstage_None'][sat_sensor]
                                    ).astype(float)

                                    max_yerr = np.max(
                                        np.nan_to_num(
                                            np.sqrt(obs_err_var_timeseries.values)
                                        ),
                                        initial=max_yerr
                                    )
                                    
                                    rmse_timeseries = rmse_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    use_flag_timeseries = use_flag_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    rmse_values_smooth = rmse_timeseries.rolling(
                                        window=self.window_size,
                                        min_periods=self.min_periods,
                                        center=True,
                                    ).mean()
                                
                                    self.plotted_experiments.add(experiment)
                                    axes[row, 1].plot(
                                        rmse_timeseries.index,
                                        rmse_timeseries.values,
                                        marker='none',
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_background,
                                        lw=0.5,
                                        ls='-',
                                        zorder=2
                                    )
                                    
                                    axes[row, 1].plot(
                                        rmse_values_smooth.index,
                                        rmse_values_smooth.where(
                                            use_flag_timeseries < 1
                                        ).values,
                                        **self.marker_style(experiment, rmse_values_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_foreground,
                                        lw=self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=':',
                                        zorder=3
                                    )
                                    
                                    axes[row, 1].plot(
                                        rmse_values_smooth.index,
                                        rmse_values_smooth.where(
                                            use_flag_timeseries > 0
                                        ),
                                        **self.marker_style(experiment, rmse_values_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=1.0,
                                        lw=4.*self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=self.config_dict['experiment_plot_dict']
                                            [experiment]['ls'],
                                        label=self.friendly_names_dict[experiment],
                                        zorder=3
                                    )
                                    
                                    if self.rmse_legend:
                                        # framed: the data may lie under the legend
                                        axes[row,1].legend(loc='best', frameon=True)
                            
                                elif stat_label == f'nobs_used_GSIstage_{self.gsi_it}' and sat_sensor in timeseries_data.timestamp_dict[stat_label].keys():
                                    """ nobs tossed and rejection ratio plot
                                    """
                                    nobs_used_timeseries = pd.Series(
                                        data=np.array(
                                            value_dict[sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_data.timestamp_dict[stat_label][sat_sensor]
                                    ).astype(float)

                                    use_flag_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[
                                                f'{sensor}_use_GSIstage_None'].value_dict[
                                                    'use_GSIstage_None'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_use_GSIstage_None'].timestamp_dict[
                                                'use_GSIstage_None'][sat_sensor]
                                    ).astype(float)

                                    nobs_used_timeseries = nobs_used_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    use_flag_timeseries = use_flag_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    nobs_used_smooth = nobs_used_timeseries.rolling(
                                        window=self.window_size,
                                        min_periods=self.min_periods,
                                        center=True,
                                    ).mean()
                                    
                                    self.plotted_experiments.add(experiment)
                                    axes[row, 2].plot(
                                        nobs_used_timeseries.index,
                                        nobs_used_timeseries.values,
                                        marker='none',
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_background,
                                        lw=0.5,
                                        ls='-',
                                        zorder=2
                                    )
                                    
                                    axes[row, 2].plot(
                                        nobs_used_smooth.index,
                                        nobs_used_smooth.where(
                                            use_flag_timeseries < 1
                                        ).values,
                                        **self.marker_style(experiment, nobs_used_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_foreground,
                                        lw=self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=':',
                                        zorder=3
                                    )
                                    
                                    axes[row, 2].plot(
                                        nobs_used_smooth.index,
                                        nobs_used_smooth.where(
                                            use_flag_timeseries > 0
                                        ).values,
                                        **self.marker_style(experiment, nobs_used_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=1.0,
                                        lw=4.*self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=self.config_dict['experiment_plot_dict']
                                            [experiment]['ls'],
                                        label=f"{self.friendly_names_dict[experiment]}",
                                        zorder=3
                                    )
                                    
                                    
                                elif stat_label == f'nobs_tossed_GSIstage_{self.gsi_it}' and sat_sensor in timeseries_data.timestamp_dict[stat_label].keys():
                                    """ nobs tossed and rejection ratio plot
                                    """
                                    nobs_tossed_timeseries = pd.Series(
                                        data=np.array(
                                            value_dict[sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_data.timestamp_dict[stat_label][sat_sensor]
                                    ).astype(float)

                                    use_flag_timeseries = pd.Series(
                                        data=np.array(
                                            timeseries_dict[
                                                f'{sensor}_use_GSIstage_None'].value_dict[
                                                    'use_GSIstage_None'][sat_sensor]
                                        )[:, channel_idx],
                                        index=timeseries_dict[f'{sensor}_use_GSIstage_None'].timestamp_dict[
                                                'use_GSIstage_None'][sat_sensor]
                                    ).astype(float)

                                    nobs_tossed_timeseries = nobs_tossed_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    use_flag_timeseries = use_flag_timeseries.combine_first(
                                        self.time_domain
                                    )
                                    
                                    nobs_tossed_smooth = nobs_tossed_timeseries.rolling(
                                        window=self.window_size,
                                        min_periods=self.min_periods,
                                        center=True,
                                        #win_type='triang'
                                    ).mean()
                                    
                                    self.plotted_experiments.add(experiment)
                                    axes[row, 2].plot(
                                        nobs_tossed_timeseries.index,
                                        -1. * nobs_tossed_timeseries.values,
                                        marker='none',
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_background,
                                        lw=0.5,
                                        ls='-',
                                        zorder=2
                                    )
                                    
                                    axes[row, 2].plot(
                                        nobs_tossed_smooth.index,
                                        -1. * nobs_tossed_smooth.where(
                                            use_flag_timeseries < 1
                                        ).values,
                                        **self.marker_style(experiment, nobs_tossed_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=alpha_foreground,
                                        lw=self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=':',
                                        zorder=3
                                        #label=f"{self.friendly_names_dict[experiment]}"
                                    )
                                    
                                    axes[row, 2].plot(
                                        nobs_tossed_smooth.index,
                                        -1. * nobs_tossed_smooth.where(
                                            use_flag_timeseries > 0
                                        ).values,
                                        **self.marker_style(experiment, nobs_tossed_smooth.index),
                                        color=self.config_dict['experiment_plot_dict']
                                            [experiment]['color'],
                                        alpha=1.0,
                                        lw=4.*self.config_dict['experiment_plot_dict']
                                            [experiment]['lw'],
                                        ls=self.config_dict['experiment_plot_dict']
                                            [experiment]['ls'],
                                        label=f"{self.friendly_names_dict[experiment]}",
                                        zorder=3
                                    )

                                for col_idx in range(ncols):
                                    if self.dark_theme:
                                        axes[row, col_idx].grid(True)
                                    axes[row, col_idx].xaxis.set_major_locator(locator)
                                    axes[row, col_idx].xaxis.set_major_formatter(formatter)
                                    axes[row, col_idx].xaxis.set_minor_locator(month_locator)
                                          
                
                for row, sat_sensor in enumerate(sorted(sat_set)):
                    # set ylim; the tick spacing adapts to the panel height
                    for col_idx in (0, 1):
                        axes[row, col_idx].yaxis.set_minor_locator(mticker.AutoMinorLocator())
                    
                    axes[row, 0].set_ylim((-self.yaxis_obs_err_scaler/6.)*max_yerr, (self.yaxis_obs_err_scaler/6.)*max_yerr)
                    axes[row, 1].set_ylim(0, self.yaxis_obs_err_scaler*max_yerr)
                    
                    nobs_ylims = axes[row, 2].get_ylim()
                    
                    """"
                    if nobs_ylims[0] < 0:
                        axes[row, 2].set_ylim(bottom=0)
                    """
                
                downloaded = init_datetime.ctime() if init_datetime else None
                title = (f"GSI radiance data anal fit to obs ({difference_str}), brightness "
                         f"temperature [metrics downloaded"
                         f"{f' {downloaded}' if downloaded else ''}]")
                fig.suptitle(figure_style.wrap(title, fig.get_size_inches()[0]))
                if interactive:
                    plt.show()
                else:
                    if self.gsi_it ==1:
                        fig_title=f'gsi_radiance_{sensor}_ch{channel_num}_omb.png'
                    elif self.gsi_it >=2:
                        fig_title=f'gsi_radiance_{sensor}_ch{channel_num}_oma.png'
                    figure_style.save_figure(
                        fig, os.path.join(output_dir, fig_title),
                        self.describe(sensor, channel_num, sat_labels, downloaded),
                        allow_title=True, statistics=True,
                        formats=os.environ.get('SCORE_FIGURE_FORMATS', FIGURE_FORMATS))
                plt.close(fig)

    def describe(self, sensor, channel_num, satellites, downloaded=None):
        """Caption of the figure of ``sensor`` channel ``channel_num`` with one row per
        satellite in ``satellites``: what it shows, the statistics and the data."""
        fit, state = ('O−A', 'analysis') if self.gsi_it >= 2 else ('O−B', 'background')
        names = ', '.join(self.friendly_names_dict[e] for e in self.experiment_timeseries_dict
                          if e in self.plotted_experiments) or 'none'
        markers = ("Hollow markers (see legend) set apart experiments drawn in similar colors. "
                   if self.plotted_experiments & EXPERIMENT_MARKERS.keys() else "")
        start, stop = self.config_dict['start_date'][:10], self.config_dict['stop_date'][:10]
        scaler = self.yaxis_obs_err_scaler
        return figure_style.Caption(
            summary=(f"GSI radiance fit to observations ({fit}, observation minus {state}) of "
                     f"{self.sensor_longnames[sensor]} ({sensor}) channel {channel_num} "
                     f"brightness temperatures, {start} to {stop}: mean after bias correction "
                     f"(left) and RMS (center) of {fit}, and number of observations used and "
                     "tossed (right) of each experiment, one row per satellite "
                     f"({', '.join(satellites)})."),
            details=("In the left column, shading spans the mean of each cycle plus or minus one "
                     "standard error (the standard deviation divided by the square root of the "
                     "number of observations used). Observations used are counted up from zero "
                     "(+) and observations tossed down from zero (−). The mean and RMS axes span "
                     f"±{scaler / 6:g} and 0 to {scaler:g} times the largest observation error "
                     "standard deviation of the figure (at least 0.5 °C)."),
            statistics=(f"{figure_style.running_mean_text(self.days_to_smooth, self.da_cycle, self.min_periods)} "
                        "Running means are thick and solid where the channel is assimilated, and thin and "
                        "dotted where its use flag is below 1 (monitored, not assimilated). "
                        f"{markers}Faint "
                        "thin lines are the values of each cycle. No significance tests."),
            data=(f"Experiments: {names}. Metrics from score-db"
                  f"{f', downloaded {downloaded}' if downloaded else ''}."))

def run_microwave_sounders(sensor_list=['amsua', 'amsub', 'atms', 'ssmi', 'ssmis']):
    prun(sensor_list=sensor_list)
    
def run_microwave_sounders2(sensor_list=['amsua', 'amsub', 'atms', 'ssmi', 
                                         'ssmis','hirs2', 'hirs3', 'hirs4',
                                         'ssu', 'msu']):
    prun(sensor_list=sensor_list)

def run_atms(sensor_list=['atms']):
    prun(sensor_list=sensor_list)

def run_airs(sensor_list=['airs']):
    prun(sensor_list=sensor_list)

def run_tovs(sensor_list = ['hirs2', 'hirs3', 'hirs4', 'ssu', 'msu']):
    prun(sensor_list = sensor_list)

def run_avhrr(sensor_list = ['avhrr2', 'avhrr3']):
    prun(sensor_list=sensor_list)

def prun(experiment_list=None, sensor_list=None, start_date=None, stop_date=None):
    args = parse_arguments()
    gsi_it = args.gsi_stage
    
    # Initialize MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Load global configurations and friendly names
    global_config_dict, global_friendly_names_dict = config()
    
    if experiment_list is None:
        experiment_list = global_config_dict['experiment_list']
        
    if start_date is None:
        start_date = global_config_dict['start_date']
        
    if stop_date is None:
        stop_date = global_config_dict['stop_date']
    
    if args.sensor != 'all':
        sensor_list = [args.sensor]
    
    if sensor_list is None:
        sensor_list = list()
        for sensor in global_config_dict['sensor_list']:
            sensor_list.append(sensor)
            
    if args.satellite != 'all':
        select_sat_name = True
    else:
        select_sat_name = False

    # Rank 0 prepares the data
    if rank == 0:
        global_data_frame = get_data_frame(
            experiment_list,
            sensor_list,
            start_date=start_date,
            stop_date=stop_date,
            select_sat_name = select_sat_name,
            sat_name=args.satellite,
            gsi_it=gsi_it)

        # Split the data by sensor (one part per sensor)
        data_frame_parts_dict = dict()
        for sensor in sensor_list:
            data_frame_parts_dict[sensor] = global_data_frame[
                global_data_frame['metric_instrument_name'] == sensor]

    else:
        data_frame_parts_dict = None

    # Calculate how many sensors each process should handle
    sensors_per_process = len(sensor_list) // size

    # Handle leftover sensors (remaining sensors are distributed to the first few processes)
    leftover_sensors = len(sensor_list) % size
    
    if rank == 0:
        for i in range(0, size):
            # Calculate the subset of sensors for this rank
            start_idx = i * sensors_per_process + min(i, leftover_sensors)
            end_idx = start_idx + sensors_per_process + (1 if i < leftover_sensors else 0)
            rank_sensors = sensor_list[start_idx:end_idx]
            
            # Prepare the data for this rank
            data_to_send = {sensor: data_frame_parts_dict[sensor] for sensor in rank_sensors}

            if i==0:
                local_data_frames = data_to_send
            else:
                comm.send(data_to_send, dest=i, tag=11+i)
    else:
        local_data_frames = comm.recv(source=0, tag=11+rank)

    # Each process works on its part of the data
    if local_data_frames is not None:
        for sensor, data_frame in local_data_frames.items():
            # Only work on data for the specific sensor assigned to the process
            '''
            print(f"Rank {rank} is processing sensor: {sensor} and here is "
                   f"the data frame: {data_frame.metric_instrument_name}")
            
            '''
            experiment_metrics_timeseries_data = GSIRadianceFit2ObsFig(
                data_frame=data_frame,
                input_data_frame=True,
                gsi_it=gsi_it
            )
            if args.channel != 9999:
                experiment_metrics_timeseries_data.channels_to_plot = {sensor: [args.channel]}
            experiment_metrics_timeseries_data.config_dict['sensor_list'] = [sensor]
            experiment_metrics_timeseries_data.experiment_list = experiment_list
            experiment_metrics_timeseries_data.config_dict['start_date'] = start_date
            experiment_metrics_timeseries_data.config_dict['stop_date'] = stop_date
            experiment_metrics_timeseries_data.build_timeseries(interactive_figure=args.interactive,
                                                                days_to_smooth=args.days_to_smooth,
                                                                da_cycle=args.da_cycle,
                                                                dark_theme=args.dark_theme,
                                                                yaxis_obs_err_scaler = args.yaxis_obs_err_scaler,
                                                                rmse_legend=args.rmse_legend)

def main():
    """Make the fit-to-observation figures for every sensor in config().

    usage: [mpiexec] python -m score_plotting.core_scripts.plot_gsi_radiance_fit_to_obs
           [--sensor SENSOR] [--satellite SATELLITE] [--channel CHANNEL] [--gsi_stage N]
           [other options, see --help] [figure_output_path]

    Sensors are split across MPI ranks. To plot one sensor, use --sensor. To
    plot a group of sensors, call prun(sensor_list=[...]) from a wrapper module,
    or use one of the presets above: run_microwave_sounders(),
    run_microwave_sounders2(), run_atms(), run_airs(), run_tovs(), run_avhrr().
    """
    prun()

if __name__ == "__main__":
    main()
