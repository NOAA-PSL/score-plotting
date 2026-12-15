#!/usr/bin/env python

"""Plot time series of SOCA fits to observations: bias, RMSE and number of obs used.

The metrics are requested from score-db with soca_diags_timeseries. Each figure shows one
variable for one region and SOCA stage, with one row per (sensor, satellite, level) and the
experiments overlaid. main() plots sea surface temperature (global) and sea-ice fraction (nh
and sh) with prun(), which runs under MPI; parse_arguments() defines the command-line options.
"""

import os
import pathlib
import warnings
import argparse
from datetime import datetime

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from mpi4py import MPI

from score_plotting.core_scripts import soca_diags_timeseries
from score_plotting.core_scripts import plot_config
from score_plotting.core_scripts import figure_style
from score_plotting.core_scripts import satellite_names

HOURS_PER_DAY = 24. # hours
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
ROW_HEIGHT = 2.65  # in: one row of panels and its three-line titles
TITLE_HEIGHT = 0.5  # in: the figure title

def align_to_time_domain(timeseries, time_domain, da_cycle, how='mean'):
    """Place a timeseries on the DA cycle grid of time_domain.

    Each valid time is moved to the nearest grid time, so records valid at
    the cycle time (e.g. 12Z) and records valid at the median observation
    time (e.g. 10:41) are plotted alike. Values that fall on the same grid
    time (e.g. four 6-hourly records with a 24 h da_cycle) are averaged, or
    summed if how is 'sum' (for observation counts); grid times without data
    are NaN, which breaks the lines. Valid times more than half a cycle outside time_domain are dropped.
    """
    grid = time_domain.index
    if timeseries.empty or grid.empty:
        return pd.Series(np.nan, index=grid)
    cycle = pd.Timedelta(hours=da_cycle)
    times = pd.DatetimeIndex(timeseries.index)
    if times.tz is not None:
        times = times.tz_convert(None)
    ncycles = np.floor((times - grid[0]) / cycle + 0.5)
    cycle_times = grid[0] + pd.to_timedelta(ncycles * da_cycle, unit='h')
    grouped = timeseries.astype(float).groupby(cycle_times)
    if how == 'sum':
        aligned = grouped.sum(min_count=1)
    elif how == 'mean':
        aligned = grouped.mean()
    else:
        raise ValueError(f"how must be 'mean' or 'sum', not {how!r}")
    return aligned.reindex(grid)

def config():
    """Return the plot configuration and the display names of experiments and sensors.

    Add experiment name entries to experiment_list and
    experiment_plot_dict. The order of experiment_list is used
    to determine the order of plotting.

    The command line is parsed with parse_arguments(): figure_output_path becomes
    output_path. plot_data() uses the 'color', 'ls' and 'lw' entries of
    experiment_plot_dict (running means 4 times 'lw' wide, the values of each cycle
    0.5 pt), and the friendly_names_dict entry of each experiment as its legend label.

    Returns:
        (config_dict, friendly_names_dict). config_dict holds output_path, experiment_list, experiment_plot_dict, region ('global'), sensor_list,
        variable_list, units per variable, and the start_date and stop_date of the time grid.
        friendly_names_dict maps experiment and sensor names to legend labels and row titles.
    """
    args = parse_arguments()
    config_dict = {
        'output_path': args.figure_output_path,
        'experiment_list': [
            'replay_observer_diagnostic_v1.1',
            '3dvar_coupledreanl_scoutrun_v2',
            '3dvar_coupledreanl_scoutrun_v2_osst',
            '3dvar_coupledreanl_scoutrun_sfs',
            '3dvar_coupledreanl_scoutrun_sfsv3'
                         ],
        
        'experiment_plot_dict': {
            '3dvar_coupledreanl_scoutrun_1979streamv1_test1' : {
                'color' : '#A2A4A3',
                'ls': '-',
                'lw': 1.5
            },
            '3dvar_coupledreanl_scoutrun_v1_test1' : {
                'color' : '#9b8d62',
                'ls': '-',
                'lw': 0.75 
            },
        'replay_observer_diagnostic_v1.1' : {
            'color' : '#0085CA',
            'color2': '#0085CA',
            'marker': '+',
            'ls': '-',
            'lw': 0.5,
            'ls2': '-.',
            'zorder':2
            },
        '3dvar_coupledreanl_scoutrun_v2' : {
            'color' : '#9b8d62',
            'color2': '#9b8d62',
            'marker': '+',
            'ls': '-',
            'lw': 0.5,
            'ls2': '--',
            'zorder':2
            },
        '3dvar_coupledreanl_scoutrun_v2_osst' : {
            'color' : '#565A5C',
            'color2': '#565A5C',
            'marker': '+',
            'ls': '-',
            'lw': 0.5,
            'ls2': '--',
            'zorder':3
            },
        '3dvar_coupledreanl_scoutrun_sfs' : {
            'color' : '#565A5C',
            'color2': '#565A5C',
            'marker': '+',
            'ls': '-',
            'lw': 0.5,
            'ls2': '--',
            'zorder':3
            },
        '3dvar_coupledreanl_scoutrun_sfsv3' : {
            'color' : '#565A5C',
            'color2': '#565A5C',
            'marker': '+',
            'ls': '-',
            'lw': 0.5,
            'ls2': '--',
            'zorder':3
            },
        },
        'region':'global',
        'sensor_list': ['multiple', 'avhrr', 'viirs', 'amsr2', 'ssmis'],
        'variable_list': ['seaSurfaceTemperature', 'seaIceFraction'],
        'units': {'seaSurfaceTemperature': r'$^{\circ}$C',
                  'seaIceFraction': 'unitless'},
        # bias (+/-) and RMSE (from 0) axis limits, the same for every row, O-B and O-A
        'y_limits': {'seaSurfaceTemperature': {'bias': 0.5, 'rms': 1.0},
                     'seaIceFraction': {'bias': 0.15, 'rms': 0.3}},
        'start_date': '1978-10-01 12:00:00', # first DA cycle of the time grid
        'stop_date': '2026-09-30 23:59:59',
    }
    
    friendly_names_dict={"3dvar_coupledreanl_scoutrun_1979streamv1_test1": "weakly coupled 1979stream (3DVar)",
                         '3dvar_coupledreanl_scoutrun_v1_test1': "weakly coupled scout (3DVar)",
                         '3dvar_coupledreanl_scoutrun_v2': 'scout-2',
                         '3dvar_coupledreanl_scoutrun_v2_osst': 'scout-2-osst',
                         "replay_observer_diagnostic_v1.1": "Replay",
                         "osd": "ocean station data (OSD)",
                         "xbt": "expendable bathythermograph (XBT)",
                         "ctd": "conductivity-temperature-depth (CTD)",
                         "mbt": "mechanical bathythermograph (MBT)",
                         "multiple": "Multi-sensor SST",
                         "avhrr": "Advanced Very-High Resolution Radiometer",
                         "viirs": "Visible Infrared Imaging Radiometer Suite",
                         "amsr2": "Advanced Microwave Scanning Radiometer 2",
                         "ssmis": "Special Sensor Microwave Imager/Sounder",
                         "3dvar_coupledreanl_scoutrun_sfs": 'SFS-test',
                         "3dvar_coupledreanl_scoutrun_sfsv3": 'SFSv0.3',
                         }
                         
    return plot_config.add_experiments(config_dict, friendly_names_dict, 'soca')
    
def parse_arguments(default_da_cycle=24.):
    """Parse the command-line arguments of the SOCA figure script.

    Parameters:
        default_da_cycle: default value of --da_cycle (hours).

    Returns:
        The argparse namespace with figure_output_path (default: the home directory),
        interactive, sensor and variable ('all' or one name), soca_stage (1 = ombg,
        2 = oman; default 1), da_cycle (hours), days_to_smooth (default 8.0),
        qc_threshold (int, default 0) and dark_theme.
    """
    parser = argparse.ArgumentParser(
        description='Script to create SOCA diagnostics timeseries figures for '
                    'ocean monitoring')
    
    # Make figure_output_path optional (defaults to $HOME)
    parser.add_argument('figure_output_path', type=str, nargs='?',
                        default=pathlib.Path.home(),
                        help='Path to where figures will be saved')
    
    # Add an argument for interactive plotting
    parser.add_argument('--interactive', action='store_true',
                        help='Enable interactive plotting. If specified, plots will be displayed interactively.')
    
    # Add optional argument for sensor
    parser.add_argument('--sensor', type=str, default='all',
                        help='Sensor name (e.g., ctd, xbt)')
                        
    # Add optional argument for variable
    parser.add_argument('--variable', type=str, default='all',
                        help='variable name (e.g., waterTemperature)')
                        
    parser.add_argument('--soca_stage', type=int, default=1,
                        help='SOCA analysis iteration (1==ombg, 2==oman)')
                        
    # Add DA cycle as an argument
    parser.add_argument('--da_cycle', type=float, default=default_da_cycle,
                        help='The DA cycle duration in hours (default: 6 for SST, 24 otherwise)')
    
    # Add days to smooth as an argument (optional, default to 8.0)
    parser.add_argument('--days_to_smooth', type=float, default=8.,
                        help='Number of days to smooth (default: 8.0)')
    parser.add_argument('--qc_threshold', type=int, default=0)
                        
    parser.add_argument(
        '--dark_theme', 
        action='store_true',  # If this argument is provided, dark_theme will be True
        help="Enable dark theme (default is False)"
    )
    
    args = parser.parse_args()

    return args

def get_data_frame(experiment_list, sensor_list, variable_list,
                   start_date='1978-10-01 12:00:00',
                   stop_date='2025-09-30 12:00:00',
                   region='global',
                   soca_it=1):
    """Request the SOCA metrics of the given experiments, sensors and variables.

    For each sensor and variable, the metrics f'{stat}_{variable}_{sensor}_{group}' for stat
    mean, StdDev, rms and count, and f'mean_{variable}_{sensor}_ObsError', are requested
    with soca_diags_timeseries.get_data_frame() for the region and the time_valid range from
    start_date to stop_date. group is 'ombg' if soca_it is 1 and 'oman' if it is 2.

    Returns:
        The records DataFrame without duplicate records.
    """
        
    soca_it = int(soca_it)
    if soca_it == 1:
        group = 'ombg'
    elif soca_it == 2:
        group = 'oman'
    
    metric_list = list()
    for sensor in sensor_list:
        for variable in variable_list:
            metric_list.append(f'mean_{variable}_{sensor}_{group}')
            metric_list.append(f'StdDev_{variable}_{sensor}_{group}')
            metric_list.append(f'mean_{variable}_{sensor}_ObsError')
            metric_list.append(f'rms_{variable}_{sensor}_{group}')
            metric_list.append(f'count_{variable}_{sensor}_{group}')
        
    return soca_diags_timeseries.get_data_frame(
                                                experiment_list,
                                                metric_list,
                                                start_date=start_date,
                                                stop_date=stop_date,
                                                region=region)

class SOCADiagsFit2ObsFig(object):
    """Bias, RMSE and observation-count time-series figures of SOCA fits to observations.

    build_timeseries() makes one figure per variable with one row per (sensor, satellite,
    level) and the columns bias, RMSE and N obs; each panel overlays the experiments.
    """
    def __init__(self, data_frame=None, input_data_frame=False,
                 soca_it=1):
        """Load the configuration and the metric records.

        Calls config() (which parses the command line) and sets experiment_list,
        sensor_list, variable_list and region from it.

        Parameters:
            data_frame: metric records, used when input_data_frame is True.
            input_data_frame: if False, the records are requested with get_data_frame().
            soca_it: SOCA stage, converted to int: 1 for ombg (O-B) or 2 for oman (O-A).
        """
        self.soca_it = int(soca_it)
        self.config_dict, self.friendly_names_dict = config()
        self.experiment_list = self.config_dict['experiment_list']
        self.sensor_list = self.config_dict['sensor_list']
        self.variable_list = self.config_dict['variable_list']
        self.region = self.config_dict['region']
                
        if input_data_frame:
            self.data_frame = data_frame
        else:
            self.data_frame = get_data_frame(self.experiment_list,
                                             self.config_dict['start_date'],
                                             self.config_dict['stop_date'],
                                             region=self.region,
                                             soca_it=self.soca_it)
    
    def config_figure_params(self, days_to_smooth=1.):
        """Apply the figure style and set the colors, the smoothing window and the time grid.

        Applies figure_style.use_style (with the dark theme if self.dark_theme), replaces the
        experiment colors that are too dark for the dark theme
        (plot_config.use_dark_theme_colors) and sets default_plot_color (zero lines) and fill_color. window_size is days_to_smooth days, min_periods is the rounded number of DA
        cycles in that window, and time_domain is a NaN series every self.da_cycle hours from
        config_dict['start_date'] to config_dict['stop_date']. self.dark_theme and
        self.da_cycle must already be set (build_timeseries() sets them).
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
    
    def align_to_time_domain(self, timeseries, how='mean'):
        """Place timeseries on self.time_domain with the module-level align_to_time_domain()."""
        return align_to_time_domain(timeseries, self.time_domain, self.da_cycle,
                                    how=how)

    def build_timeseries(self, interactive_figure=False, ncols=3,
                         da_cycle = 6., # hours
                         days_to_smooth = 1., # days
                         dark_theme=False,
                         qc_threshold=0):
        """Make one figure per variable with one row per (sensor, satellite, level).

        Sets dark_theme and da_cycle, calls config_figure_params() and creates
        config_dict['output_path'] if needed. The metric group is 'ombg' (O-B) for soca_it 1
        and 'oman' (O-A) for soca_it 2 or more. For each sensor of sorted(self.sensor_list)
        that is in config_dict['sensor_list'] (if the variable is in
        config_dict['variable_list']), a SOCADiagsTimeSeries is built from self.data_frame
        for each experiment and metric (mean, StdDev, rms and count of the group, and mean
        ObsError); metrics that raise KeyError are dropped with a warning. Each
        (sat_short_name, level) pair in the records of these metrics (sorted with key=str)
        becomes a figure row; a sensor without records gets one empty row. plot_data() fills
        the bias, RMSE and N obs columns. Row titles omit missing and 'unknown' satellite and
        level values; the suptitle shows the region, the fit and, if set, the
        creation time of the last SOCADiagsTimeSeries (when the metrics were downloaded).
        All rows share the bias limits (symmetric about zero) and the RMSE limits (from
        zero) of config_dict['y_limits'][variable], so O-B and O-A figures match; for a
        variable without limits, 10% beyond the largest running mean (self.bias_lim,
        self.rms_lim). Each count axis starts at zero.

        Figures are drawn at the AMS full-page width (figure_style), ROW_HEIGHT inches per
        row, with the experiment legend in the left panel of each row and no panel letters.
        They are shown if interactive_figure is True; otherwise
        figure_style.save_figure writes them to the output directory as
        gdas_ocean_{variable}_omb.png (_oma.png for O-A) for the 'global' region, or as
        gdas_{region}_{variable}_omb.png (_oma.png) for other regions, at 600 ppi, with
        the caption (.txt, describe()) beside them.

        Parameters:
            interactive_figure: show the figures instead of saving them.
            ncols: number of subplot columns; columns 0-2 are filled.
            da_cycle: DA cycle in hours, the spacing of the time grid.
            days_to_smooth: width in days of the centered rolling-mean window.
            dark_theme: use the dark theme colors and grid lines.
            qc_threshold: passed to SOCADiagsTimeSeries.build() to select the QC usage.
        """
        self.dark_theme = dark_theme
        self.da_cycle = da_cycle
        self.config_figure_params(days_to_smooth=days_to_smooth)
        
        output_dir = self.config_dict['output_path']
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        formatter = mdates.ConciseDateFormatter(locator)
        
        month_locator = mdates.MonthLocator(interval=3)
        
        # Check if the directory exists, and create it if it doesn't
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        nrows = 0
        
        if self.soca_it == 1:
            self.group = 'ombg'
        elif self.soca_it >= 2:
            self.group = 'oman'
        
        for variable in self.variable_list:
            row_list = list() # one figure row per (sensor, satellite, level)
            for sensor in sorted(self.sensor_list):
                self.max_yerr=0.
                
                if sensor in self.config_dict['sensor_list'] and variable in self.config_dict['variable_list']:
                    experiment_timeseries_datetime_init=None
                    metric_list = [f'mean_{variable}_{sensor}_{self.group}',
                                   f'StdDev_{variable}_{sensor}_{self.group}',
                                   f'mean_{variable}_{sensor}_ObsError',
                                   f'rms_{variable}_{sensor}_{self.group}',
                                   f'count_{variable}_{sensor}_{self.group}',
                                 ]
                                     
                    self.experiment_timeseries_dict = dict()
                    for experiment in self.experiment_list:
                        self.experiment_timeseries_dict[experiment] = dict()
                        for metric in metric_list:
                            try:
                                self.experiment_timeseries_dict[
                                    experiment][metric] = soca_diags_timeseries.SOCADiagsTimeSeries(
                                                    self.config_dict['start_date'],
                                                    self.config_dict['stop_date'],
                                                    data_frame=self.data_frame,
                                                    input_data_frame=True,
                                                    experiment_name=experiment,
                                                    metric_types=metric)
                                                    
                                experiment_timeseries_datetime_init = self.experiment_timeseries_dict[
                                    experiment][metric].init_datetime
                                
                                self.experiment_timeseries_dict[experiment][metric].build(qc_threshold=qc_threshold)
                                
                            except KeyError: # remove metric from dict if no records returned                
                                self.experiment_timeseries_dict[experiment].pop(metric, None)
                                warnings.warn(f'missing {sensor} {variable} records for '
                                              f'{experiment} experiment: {metric}')
                    
                    # one row per satellite and level (one empty row if the sensor has no records)
                    sensor_df = self.data_frame[self.data_frame['name'].isin(metric_list)]
                    for sat_short_name, level in sorted(set(zip(sensor_df['sat_short_name'], sensor_df['level'])), key=str) or [(None, None)]:
                        row_list.append((sensor, sat_short_name, level, self.experiment_timeseries_dict))
            
            axes_row = 0
            self.plotted_experiments = []
            self.bias_lim = self.rms_lim = 0.  # largest |bias| and RMSE running means
            self.fig, self.axes = figure_style.subplots(
                len(row_list), ncols, height=ROW_HEIGHT * len(row_list) + TITLE_HEIGHT,
                dark=self.dark_theme, sharex=True, sharey=False, squeeze=False)
            column_width = self.fig.get_size_inches()[0] / ncols

            for sensor, sat_short_name, level, experiment_timeseries_dict in row_list:
                    self.experiment_timeseries_dict = experiment_timeseries_dict
                    sat_level = ' '.join(str(x) for x in (satellite_names.get_longname(sat_short_name), level) if pd.notna(x) and x != 'unknown')
                    sensor_name = self.friendly_names_dict[sensor]

                    self.db_name = os.getenv('SCORE_POSTGRESQL_DB_NAME')

                    # subplot titles: statistic and sensor (wrapped to the column), then
                    # satellite and level
                    for col_idx, stat in enumerate(('Bias', 'RMSE', 'N obs')):
                        self.axes[axes_row, col_idx].set_title(
                            f"{figure_style.wrap(f'{stat}: {sensor_name}', column_width)}"
                            f"\n{sat_level}")

                    # vertical axes labels
                    units = figure_style.units(self.config_dict['units'][variable])
                    self.axes[axes_row, 0].set_ylabel(f'Mean error ({units})')
                    self.axes[axes_row, 1].set_ylabel(f'RMS error ({units})')
                    self.axes[axes_row, 2].set_ylabel('Observations used')

                    self.axes[axes_row, 0].axhline(color=self.default_plot_color, lw=0.5)

                    # Set ticks on both left and right vertical axes
                    self.axes[axes_row, 0].tick_params(axis='y', which='both', left=True, right=True)
                    self.axes[axes_row, 1].tick_params(axis='y', which='both', left=True, right=True)
                    self.axes[axes_row, 2].tick_params(axis='y', which='both', left=True, right=True)

                    self.axes[axes_row, 0].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)
                    self.axes[axes_row, 1].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)
                    self.axes[axes_row, 2].tick_params(axis='x', which='both', top=True, bottom=True,
                                             labelbottom=True)

                    self.plot_data(axes_row, variable, sensor, f'{sat_short_name}_{level}')

                    for col_idx in range(ncols):
                        if self.dark_theme:
                            self.axes[axes_row, col_idx].grid(True)
                        self.axes[axes_row, col_idx].xaxis.set_major_locator(locator)
                        self.axes[axes_row, col_idx].xaxis.set_major_formatter(formatter)
                        self.axes[axes_row, col_idx].xaxis.set_minor_locator(month_locator)

                    axes_row += 1

            # bias and RMSE axes shared by all rows (and by O-B and O-A), centered on or
            # starting at zero; without configured limits, 10% beyond the largest running
            # mean; counts from zero to the data of each row
            limits = self.config_dict.get('y_limits', {}).get(variable, {})
            bias_lim = limits.get('bias', 1.1 * self.bias_lim)
            rms_lim = limits.get('rms', 1.1 * self.rms_lim)
            for row in range(len(row_list)):
                if bias_lim > 0:
                    self.axes[row, 0].set_ylim(-bias_lim, bias_lim)
                if rms_lim > 0:
                    self.axes[row, 1].set_ylim(0, rms_lim)
                self.axes[row, 2].set_ylim(bottom=0)

            downloaded = (experiment_timeseries_datetime_init.ctime()
                          if experiment_timeseries_datetime_init else None)
            title = (f"GDAS {self.region} {variable} {self.fit_name()} "
                     f"[metrics downloaded{f' {downloaded}' if downloaded else ''}]")
            self.fig.suptitle(figure_style.wrap(title, self.fig.get_size_inches()[0]))

            if self.region=='global':
                if self.soca_it ==1:
                    fig_title=f'gdas_ocean_{variable}_omb.png'
                elif self.soca_it >=2:
                    fig_title=f'gdas_ocean_{variable}_oma.png'

            else:
                if self.soca_it ==1:
                    fig_title=f'gdas_{self.region}_{variable}_omb.png'
                elif self.soca_it >=2:
                    fig_title=f'gdas_{self.region}_{variable}_oma.png'

            if interactive_figure:
                plt.show()
            else:
                figure_style.save_figure(self.fig, os.path.join(output_dir, fig_title),
                                         self.describe(variable, downloaded),
                                         allow_title=True, statistics=True)
            plt.close(self.fig)

    def limits_text(self, variable):
        """Caption sentence on the vertical axis limits of the figure of ``variable``."""
        limits = self.config_dict.get('y_limits', {}).get(variable)
        if limits:
            units = self.config_dict['units'][variable]
            units = '' if units == 'unitless' else ' ' + units.replace(r'$^{\circ}$', '°')
            return (f"All rows, and the O-B and O-A figures, share the bias axis "
                    f"(\N{MINUS SIGN}{limits['bias']:g} to {limits['bias']:g}{units}) and the RMS "
                    f"error axis (0 to {limits['rms']:g}{units}); values beyond them are cut "
                    "off; the count axes start at zero.")
        return ("All rows share the bias axis, centered on zero, and the RMS error axis, "
                "starting at zero, both reaching 10% beyond the largest running mean; the "
                "count axes start at zero.")

    def fit_name(self):
        """'background fit to observations (O-B)', or the analysis fit (O-A) for soca_it >= 2."""
        if self.soca_it >= 2:
            return 'analysis fit to observations (O-A)'
        return 'background fit to observations (O-B)'

    def describe(self, variable, downloaded=None):
        """Caption of the figure of ``variable``: what it shows, the statistics and the data."""
        state = 'analysis' if self.soca_it >= 2 else 'background'
        names = ', '.join(self.friendly_names_dict[e] for e in self.plotted_experiments) or 'none'
        start, stop = self.config_dict['start_date'][:10], self.config_dict['stop_date'][:10]
        return figure_style.Caption(
            summary=(f"GDAS {self.region} {state} fit to {variable} observations, {start} to "
                     f"{stop}: bias (observation minus {state}; left), RMS error (center) and "
                     "number of observations used (right) of each experiment, one row per "
                     "sensor, satellite and level."),
            details=("Shading around the bias is plus or minus one standard error (the standard "
                     "deviation divided by the square root of the number of observations) of "
                     f"each cycle. {self.limits_text(variable)}"),
            statistics=(f"{figure_style.running_mean_text(self.days_to_smooth, self.da_cycle, self.min_periods)} "
                        f"Statistics are averaged, and counts summed, on the {self.da_cycle:g}-hourly "
                        "data assimilation cycle grid; no significance tests."),
            data=(f"Experiments: {names}. Metrics from score-db"
                  f"{f', downloaded {downloaded}' if downloaded else ''}."))
    
    def plot_data(self, axes_row, variable, sensor, sat_level,
                     alpha_foreground=0.9,
                     alpha_background=0.3,):    
        """Plot the bias, RMSE and N obs time series of all experiments on one figure row.

        Uses the statistics in self.experiment_timeseries_dict whose keys are
        f'{stat}_{variable}_{sat_level}_{self.group}' and that have values for sensor. The
        series are placed on the DA cycle grid with align_to_time_domain() (counts summed,
        other statistics averaged). Column 0 shows the bias smoothed with a centered rolling
        mean (window_size, min_periods) over a band of bias +/- StdDev / sqrt(count); columns
        1 and 2 show the RMSE and the count with their rolling means. self.max_yerr is
        updated with the largest mean ObsError value, self.bias_lim and self.rms_lim with
        the largest absolute bias and RMSE running means. Only column 0 gets a legend.

        Parameters:
            axes_row: row of self.axes to plot on.
            variable: variable name, e.g. 'seaSurfaceTemperature'.
            sensor: sensor name (metric_instrument_name).
            sat_level: f'{sat_short_name}_{level}' part of the statistic keys.
            alpha_foreground: not used.
            alpha_background: alpha of the band and of the unsmoothed lines.
        """
        
        for experiment, timeseries_dict in self.experiment_timeseries_dict.items():
            for full_stat_name, timeseries_data in timeseries_dict.items():
                for stat_label, value_dict in timeseries_data.value_dict.items():
                    
                    if stat_label == f'mean_{variable}_{sat_level}_{self.group}' and value_dict.get(sensor):
                        # mean error plot
                        bias_timeseries = pd.Series(
                            data=np.array(
                                value_dict[sensor]
                            ),
                            index=timeseries_data.timestamp_dict[stat_label][sensor]
                        ).astype(float)
                        
                        std_timeseries = pd.Series(
                            data=np.array(
                                timeseries_dict[f'StdDev_{variable}_{sensor}_{self.group}'].value_dict[
                                    f'StdDev_{variable}_{sat_level}_{self.group}'][sensor]
                            ),
                            index=timeseries_dict[f'StdDev_{variable}_{sensor}_{self.group}'].timestamp_dict[
                                f'StdDev_{variable}_{sat_level}_{self.group}'][sensor]
                        ).astype(float)
                        
                        nobs_used_timeseries = pd.Series(
                            data=np.array(
                                timeseries_dict[f'count_{variable}_{sensor}_{self.group}'].value_dict[
                                    f'count_{variable}_{sat_level}_{self.group}'][sensor]
                            ),
                            index=timeseries_dict[f'count_{variable}_{sensor}_{self.group}'].timestamp_dict[
                                f'count_{variable}_{sat_level}_{self.group}'][sensor]
                        ).astype(float)

                        bias_timeseries = self.align_to_time_domain(bias_timeseries)
                        std_timeseries = self.align_to_time_domain(std_timeseries)
                        nobs_used_timeseries = self.align_to_time_domain(
                            nobs_used_timeseries, how='sum')

                        standard_errs = std_timeseries / np.sqrt(nobs_used_timeseries)
                        
                        mean_values_smooth = bias_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                        
                        self.bias_lim = np.max(np.nan_to_num(np.abs(mean_values_smooth.values)),
                                               initial=self.bias_lim)

                        yerr_bot = bias_timeseries - standard_errs
                        yerr_top = bias_timeseries + standard_errs
                        
                        if experiment not in self.plotted_experiments:
                            self.plotted_experiments.append(experiment)
                        self.axes[axes_row, 0].fill_between(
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
                        
                        self.axes[axes_row, 0].plot(
                            mean_values_smooth.index,
                            mean_values_smooth.values,
                            marker='none',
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
                        self.axes[axes_row,0].legend(loc='best', frameon=True)
                
                    elif stat_label == f'rms_{variable}_{sat_level}_{self.group}' and value_dict.get(sensor):
                        # RMS error plot
                        rmse_timeseries = pd.Series(
                            data=np.array(
                                value_dict[sensor]
                            ),
                            index=timeseries_data.timestamp_dict[stat_label][sensor]
                        ).astype(float)
                        
                        mean_obs_err_timeseries = pd.Series(
                            data=np.array(
                                timeseries_dict[f'mean_{variable}_{sensor}_ObsError'].value_dict[
                                    f'mean_{variable}_{sat_level}_ObsError'][sensor]
                            ),
                            index=timeseries_dict[f'mean_{variable}_{sensor}_ObsError'].timestamp_dict[
                                f'mean_{variable}_{sat_level}_ObsError'][sensor]
                        ).astype(float)

                        self.max_yerr = np.max(
                            np.nan_to_num(mean_obs_err_timeseries.values),
                            initial=self.max_yerr
                        )
                        
                        rmse_timeseries = self.align_to_time_domain(rmse_timeseries)
                        
                        rmse_values_smooth = rmse_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                        self.rms_lim = np.max(np.nan_to_num(rmse_values_smooth.values),
                                              initial=self.rms_lim)

                        self.axes[axes_row, 1].plot(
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
                        
                        self.axes[axes_row, 1].plot(
                            rmse_values_smooth.index,
                            rmse_values_smooth.values,
                            marker='none',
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
                                        
                    elif stat_label == f'count_{variable}_{sat_level}_{self.group}' and value_dict.get(sensor):
                        nobs_used_timeseries = pd.Series(
                            data=np.array(
                                value_dict[sensor]
                            ),
                            index=timeseries_data.timestamp_dict[stat_label][sensor]
                        ).astype(float)

                        nobs_used_timeseries = self.align_to_time_domain(
                            nobs_used_timeseries, how='sum')
                        
                        nobs_used_smooth = nobs_used_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                        
                        self.axes[axes_row, 2].plot(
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
                        
                        self.axes[axes_row, 2].plot(
                            nobs_used_smooth.index,
                            nobs_used_smooth.values,
                            marker='none',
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

def prun(experiment_list=None, sensor_list=None, variable_list=None, start_date=None, stop_date=None, region=None, da_cycle=24.):
    """Make the figures for the given experiments, sensors and variables using MPI.

    Arguments left as None are taken from config(); --sensor and --variable, unless 'all',
    replace sensor_list and variable_list. MPI rank 0 requests the records with
    get_data_frame() from half a DA cycle before start_date to half a DA cycle after
    stop_date, splits them by variable (metric_type) and distributes contiguous blocks of
    variables over the ranks (the first len(variable_list) % size ranks get one more). Each
    rank makes a SOCADiagsFit2ObsFig per assigned variable, with the time grid from
    start_date to stop_date, and calls build_timeseries() with the command-line options,
    which saves one PNG per variable (or shows it with --interactive).

    Parameters:
        start_date, stop_date: '%Y-%m-%d %H:%M:%S' strings.
        region: region name, e.g. 'global', 'nh' or 'sh'.
        da_cycle: default of --da_cycle (DA cycle in hours).
    """
    args = parse_arguments(default_da_cycle=da_cycle)
    soca_stage = args.soca_stage
    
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
            
    if region is None:
        region = global_config_dict['region']
    
    if args.variable != 'all':
        variable_list = [args.variable]
    
    if variable_list is None:
        variable_list = list()
        for var in global_config_dict['variable_list']:
            variable_list.append(var)
            
    # Rank 0 prepares the data
    if rank == 0:
        # records valid within half a DA cycle of start_date or stop_date
        # belong to the first or last plotted cycle
        half_cycle = pd.Timedelta(hours=0.5 * args.da_cycle)
        global_data_frame = get_data_frame(
            experiment_list,
            sensor_list,
            variable_list,
            region=region,
            start_date=(pd.Timestamp(start_date) - half_cycle).strftime(DATE_FORMAT),
            stop_date=(pd.Timestamp(stop_date) + half_cycle).strftime(DATE_FORMAT),
            soca_it=soca_stage)

        # Split the data by variable (one part per variable)
        data_frame_parts_dict = dict()

        for var in variable_list:
            data_frame_parts_dict[var] = global_data_frame[
                global_data_frame['metric_type'] == var]

    else:
        data_frame_parts_dict = None

    # Calculate how many variables each process should handle
    vars_per_process = len(variable_list) // size

    # Handle leftover sensors (remaining variables are distributed to the first few processes)
    leftover_vars = len(variable_list) % size
    
    if rank == 0:
        for i in range(0, size):
            # Calculate the subset of variables for this rank
            start_idx = i * vars_per_process + min(i, leftover_vars)
            end_idx = start_idx + vars_per_process + (1 if i < leftover_vars else 0)
            rank_vars = variable_list[start_idx:end_idx]
            
            # Prepare the data for this rank
            data_to_send = {var: data_frame_parts_dict[var] for var in rank_vars}

            if i==0:
                local_data_frames = data_to_send
            else:
                comm.send(data_to_send, dest=i, tag=11+i)
    else:
        local_data_frames = comm.recv(source=0, tag=11+rank)

    # Each process works on its part of the data
    if local_data_frames is not None:
        for var, data_frame in local_data_frames.items():
            # Only work on data for the specific variable assigned to the process
            experiment_metrics_timeseries_data = SOCADiagsFit2ObsFig(
                data_frame=data_frame,
                input_data_frame=True,
                soca_it=soca_stage
            )
            experiment_metrics_timeseries_data.variable_list = [var]
            experiment_metrics_timeseries_data.sensor_list = sensor_list
            experiment_metrics_timeseries_data.experiment_list = experiment_list
            experiment_metrics_timeseries_data.region = region
            experiment_metrics_timeseries_data.config_dict['start_date'] = start_date
            experiment_metrics_timeseries_data.config_dict['stop_date'] = stop_date
            experiment_metrics_timeseries_data.build_timeseries(interactive_figure=args.interactive,
                                                                days_to_smooth=args.days_to_smooth,
                                                                da_cycle=args.da_cycle,
                                                                dark_theme=args.dark_theme,
                                                                qc_threshold=args.qc_threshold)

def main(start_date=None, stop_date=None):
    """Make the sea surface temperature and sea-ice fraction figures.

    Calls prun() for seaSurfaceTemperature with the 'multiple', 'avhrr' and 'viirs' sensors,
    a 6 h default DA cycle and the configured region ('global'), then for seaIceFraction with
    the 'amsr2' and 'ssmis' sensors and the 24 h default DA cycle in the 'nh' and then the
    'sh' region. start_date and stop_date are passed to each call (None: the config() dates).
    """
    prun(sensor_list=['multiple','avhrr', 'viirs'],
         variable_list=['seaSurfaceTemperature'],
         da_cycle=6.,
         start_date=start_date,
         stop_date=stop_date)
    prun(sensor_list=['amsr2', 'ssmis'],
        variable_list=['seaIceFraction'],region='nh',
        start_date=start_date,
        stop_date=stop_date)
    prun(sensor_list=['amsr2', 'ssmis'],
        variable_list=['seaIceFraction'],region='sh',
        start_date=start_date,
        stop_date=stop_date)

if __name__ == "__main__":
    main()
