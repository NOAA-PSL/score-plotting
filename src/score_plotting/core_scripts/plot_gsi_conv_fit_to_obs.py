#!/usr/bin/env python

"""Create GSI conventional-observation fit-to-obs time series figures.

The count, bias and rms metrics of the observation departures (Ob - Bg for GSI
stage 1, Ob - Anal for stage >= 2) are read from score-db through
gsistats_conv_timeseries for each experiment, observation type and fit variable.
Without pressure bins, each variable gets one figure of bias, RMS and
number-of-observations-assimilated time series with one row per observation
instrument. With pressure bins, each variable and observation type gets a
time-pressure figure and a seasonal profile figure. Figures are drawn at the
AMS full-page width in the publication style (figure_style) and saved by
figure_style.save_figure as 600 ppi PNG files, each with a PDF and a caption
(.txt) beside it, in the output path given on the command line (or shown with
--interactive); prun() splits the work over MPI ranks.
"""

import os
import pathlib
import warnings
import argparse
from datetime import datetime

import numpy as np
from scipy.signal import detrend
from scipy import stats as scipy_stats
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import pandas as pd
from mpi4py import MPI

from score_plotting.core_scripts import gsistats_conv_timeseries
from score_plotting.core_scripts import plot_config
from score_plotting.core_scripts import figure_style

HOURS_PER_DAY = 24. # hours
P_TEST_LEVEL = 0.01
# Figure heights (in) at the AMS full-page width (figure_style.WIDTHS['ams']['full'])
ROW_HEIGHT = 1.75  # line figures: one row of bias, RMS and count panels
TITLE_HEIGHT = 0.75  # line figures: the figure title and the legend below the panels
LEGEND_COLUMNS = 5  # line figures: legend entries per line
PRESSURE_ROW_HEIGHT = 1.15  # time-pressure figures: one panel, its label and its colorbar
PRESSURE_TITLE_HEIGHT = 0.6  # time-pressure figures: the three-line figure title
SEASON_ROW_HEIGHT = 1.9  # seasonal figures: one season of profile panels
SEASON_TITLE_HEIGHT = 0.7  # seasonal figures: the four-line figure title
MINUS = '\N{MINUS SIGN}'  # in the labels of the difference panels

def config():
    """Add experiment name entries to experiment_list and
    experiment_plot_dict. The order of experiment_list is used
    to determine the order of plotting.

    The command line is parsed with parse_arguments(), and the
    figure_output_path argument becomes config_dict['output_path'].

    Returns:
        (config_dict, friendly_names_dict). config_dict holds 'output_path',
        'experiment_list', the plot style of each experiment
        ('experiment_plot_dict'), the observation type codes ('sensor_list'),
        the fit variables ('variable_list'), fixed color-scale limits per
        variable for the pressure-bin figures ('color_limits') and the default
        'start_date' and 'stop_date' ('%Y-%m-%d %H:%M:%S'). friendly_names_dict
        maps experiment names to the labels shown in the figures.
    """
    args = parse_arguments()
    config_dict = {
        'output_path': args.figure_output_path,
        'experiment_list': [
            'cfsr',
            'GDAS',
            'NASA_GEOSIT_GSISTATS',
            'replay_observer_diagnostic_v1.1',
            'scout_run_v1',
            '3dvar_coupledreanl_scoutrun_v1_test1',
            '3dvar_coupledreanl_scoutrun_v2',
            '3dvar_coupledreanl_scoutrun_v2_osst',
            '3dvar_coupledreanl_scoutrun_sfsv3',
                         ],
        
        'experiment_plot_dict': {
                        'NASA_GEOSIT_GSISTATS' :
                {'color' : '#691917',
                 'color2': '#691917',
                 'marker': 'x',
                 'ls': '-',
                 'ls2': ':',
                 'lw': 1.0,
                 'zorder':1
            },
            'cfsr' :
               {'color' : '#2160ae',
                'color2': '#2160ae',
                'marker': 'x',
                'ls': '-',
                'ls2': ':',
                'lw': 1.,
                'zorder':1,
            },
            
            'GDAS' : {
                'color' : '#2160ae',
                'ls': '-',
                'lw': 1.0
            },
            'replay_observer_diagnostic_v1.1' : {
                'color' : '#29cfed',
                'color2': '#29cfed',
                'marker': '+',
                'ls': '-',
                'lw': 0.5,
                'ls2': '-.',
                'zorder':2
            },
            'scout_run_v1' : {
                'color' : '#000000',
                'ls': '-',
                'lw': 0.5
            },
            'replay_observer_diagnostic_overlap' : {
                'color' : '#29cfed',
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
                'color2': '#9b8d62',
                'marker': '+',
                'ls': '-',
                'lw': 0.5,
                'ls2': '--',
                'zorder':2
            },
            '3dvar_coupledreanl_scoutrun_v2_osst' : {
                'color' : 'orange',
                'color2': '#9b8d62',
                'marker': '+',
                'ls': '-',
                'lw': 0.5,
                'ls2': '--',
                'zorder':3
            },
            '3dvar_coupledreanl_scoutrun_test3restart_v22' : {
                'color' : 'orange',
                'color2': '#9b8d62',
                'marker': '+',
                'ls': '-',
                'lw': 0.5,
                'ls2': '--',
                'zorder':3
            },
            '3dvar_coupledreanl_scoutrun_sfsv3' : {
                'color' : 'orange',
                'color2': '#9b8d62',
                'marker': '+',
                'ls': '-',
                'lw': 0.5,
                'ls2': '--',
                'zorder':3
            },
        },
        'sensor_list': [111, 112, 120, 122, 126, 130, 131, 132, 133, 134, 135,
                        150, 151, 152, 153, 154, 156, 157, 158, 159, 164, 165,
                        170, 171, 174, 175, 180, 181, 182, 183, 187, 188, 191,
                        192, 193, 194, 195, 199, 210, 220, 221, 222, 223, 224, 227,
                        228, 229, 230, 231, 232, 233, 234, 235, 240, 241, 242,
                        243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
                        254, 255, 256, 257, 258, 259, 260, 270, 271, 280, 281,
                        282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292,
                        293, 294, 295, 299, 'all'
                    ]  ,
        'variable_list': [
            'fit_psfc_data', # fit of surface pressure data (hPa)
            # other fit variables: fit_uv_data (u, v wind; m/s), fit_t_data
            # (temperature; K), fit_q_data (moisture; % of qsaturation guess)
        ],
        'color_limits': {
            'fit_uv_data': {
                'bias': 2.0,
                'rms': 10.0,
                'bias_diff': 2.0,
                'rms_diff': 5.0,
            },
            'fit_t_data': {
                'bias': 1.25,
                'rms': 2.5,
                'bias_diff': 1.25,
                'rms_diff': 1.25,
            },
            'fit_q_data': {
                'bias': 5.0,
                'rms': 25.0,
                'bias_diff': 5.0,
                'rms_diff': 5.0,
            },
        },
        'start_date': '1996-10-01 00:00:00',
        'stop_date': '2026-09-30 23:59:59',
    }
    
    friendly_names_dict={
            "scout_run_v1": "scout-atm",
            "NASA_GEOSIT_GSISTATS": "GEOS-IT",
            "GDAS": "GDAS",
            "replay_observer_diagnostic_v1.1": "Replay",
            "replay_observer_diagnostic_overlap": "UFS-replay-overlap",
            "3dvar_coupledreanl_scoutrun_v1_test1": "scout-1",
            '3dvar_coupledreanl_scoutrun_v2': "scout-2",
            '3dvar_coupledreanl_scoutrun_v2_osst': "scout-2-osst",
            'cfsr':"CFSR",
            '3dvar_coupledreanl_scoutrun_restart_v21':"scout-2r",
            '3dvar_coupledreanl_scoutrun_test3restart_v22' :"scout-2t3r",
            '3dvar_coupledreanl_scoutrun_sfsv3': "SFSv0.3"
                         }
                         
    return plot_config.add_experiments(config_dict, friendly_names_dict, 'conv')
    
def parse_arguments():
    """Parse the command-line arguments of the conventional-observation figures.

    Arguments: figure_output_path (optional positional; default: the home
    directory), --interactive, --sensor and --variable (default 'all'),
    --gsi_stage (1 == ombg, 2 == oman; default 1), --da_cycle (hours; default
    6.0), --days_to_smooth (default 8.0), --pressure_bins and --dark_theme.
    Unrecognized arguments make argparse exit with an error.

    Returns:
        argparse.Namespace with the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description='Script to create GSI diagnostics timeseries figures for '
                    'conventional surface observation monitoring')
    
    # Make figure_output_path optional (defaults to $HOME)
    parser.add_argument('figure_output_path', type=str, nargs='?',
                        default=pathlib.Path.home(),
                        help='Path to where figures will be saved')
    
    # Add an argument for interactive plotting
    parser.add_argument('--interactive', action='store_true',
                        help='Enable interactive plotting. If specified, plots will be displayed interactively.')
    
    # Add optional argument for sensor
    parser.add_argument('--sensor', type=str, default='all',
                        help='Sensor name (e.g., rawinsonde)')
                        
    # Add optional argument for variable
    parser.add_argument('--variable', type=str, default='all',
                        help='variable name (e.g., fit_psfc_data)')
                        
    parser.add_argument('--gsi_stage', type=int, default=1,
                        help='GSI analysis iteration (1==ombg, 2==oman)')
                        
    # Add DA cycle as an argument (optional, default to 6.0)
    parser.add_argument('--da_cycle', type=float, default=6.,
                        help='The DA cycle duration in hours (default: 6.0)')
    
    # Add days to smooth as an argument (optional, default to 8.0)
    parser.add_argument('--days_to_smooth', type=float, default=8.,
                        help='Number of days to smooth (default: 8.0)')
                        
    parser.add_argument('--pressure_bins', action='store_true',help="analyze array metrics by pressure bins")
                        
    parser.add_argument(
        '--dark_theme', 
        action='store_true',  # If this argument is provided, dark_theme will be True
        help="Enable dark theme (default is False)"
    )
    
    args = parser.parse_args()

    return args

def get_data_frame(experiment_list, sensor_list, variable_list,
                   start_date='1978-10-01 00:00:00',
                   stop_date='2026-09-30 23:59:59',
                   gsi_it=1,
                   pressure_bins=False):
    """Download the count, bias and rms metrics of the given experiments.

    The metric names {stat}_{variable}_{sensor_id}_GSIstage_{gsi_it}, with stat
    in count, bias and rms, are built for every sensor and variable and requested
    from score-db with gsistats_conv_timeseries.get_data_frame().

    Parameters:
        experiment_list: experiment names.
        sensor_list: observation type codes (e.g. 120, or 'all').
        variable_list: fit variables (e.g. 'fit_psfc_data').
        start_date, stop_date: time_valid range ('%Y-%m-%d %H:%M:%S').
        gsi_it: GSI stage in the metric names (1: Ob - Bg, 2: Ob - Anal);
            converted to int.
        pressure_bins: request the array (pressure-binned) metrics instead of
            the scalar metrics.

    Returns:
        pandas DataFrame of the de-duplicated metric records.
    """
        
    gsi_it = int(gsi_it)
    
    metric_list = list()
    for sensor_id in sensor_list:
        for variable in variable_list:
            metric_list.append(f'count_{variable}_{sensor_id}_GSIstage_{gsi_it}')
            metric_list.append(f'bias_{variable}_{sensor_id}_GSIstage_{gsi_it}')
            metric_list.append(f'rms_{variable}_{sensor_id}_GSIstage_{gsi_it}')
        
    return gsistats_conv_timeseries.get_data_frame(
                                                experiment_list,
                                                metric_list,
                                                start_date=start_date,
                                                stop_date=stop_date,
                                                array=pressure_bins)

def lag1_autocorrelation(timeseries):
    """Return the lag-1 autocorrelation of a linearly detrended series.

    The series is detrended with scipy.signal.detrend, then the Pearson
    correlation between x[:-1] and x[1:] (each centered on its own mean) is
    computed along axis 0, giving one value per column for 2-D input. scipy
    raises ValueError if the input contains NaN or inf.
    """
    detrended_timeseries = detrend(timeseries)
    
    timeseries_deviation_minus = detrended_timeseries[:-1] - np.mean(detrended_timeseries[:-1], axis=0)
    timeseries_deviation_plus = detrended_timeseries[1:] - np.mean(detrended_timeseries[1:], axis=0)
    
    return (np.sum((timeseries_deviation_minus) * (timeseries_deviation_plus), axis=0)
        ) / (np.sqrt(np.sum(timeseries_deviation_minus**2, axis=0)) * np.sqrt(np.sum(timeseries_deviation_plus**2, axis=0)))
        
def variance_time_avg(stdev, n, row1=0.):
    """Return the variance of a time mean and the effective sample size.

    Lag-1 autocorrelation adjustment: with f = (1 + row1) / (1 - row1),
    variance = stdev**2 / n * f and n_eff = n / f.

    Parameters:
        stdev: sample standard deviation of the series.
        n: number of samples.
        row1: lag-1 autocorrelation coefficient (default 0., no adjustment).

    Returns:
        (variance, n_eff)
    """
    variance_inflation_factor = (1. + row1) / (1. - row1)
    variance = (stdev**2 / n) * variance_inflation_factor
    
    n_eff = n * variance_inflation_factor**-1
    
    return(variance, n_eff)
    
def get_tstat(difference_timeseries, null=0.):
    """Return the t statistic and two-sided p-value of the mean of a difference series.

    One-sample t-test of the mean along axis 0 against null, with the variance
    and the degrees of freedom adjusted for lag-1 autocorrelation:
    r1 = lag1_autocorrelation(difference_timeseries),
    (variance, n_eff) = variance_time_avg(std (ddof=1), count, r1),
    tstat = (mean - null) / sqrt(variance) and
    p_value = 2 * scipy.stats.t.sf(|tstat|, df=n_eff - 1),
    where std, count and mean are the pandas reductions along axis 0.

    Parameters:
        difference_timeseries: pandas Series or DataFrame with time along the
            rows (in this module: seasonal means of experiment differences).
        null: mean under the null hypothesis (default 0.).

    Returns:
        (tstat, p_value), or (None, None) with a warning if a ValueError is
        raised (e.g. by lag1_autocorrelation when the series contains NaN or inf).
    """
    
    try:
        variance, n_eff = variance_time_avg(
                              difference_timeseries.std(axis=0, ddof=1),
                              difference_timeseries.count(axis=0),
                              row1=lag1_autocorrelation(difference_timeseries))
    
        tstat = (difference_timeseries.mean(axis=0) - null) / np.sqrt(variance)
        p_value = 2. * scipy_stats.t.sf(abs(tstat), df=n_eff - 1.0)
    except ValueError:
        warnings.warn(f'lag1_autocorrelation({difference_timeseries}) cannot be computed, possibly due to the existance of infs or NaNs')
        tstat=None
        p_value=None
    
    return(tstat, p_value)

def running_mean_colors_text(days, cycle_hours, min_periods):
    """Caption sentence for the running means shown in color (time-pressure figures).

    The counterpart of figure_style.running_mean_text, which describes lines.
    """
    cycles = round(days * HOURS_PER_DAY / cycle_hours)
    need = "all" if min_periods >= cycles else f"at least {min_periods} of the"
    return (f"Colors are centered {days:g}-day running means of the {cycle_hours:g}-hourly "
            f"values in each pressure layer, drawn where {need} {cycles} cycles of the window "
            "have data.")

def download_time(when):
    """The download time shown in titles and captions, e.g. 'Mon Dec 14 18:49 2026'."""
    return f"{when:%a %b} {when.day} {when:%H:%M %Y}"

class GSIConvFit2ObsFig(object):
    """Build fit-to-obs figures of GSI conventional observations for several experiments.

    Holds the configuration from config() and a data frame of count, bias and rms
    metrics. build_timeseries() turns the metrics into time series for every
    experiment and makes the figures: line plots, or time-pressure and seasonal
    figures when pressure_bins is True.
    """
    def __init__(self, data_frame=None, input_data_frame=False,
                 gsi_it=1, pressure_bins=False):
        """Load the configuration and the metrics data frame.

        config() is called, so the command line is parsed; experiment_list,
        sensor_list and variable_list are taken from its config_dict.

        Parameters:
            data_frame: metrics data frame (from get_data_frame()), used when
                input_data_frame is True.
            input_data_frame: if False, the metrics are downloaded with
                get_data_frame() instead.
            gsi_it: GSI stage (1: Ob - Bg, >= 2: Ob - Anal); converted to int.
            pressure_bins: use the pressure-binned (array) metrics; stored as
                self.array.
        """
        self.gsi_it = int(gsi_it)
        self.array = pressure_bins
        self.config_dict, self.friendly_names_dict = config()
        self.experiment_list = self.config_dict['experiment_list']
        self.sensor_list = self.config_dict['sensor_list']
        self.variable_list = self.config_dict['variable_list']
                
        if input_data_frame:
            self.data_frame = data_frame
        else:
            self.data_frame = get_data_frame(self.experiment_list,
                                             self.config_dict['start_date'],
                                             self.config_dict['stop_date'],
                                             gsi_it=self.gsi_it,
                                             pressure_bins=self.array)
    
    def config_figure_params(self, days_to_smooth=1.):
        """Set the plot style, theme colors, smoothing window and time grid.

        Requires self.dark_theme and self.da_cycle (hours), set by
        build_timeseries(). The style is applied with figure_style.use_style
        (with its dark theme if self.dark_theme). In dark theme the GDAS line
        and '#003087' lines become white and 'black' lines become '#CFB87C';
        otherwise '#CFB87C' lines become
        black (config_dict['experiment_plot_dict'] is changed in place).
        self.window_size is days_to_smooth days (stored as self.days_to_smooth)
        and self.min_periods is the number
        of DA cycles in that window, rounded. self.time_domain spans start_date to
        stop_date every da_cycle hours: a NaN Series, or, when self.array is True,
        an empty DataFrame with that index plus self.time_domain_bnds, the cell
        edges half a cycle before and after each grid time.
        """
        figure_style.use_style(dark=self.dark_theme)
        
        if self.dark_theme:
            self.default_plot_color = '#CFB87C'
            self.fill_color = '#565A5C'
            if 'GDAS' in self.config_dict['experiment_plot_dict'].keys():
                self.config_dict['experiment_plot_dict']['GDAS']['color'] = 'white'

            for expt_name in self.config_dict['experiment_plot_dict'].keys():
                if self.config_dict['experiment_plot_dict'][expt_name]['color'] == 'black':
                    self.config_dict['experiment_plot_dict'][expt_name]['color'] = self.default_plot_color
                elif self.config_dict['experiment_plot_dict'][expt_name]['color'] == '#003087':
                    self.config_dict['experiment_plot_dict'][expt_name]['color'] = 'white'
        else:
            self.default_plot_color = 'black'
            self.fill_color = '#A2A4A3'
            for expt_name in self.config_dict['experiment_plot_dict'].keys():
                if self.config_dict['experiment_plot_dict'][expt_name]['color'] == '#CFB87C':
                    self.config_dict['experiment_plot_dict'][expt_name]['color'] = self.default_plot_color
        self.days_to_smooth = days_to_smooth
        
        self.window_size = pd.Timedelta(hours=HOURS_PER_DAY * days_to_smooth)
        self.min_periods = int(
            np.around(days_to_smooth * (HOURS_PER_DAY / self.da_cycle))
        )        
        
        if self.array:
            self.time_domain = pd.DataFrame(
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
            
            self.time_domain_bnds = pd.DataFrame(
                    index = pd.date_range(
                        start = datetime.strptime(
                            self.config_dict['start_date'], '%Y-%m-%d %H:%M:%S'
                        ) - pd.Timedelta(hours = self.da_cycle/2.),
                        end = datetime.strptime(
                            self.config_dict['stop_date'], '%Y-%m-%d %H:%M:%S'
                        ) + pd.Timedelta(hours = self.da_cycle/2.),
                        freq = pd.Timedelta(hours = self.da_cycle)
                    )
                )
        else:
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
    
    def build_timeseries(self, interactive_figure=False, ncols=3, #ncols is number of metrics (e.g., bias, rmse, nobs)
                         da_cycle = 6., # hours
                         days_to_smooth = 1., # days
                         dark_theme=False):
        """Build the time series of every experiment and make the figures.

        For each variable in self.variable_list, the rows of self.data_frame whose
        metric name contains the variable are grouped by metric_instrument_name.
        For each instrument, a gsistats_conv_timeseries.GSIConvTimeSeries is built
        per experiment and metric (metrics raising KeyError are dropped with a
        warning) and drawn with plot_data() and config_fig(). The output directory
        config_dict['output_path'] is created if missing.

        Without pressure bins, each variable gets one figure with a row per
        instrument and bias, RMS and count columns. With pressure bins, each
        instrument of each variable gets a time-pressure figure with
        n*(n+1)//2 panel rows per metric for n experiments, and then a seasonal
        figure (4 seasons x the metrics). Figures are drawn at the AMS full-page
        width (figure_style.subplots), ROW_HEIGHT, PRESSURE_ROW_HEIGHT or
        SEASON_ROW_HEIGHT inches per panel row plus the title height.
        finalize_fig() shows or saves each figure.

        Parameters:
            interactive_figure: show the figures instead of saving them.
            ncols: number of metrics shown (bias, RMS, count).
            da_cycle: DA cycle length in hours (spacing of the time grid).
            days_to_smooth: length in days of the centered rolling-mean window.
            dark_theme: use the dark-theme colors and grid lines.
        """
        if self.array:
            metric_name_key = 'metric_name'
        else:
            metric_name_key = 'name'
        
        self.interactive_figure = interactive_figure
        self.dark_theme = dark_theme
        self.da_cycle = da_cycle
        self.config_figure_params(days_to_smooth=days_to_smooth)
            
        output_dir = self.config_dict['output_path']
        
        if self.array:
            self.locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
        else:  # three panels side by side
            self.locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        self.formatter = mdates.ConciseDateFormatter(self.locator)
        self.month_locator = mdates.MonthLocator(interval=3)
        
        # Check if the directory exists, and create it if it doesn't
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        
        if self.array:
            axes_row = 0
            iterator = (len(self.experiment_list) * (len(self.experiment_list)  + 1)) // 2
            nrows = iterator * ncols
            nmetrics=ncols
            ncols = 1
        
        
        for variable in self.variable_list:
            local_data_frame = self.data_frame[self.data_frame[metric_name_key].str.contains(variable)]
            
            sensors_to_show = sorted(set(local_data_frame.metric_instrument_name))
            
            if len(sensors_to_show) > 0:
                axes_row = 0
                if not self.array:
                    nrows = len(sensors_to_show)
                    iterator = 1
                    # instantiate figure here for single level data (line plots)    
                    self.fig, self.axes = figure_style.subplots(
                        nrows, ncols, height=ROW_HEIGHT * nrows + TITLE_HEIGHT,
                        dark=self.dark_theme, sharex=True, sharey=False, squeeze=False)
                    self.plotted_experiments = []
                    self.observation_types = []
            
                for sensor in sensors_to_show:
                    
                    if self.array:
                        axes_row=0
                    
                    self.max_yerr=0.
                    if variable in self.variable_list and sensor is not None:
                        experiment_timeseries_datetime_init=None
                    
                        data_frame_to_show = local_data_frame[local_data_frame.metric_instrument_name==sensor]
                    
                        metric_list = set(data_frame_to_show[metric_name_key])
                        self.experiment_timeseries_dict = dict()
                        for experiment in self.experiment_list:
                            self.experiment_timeseries_dict[experiment] = dict()
                            for metric in metric_list:
                                try:
                                    self.experiment_timeseries_dict[
                                        experiment][metric] = gsistats_conv_timeseries.GSIConvTimeSeries(
                                                        self.config_dict['start_date'],
                                                        self.config_dict['stop_date'],
                                                        data_frame=data_frame_to_show,
                                                        input_data_frame=True,
                                                        experiment_name=experiment,
                                                        metric_types=metric,
                                                        array=self.array)
                                                                                                        
                                    experiment_timeseries_datetime_init = self.experiment_timeseries_dict[
                                        experiment][metric].init_datetime
                            
                                    self.experiment_timeseries_dict[experiment][metric].build()
                                
                                except KeyError: # remove metric from dict if no records returned                
                                    self.experiment_timeseries_dict[experiment].pop(metric, None)
                                    warnings.warn(f'missing {sensor} {variable} records for '
                                                  f'{experiment} experiment: {metric}')
                        
                        if self.array:
                            self.seasonal_bias_xmax = 0
                            self.seasonal_rms_xmax = 0
                            self.seasonal_nobs_xmax = 0
                            # instantiate figure here for multi-level data (pcolormesh)
                            self.fig, self.axes = figure_style.subplots(
                                nrows, ncols,
                                height=PRESSURE_ROW_HEIGHT * nrows + PRESSURE_TITLE_HEIGHT,
                                dark=self.dark_theme, sharex=True, sharey=True, squeeze=False)
                            self.plotted_experiments = []
                        
                        self.plot_data(axes_row, variable, sensor, metric_unit=data_frame_to_show.metric_unit.values[0],
                                       iterator=iterator)
                        
                        self.config_fig(ncols, axes_row, sensor, data_frame_to_show, iterator=iterator)
        
                        if self.array:
                            self.finalize_fig(variable, sensor, data_frame_to_show,
                                          experiment_timeseries_datetime_init=experiment_timeseries_datetime_init,
                                          output_dir=output_dir)
                                          
                            self.fig, self.axes = figure_style.subplots(
                                4, nmetrics, height=SEASON_ROW_HEIGHT * 4 + SEASON_TITLE_HEIGHT,
                                dark=self.dark_theme, sharex=False, sharey=True, squeeze=False)
                            self.plotted_experiments = []
                            self.season_sample_sizes = dict()
                            self.untested_seasons = set()
                            self.plot_data(axes_row, variable, sensor, metric_unit=data_frame_to_show.metric_unit.values[0],
                                           do_seasons=True)
                                           
                            self.finalize_fig(variable, sensor, data_frame_to_show,
                                          experiment_timeseries_datetime_init=experiment_timeseries_datetime_init,
                                          output_dir=output_dir,
                                          do_seasons=True)
                        
                        axes_row += (1 * iterator)
                                          
                if not self.array:
                    self.finalize_fig(variable, sensor, data_frame_to_show,
                                      experiment_timeseries_datetime_init=experiment_timeseries_datetime_init,
                                      output_dir=output_dir)
                
    def finalize_fig(self, variable, sensor, data_frame_to_show, experiment_timeseries_datetime_init=False, output_dir=None,
                     do_seasons=False):
        """Add the figure title and panel labels, then show or save the current figure and close it.

        The title, wrapped to the figure width, gives the departure type (Ob - Bg
        for GSI stage 1, Ob - Anal for stage >= 2), the metric long name, the
        download time (download_time() of experiment_timeseries_datetime_init)
        and, for pressure-bin figures, the instrument and observation platform
        and the configured window and the data actually plotted (coverage()).
        Line figures get one legend of all experiments below the panels. The
        visible panels are labeled (a), (b), ... in
        reading order. If self.interactive_figure is True, plt.show() is
        called; otherwise figure_style.save_figure checks the figure and saves it
        at 600 ppi as
        output_dir/gdas_gsi_conv_asm_{variable}_omb.png (_oma.png for stage >= 2),
        prefixed with 'type_{self.sensor_id}_' for pressure-bin figures and then
        with 'seasonal_' for seasonal figures, with a PDF and the caption (.txt,
        describe()) beside it.

        Parameters:
            variable: fit variable (file name).
            sensor: instrument name (pressure-bin title).
            data_frame_to_show: metrics of that instrument (title text).
            experiment_timeseries_datetime_init: datetime shown in the title, or a
                false value to leave it out.
            output_dir: directory of the figure files.
            do_seasons: True for the seasonal figure (adds the significance-test
                note to the title and the 'seasonal_' prefix).
        """
        if self.gsi_it == 1:
            difference_str = "Ob - Bg"
        elif self.gsi_it >= 2:
            difference_str = "Ob - Anal"

        downloaded = None
        if experiment_timeseries_datetime_init:
            downloaded = download_time(experiment_timeseries_datetime_init)
        long_name = data_frame_to_show.metric_long_name.values[0]

        if self.array:
            title_lines = [
                f"GSI conventional data anal fit to assimilated obs ({difference_str})"
                f"{f'; metrics downloaded {downloaded}' if downloaded else ''}",
                f"{long_name}: {sensor}, {data_frame_to_show.metric_obs_platform.values[0]}",
                self.coverage(sensor)]
            if do_seasons:
                title_lines.append(f"Stippling indicates $p$ < {P_TEST_LEVEL:.1g} (paired $t$-test; linear detrending; lag-1 autocorrelation adjustment)")
        else:
            title_lines = [f"GSI conventional data anal fit to assimilated obs ({difference_str}): "
                           f"{long_name}"]
            if downloaded:
                title_lines.append(f"metrics downloaded {downloaded}")
            # one legend for all rows, below the panels (constrained layout cannot stack a
            # legend above the panels under the figure title)
            handles = dict()
            for ax in self.axes.flat:
                for line in ax.get_lines():
                    handles.setdefault(line.get_label(), line)
            labels = [self.friendly_names_dict[e] for e in self.plotted_experiments
                      if self.friendly_names_dict[e] in handles]
            if labels:
                self.fig.legend([handles[label] for label in labels], labels,
                                loc='outside lower center', ncols=min(len(labels), LEGEND_COLUMNS))
            
        self.fig.suptitle(figure_style.wrap('\n'.join(title_lines), self.fig.get_size_inches()[0]))
        figure_style.label_panels([ax for ax in self.axes.flat if ax.get_visible()], inside=True)
        
        if self.interactive_figure:
            plt.show()
        else:
            if self.gsi_it ==1:
                fig_title=f'gdas_gsi_conv_asm_{variable}_omb.png'
            elif self.gsi_it >=2:
                fig_title=f'gdas_gsi_conv_asm_{variable}_oma.png'
            if self.array:
                str_sensor = str(self.sensor_id)
                fig_title = f'type_{str_sensor}_' + fig_title
            if do_seasons:
                fig_title = 'seasonal_' + fig_title
            figure_style.save_figure(self.fig, os.path.join(output_dir, fig_title),
                                     self.describe(sensor, data_frame_to_show, downloaded,
                                                   do_seasons=do_seasons),
                                     allow_title=True, statistics=True)
        plt.close(self.fig)

    def data_cycles(self, sensor):
        """The common cycles of the plotted series: sorted times, within the configured
        window, at which every experiment in self.plotted_experiments has 'asm' records
        of each of its metrics of sensor (from the loaded time series; metrics without
        records are not plotted and are skipped)."""
        start = pd.Timestamp(self.config_dict['start_date'])
        stop = pd.Timestamp(self.config_dict['stop_date'])
        common = None
        for experiment in self.plotted_experiments:
            for metric, timeseries in self.experiment_timeseries_dict[experiment].items():
                times = timeseries.timestamp_dict[metric].get(sensor, {}).get('asm', [])
                if len(times) > 0:
                    times = {pd.Timestamp(t) for t in times}
                    common = times if common is None else common & times
        return sorted(t for t in common or () if start <= t <= stop)

    def coverage(self, sensor):
        """Title line of the pressure-bin figures: the configured window and the first
        and last common cycle of the plotted series (data_cycles())."""
        window = (f"window {self.config_dict['start_date'][:10]} to "
                  f"{self.config_dict['stop_date'][:10]}")
        cycles = self.data_cycles(sensor)
        if not cycles:
            return f"{window}; no data common to the experiments"
        return f"{window}; data {cycles[0]:%Y-%m-%d %H} UTC to {cycles[-1]:%Y-%m-%d %H} UTC"

    def describe(self, sensor, data_frame_to_show, downloaded=None, do_seasons=False):
        """Caption (figure_style.Caption) of the current figure.

        Summary: the GSI fit (O-B for GSI stage 1, O-A for stage >= 2), the metric
        long name, the observation types and the configured window; details: the
        panels (with the difference first experiment minus second experiment of the
        pressure-bin figures); statistics: the running means, or, for seasonal
        figures, the seasonal means, their spread and the significance test of
        plot_seasons(); data: the experiments shown, for pressure-bin figures the
        number, first and last of their common cycles (data_cycles()), and the
        download time from score-db.

        Parameters:
            sensor: instrument name.
            data_frame_to_show: metrics of that instrument (long name and
                observation platform).
            downloaded: download time shown in the title, or None.
            do_seasons: describe the seasonal figure.
        """
        state, short = ('analysis', 'O-A') if self.gsi_it >= 2 else ('background', 'O-B')
        start, stop = self.config_dict['start_date'][:10], self.config_dict['stop_date'][:10]
        long_name = data_frame_to_show.metric_long_name.values[0]
        platform = data_frame_to_show.metric_obs_platform.values[0]
        fit = (f"GSI {state} fit to assimilated conventional observations (observation minus "
               f"{state}, {short}), {long_name}")
        shown = ', '.join(self.friendly_names_dict.get(e, e) for e in self.plotted_experiments)
        source = (f"Metrics from score-db{f', downloaded {downloaded}' if downloaded else ''}.")

        if not self.array:
            return figure_style.Caption(
                summary=(f"{fit}, window {start} to {stop}: bias (mean {short}; left), RMS of "
                         f"{short} (center) and number of observations assimilated (right) of "
                         "each experiment, one row per observation type: "
                         f"{', '.join(self.observation_types)}."),
                details=("The experiments are overlaid in each panel, in the colors and line "
                         "widths of the legend below the panels; a horizontal line marks zero bias. "
                         "All lines are statistics of assimilated (used) observations; the figure "
                         "shows no unused observations."),
                statistics=(f"{figure_style.running_mean_text(self.days_to_smooth, self.da_cycle, self.min_periods)} "
                            "No significance tests."),
                data=f"Experiments: {shown or 'none'}. {source}")

        names = [self.friendly_names_dict.get(e, e) for e in self.experiment_list]
        difference = f"{names[0]} minus {names[1]}" if len(names) > 1 else None
        observations = (f"all observation types ({sensor}, {platform})"
                        if str(self.sensor_id) == 'all' else
                        f"observation type {self.sensor_id} ({sensor}, {platform})")
        cycles = self.data_cycles(sensor)
        if cycles:
            coverage = (f"The experiments shown have assimilated-observation records at "
                        f"{len(cycles)} common cycles, from {cycles[0]:%Y-%m-%d %H} UTC to "
                        f"{cycles[-1]:%Y-%m-%d %H} UTC, in the window {start} to {stop}.")
        else:
            coverage = ("The experiments shown have no assimilated-observation records at "
                        f"common cycles in the window {start} to {stop}.")
        data = f"Experiments: {shown or 'none'}. {coverage} {source}"
        if do_seasons:
            sizes = ', '.join(f"{self.season_sample_sizes[season]} {season}"
                              for season in ('DJF', 'MAM', 'JJA', 'SON')
                              if season in self.season_sample_sizes
                              and season not in self.untested_seasons)
            test = ""
            if difference:
                test = (f" Stippling marks the pressure layers where a paired, two-sided t test of "
                        f"the seasonal-mean differences {difference} (bias and RMS) gives "
                        f"p < {P_TEST_LEVEL:g} ({100 * (1 - P_TEST_LEVEL):g}% confidence); the "
                        "lag-1 autocorrelation r1 of the linearly detrended differences inflates "
                        "the variance of the mean difference, and reduces the effective sample "
                        "size, by the factor (1 + r1)/(1 - r1). Layers whose p value is undefined, "
                        "e.g. with too few seasonal means, are not stippled.")
                if sizes:
                    test += f" The tests use {sizes} seasonal means."
                if self.untested_seasons:
                    untested = ', '.join(s for s in ('JJA', 'MAM', 'DJF', 'SON')
                                         if s in self.untested_seasons)
                    test += (f" Blue cross-hatching marks seasons ({untested}) where the test "
                             "could not be computed (missing or infinite values).")
            experiments = (f"{', '.join(names[:-1])} and {names[-1]}" if len(names) > 1
                           else names[0])
            return figure_style.Caption(
                summary=(f"{fit}, {observations}, window {start} to {stop}: seasonal profiles "
                         f"of the number of observations assimilated (left), the RMS of {short} "
                         f"(center) and the bias (mean {short}; right) of {experiments}, for "
                         "JJA, MAM, DJF and SON (rows, top to bottom)."),
                details=("Lines, with thick bars spanning each pressure layer, are each "
                         "experiment's mean over the years of its seasonal means, in the color and "
                         "line style of the legend (all statistics are of assimilated, used "
                         "observations); shading spans "
                         "plus or minus two standard deviations of the seasonal means across "
                         "years; thin vertical lines are the values of each cycle of the season. "
                         "The horizontal axes end at the color limits of the time-pressure "
                         "figure."),
                statistics=("Seasonal means average December-February (DJF), March-May (MAM), "
                            "June-August (JJA) and September-November (SON) of each year, "
                            "including partial seasons at the ends of the window; means and "
                            f"standard deviations are across years.{test}"),
                data=data)

        rows = len(self.axes)
        letters = figure_style.panel_letters(rows)
        group = rows // 3
        panels = (f"{names[0]}, {names[1]} and the difference {difference}" if difference
                  else names[0])
        blocks = '; '.join(
            f"{statistic} ({letters[i * group]})" if group == 1 else
            f"{statistic} ({letters[i * group]})-({letters[(i + 1) * group - 1]})"
            for i, statistic in enumerate(('number of observations assimilated',
                                           f'RMS of {short}', f'bias (mean {short})')))
        return figure_style.Caption(
            summary=(f"{fit}, {observations}, window {start} to {stop}: time-pressure sections "
                     f"of the number of observations assimilated, the RMS of {short} and the "
                     "bias in each pressure layer."),
            details=(f"Panels, top to bottom: {blocks}; in each group, {panels}, as labeled "
                     f"above each panel. The experiment panels of each statistic share the "
                     f"color limits of {names[0]}. Color limits are the configured limits of the "
                     "variable or else the 97.725th (bias, RMS) or 90th (counts) percentile of "
                     "the absolute smoothed values; arrows on the colorbars mark values beyond "
                     "them."),
            statistics=(f"{running_mean_colors_text(self.days_to_smooth, self.da_cycle, self.min_periods)} "
                        "Differences are taken cycle by cycle before the running mean. No "
                        "significance tests."),
            data=data)
    
    def config_fig(self, ncols, axes_row, sensor, data_frame_to_show, iterator=None, nmetrics=3):
        """Set the titles, labels, ticks and axis scales of one instrument's panels.

        With pressure bins, the nmetrics * iterator panel rows from axes_row get
        date ticks (labels on top of the first row and at the bottom of every later
        row whose index is a multiple of 8) and an inverted log pressure axis
        labeled 'atm p (hPa)' (1100-350 hPa if the unit is 'percent of
        qsaturation guess', otherwise 1100-75 hPa). Otherwise the bias, RMS and
        count panels of row axes_row get titles (instrument and observation
        platform, wrapped to the column width), y labels with the units
        (figure_style.units), date ticks and, on the bias panel, a zero line, and
        the row's instrument and platform are added to self.observation_types
        (for the caption).

        Parameters:
            ncols: number of panel columns (line-plot figures).
            axes_row: first panel row of the instrument.
            sensor: instrument name for the panel titles.
            data_frame_to_show: metrics of that instrument (long name, unit and
                observation platform).
            iterator: panel rows per metric (pressure-bin figures).
            nmetrics: number of metrics (pressure-bin figures).
        """
        # subplot titles
        if self.array:
    
            for i in range(nmetrics * iterator):
                if i==0:
                    labelbottom=False
                    labeltop=True
                elif i % 8 == 0:
                    labeltop=False
                    labelbottom=True
                else:
                    labeltop=False
                    labelbottom=False
                
                self.axes[axes_row + i, 0].tick_params(axis='x', which='both', top=True, bottom=True,
                                     labeltop=labeltop,labelbottom=labelbottom)
                if self.dark_theme:
                    self.axes[axes_row + i, 0].grid(True)
            
                # Set ticks on both left and right vertical axes
                self.axes[axes_row + i, 0].tick_params(axis='y', which='both', left=True, right=True)
            
                self.axes[axes_row + i, 0].xaxis.set_major_locator(self.locator)
                self.axes[axes_row + i, 0].xaxis.set_major_formatter(self.formatter)
                self.axes[axes_row + i, 0].xaxis.set_minor_locator(self.month_locator)
                
                self.axes[axes_row + i, 0].set_yscale('log')
                self.axes[axes_row +i, 0].invert_yaxis()
                if data_frame_to_show.metric_unit.values[0] == 'percent of qsaturation guess':
                    self.axes[axes_row +i, 0].set_ylim(1100, 350)
                    self.axes[axes_row +i, 0].set_yticks([400, 600, 1000])
                else:
                    self.axes[axes_row +i, 0].set_ylim(1100, 75)
                    self.axes[axes_row +i, 0].set_yticks([100, 200, 400, 600, 1000])
                    
                self.axes[axes_row+i, 0].get_yaxis().set_major_formatter(plt.ScalarFormatter())
                self.axes[axes_row + i, 0].set_ylabel('atm p (hPa)')
                
        else:
            platform = data_frame_to_show.metric_obs_platform.values[0]
            self.observation_types.append(f'{sensor} ({platform})')
            # subplot titles wrapped to the column width
            title = figure_style.wrap(f'{sensor}, {platform}',
                                      self.fig.get_size_inches()[0] / ncols)
            self.axes[axes_row, 0].set_title(title)
            self.axes[axes_row, 1].set_title(title)
            self.axes[axes_row, 2].set_title(title)
    

            self.axes[axes_row, 0].tick_params(axis='x', which='both', top=True, bottom=True,
                                     labelbottom=True)
            self.axes[axes_row, 1].tick_params(axis='x', which='both', top=True, bottom=True,
                                     labelbottom=True)
            self.axes[axes_row, 2].tick_params(axis='x', which='both', top=True, bottom=True,
                                     labelbottom=True)
            for col_idx in range(ncols):
                if self.dark_theme:
                    self.axes[axes_row, col_idx].grid(True)
            
                # Set ticks on both left and right vertical axes
                self.axes[axes_row, col_idx].tick_params(axis='y', which='both', left=True, right=True)
            
                self.axes[axes_row, col_idx].xaxis.set_major_locator(self.locator)
                self.axes[axes_row, col_idx].xaxis.set_major_formatter(self.formatter)
                self.axes[axes_row, col_idx].xaxis.set_minor_locator(self.month_locator)
                
            # vertical axes labels (the metric long name is in the figure title)
            units = figure_style.units(data_frame_to_show.metric_unit.values[0])
            self.axes[axes_row, 0].set_ylabel(f'Bias ({units})')
            self.axes[axes_row, 1].set_ylabel(f'RMS ({units})')
            self.axes[axes_row, 2].set_ylabel('Obs assimilated')

            if self.dark_theme:
                self.axes[axes_row, 0].axhline(color='#A2A4A3', lw=0.5)
            else:
                self.axes[axes_row, 0].axhline(color='black', lw=0.5)
    
    def plot_seasons(self, timeseries_df, plevs_bnds, axes_col, experiment, metric_unit=None,
                     seasonal_mean_diffs=None, xmin=None, xmax=None):
        """Plot seasonal mean profiles of one metric of one experiment in one column.

        timeseries_df (time x pressure layer) is averaged with resample('QS-DEC'),
        giving one DJF, MAM, JJA and SON mean per year. In rows 0-3 (JJA, MAM, DJF,
        SON) of column axes_col, the mean of these seasonal means is drawn at the
        layer midpoints (in the experiment's color and 'ls2' line style, 1 pt,
        with 3-pt bars spanning each layer) with a band of +/- 2 standard
        deviations (ddof=1) across years, and every value of the season is drawn
        as a vertical segment spanning its layer ('color2', alpha 0.5). If
        seasonal_mean_diffs is given, layers where get_tstat() gives
        p < P_TEST_LEVEL are stippled from xmin to xmax in default_plot_color;
        if the p-value is None, all layers are hatched instead (blue 'x*'), and
        the season is added to self.untested_seasons. The number of seasonal
        means of the differences with data is kept in
        self.season_sample_sizes[season] (both are used by describe()). The last
        column of timeseries_df is not plotted.

        Parameters:
            timeseries_df: DataFrame indexed by time with one column per layer.
            plevs_bnds: pressure layer bounds (hPa), one per column of
                timeseries_df.
            axes_col: panel column.
            experiment: experiment name (colors, styles and legend label).
            metric_unit: '%' selects the 1100-350 hPa axis, otherwise 1100-75 hPa.
            seasonal_mean_diffs: 'QS-DEC' means of the experiment differences for
                the significance test, or None.
            xmin, xmax: horizontal extent of the stippling.
        """
        
        dplevs = np.diff(plevs_bnds)
        plevs = plevs_bnds[:-1] + dplevs/2.
        
        seasons = timeseries_df.resample('QS-DEC').mean()
        
        season_6hr_dict = {
            'DJF' : timeseries_df[timeseries_df.index.month.isin([12,1,2])],
            'MAM' : timeseries_df[timeseries_df.index.month.isin([3,4,5])],
            'JJA' : timeseries_df[timeseries_df.index.month.isin([6,7,8])],
            'SON' : timeseries_df[timeseries_df.index.month.isin([9,10,11])],
        }
        
        season_dict = {
            'DJF' : seasons[seasons.index.month == 12],
            'MAM' : seasons[seasons.index.month == 3],
            'JJA' : seasons[seasons.index.month == 6],
            'SON' : seasons[seasons.index.month == 9],
        }
        season_row_map = {
            'JJA' : 0,
            'MAM' : 1,
            'DJF' : 2,
            'SON' : 3,
        }
        
        if seasonal_mean_diffs is not None:
            seasonal_mean_diffs_dict = {
                'DJF' : seasonal_mean_diffs[seasonal_mean_diffs.index.month == 12],
                'MAM' : seasonal_mean_diffs[seasonal_mean_diffs.index.month == 3],
                'JJA' : seasonal_mean_diffs[seasonal_mean_diffs.index.month == 6],
                'SON' : seasonal_mean_diffs[seasonal_mean_diffs.index.month == 9],
            }
        
        for season, data in season_dict.items():
            mean = data.mean(axis=0)
            std = data.std(axis=0, ddof=1)
            if seasonal_mean_diffs is not None:
                tstat, p_value = get_tstat(seasonal_mean_diffs_dict[season])
                self.season_sample_sizes[season] = max(
                    len(seasonal_mean_diffs_dict[season].dropna(how='all')),
                    self.season_sample_sizes.get(season, 0))
                
                if p_value is None:
                    # markup figure if bad values
                    plevs_bnds_sig = plevs_bnds[:-1]
                    dplevs_sig = dplevs
                    sig_edgecolor = '#096FAE'
                    sig_hatch = 'x*'
                    self.untested_seasons.add(season)
                    
                else:
                    # markup figure with stippling for significant differences
                    sig = p_value < P_TEST_LEVEL
                    
                    plevs_bnds_sig = plevs_bnds[:-1][sig[:-1]]
                    dplevs_sig = dplevs[sig[:-1]]
                    sig_edgecolor = self.default_plot_color
                    sig_hatch = '...'
                                
                # the hatch takes sig_edgecolor: edgecolor in matplotlib < 3.10, hatch.color after
                with plt.rc_context({'hatch.color': sig_edgecolor}):
                    self.axes[season_row_map[season], axes_col].barh(
                        plevs_bnds_sig,
                        align='edge',
                        width=xmax - xmin,
                        height=dplevs_sig,
                        left=xmin,
                        edgecolor=sig_edgecolor,
                        facecolor='none',
                        lw=0.,
                        hatch=sig_hatch,
                        zorder=5,
                    )
                            
            self.axes[season_row_map[season], axes_col].fill_betweenx(
                plevs,
                mean[:-1] + 2.*std[:-1],
                x2=mean[:-1] - 2.*std[:-1],
                color=self.config_dict['experiment_plot_dict']
                    [experiment]['color'],
                alpha=0.25,
                zorder=2 + self.config_dict['experiment_plot_dict']
                    [experiment]['zorder'],
                lw=0,
                edgecolor='none',
            )
            
            self.axes[season_row_map[season], axes_col].errorbar(
                mean[:-1],
                plevs,
                yerr=-dplevs/2.,
                fmt=self.config_dict['experiment_plot_dict']
                    [experiment]['ls2'],
                color=self.config_dict['experiment_plot_dict']
                    [experiment]['color'],
                lw=1.,
                elinewidth=3.,
                alpha=1,
                label=self.friendly_names_dict[experiment],
                zorder=6 + self.config_dict['experiment_plot_dict']
                    [experiment]['zorder']
            )
                        
            if axes_col == 0:
                self.axes[season_row_map[season], 0].set_ylabel(f'{season}\natm p (hPa)')
                self.axes[season_row_map[season], -1].tick_params(
                    axis='y', which='both', left=True, right=True, labelright=True)
                if season_row_map[season] == 0:
                    self.axes[0, 0].legend(loc='best')
                    
            if self.dark_theme:
                self.axes[season_row_map[season], axes_col].grid(True)
                
            self.axes[season_row_map[season], axes_col].tick_params(
                axis='x', which='both', top=True, bottom=True, labelbottom=True)
            self.axes[season_row_map[season], axes_col].tick_params(
                axis='y', which='both', left=True, right=True)
                        
            self.axes[season_row_map[season], axes_col].vlines(
                season_6hr_dict[season].values[:,:-1],
                np.broadcast_to(plevs + dplevs/2., season_6hr_dict[season].values[:,:-1].shape),
                np.broadcast_to(plevs - dplevs/2., season_6hr_dict[season].values[:,:-1].shape),
                colors=self.config_dict['experiment_plot_dict']
                        [experiment]['color2'],
                alpha=0.5,
                zorder=self.config_dict['experiment_plot_dict']
                    [experiment]['zorder']
            )
            
            self.axes[season_row_map[season], axes_col].set_yscale('log')
            self.axes[season_row_map[season], axes_col].invert_yaxis()
            if metric_unit=='%':
                self.axes[season_row_map[season], axes_col].set_ylim(1100,350)
                self.axes[season_row_map[season], axes_col].set_yticks([400, 600, 1000])
            else:
                self.axes[season_row_map[season], axes_col].set_ylim(1100,75)
                self.axes[season_row_map[season], axes_col].set_yticks([100, 200, 400, 600, 1000])
            self.axes[season_row_map[season], axes_col].get_yaxis().set_major_formatter(plt.ScalarFormatter())
    
    def plot_data(self, axes_row, variable, sensor, metric_unit=None,
                     alpha_foreground=0.9,
                     alpha_background=0.1,
                     iterator=None,
                     do_seasons=False):
        """Plot the bias, RMS and count time series of all experiments for one instrument.

        The 'asm' (assimilated) values in self.experiment_timeseries_dict are
        combined with self.time_domain, so every DA-cycle time is present, and,
        unless do_seasons is True, smoothed with a centered rolling mean
        (self.window_size, self.min_periods).

        Line plots (no pressure bins): the raw (0.5 pt, alpha_background) and
        smoothed (4 * the experiment's 'lw', its 'ls' and 'color') series go in
        columns 0 (bias), 1 (RMS) and 2 (count) of row axes_row.
        Pressure bins: pcolormesh panels of the smoothed series in the panel
        blocks pos = 0 (count), 1 (RMS) and 2 (bias), one row per experiment; with
        the second experiment, a panel of the smoothed first-minus-second
        difference is added and the unsmoothed bias and RMS differences are kept
        in self.diffs_exp_bias and self.diffs_exp_rmsd (later experiments get no
        difference panel, only a warning). Bias and RMS color limits come from
        config_dict['color_limits'][variable] or else the 97.725th percentile of
        the absolute smoothed values; count limits use the 90th percentile. The
        first experiment sets the limits of the experiment panels and of the
        seasonal x axes. Biases and all differences use the diverging colormap
        figure_style.DIVERGING centered on zero, RMS and counts the sequential
        figure_style.SEQUENTIAL; colorbars (figure_style.colorbar) get arrows
        where values exceed the limits and are labeled with the quantity and
        unit, and a left-aligned panel title names the experiment or the
        difference ('<first> − <second>', true minus sign). Every experiment
        drawn is added to
        self.plotted_experiments. With do_seasons, plot_seasons() fills the count, RMS and
        bias columns of the seasonal figure (0, 1 and 2 when axes_row is 0),
        testing the stored bias and RMS differences.

        Parameters:
            axes_row: first panel row of the instrument.
            variable: fit variable (selects config_dict['color_limits']).
            sensor: instrument name.
            metric_unit: unit of the metrics, used in labels as formatted by
                figure_style.units ('percent of qsaturation guess' is shown as
                '%', 'm/s' as 'm s$^{-1}$').
            alpha_foreground: unused.
            alpha_background: opacity of the raw (unsmoothed) lines.
            iterator: panel rows per metric (pressure-bin figures).
            do_seasons: draw the seasonal figure instead of the time series.
        """
        
        exp_comp_dict = dict()
        var_limits = self.config_dict.get('color_limits', {}).get(variable, {})
        experiment_idx = 0
        metric_unit = figure_style.units(metric_unit)
        bias_cmap = figure_style.colormap(figure_style.DIVERGING)
        
        for experiment, timeseries_dict in self.experiment_timeseries_dict.items():
            exp_comp_dict[experiment_idx] = dict()
            metric_idx = 0
            for metric, timeseries_data in timeseries_dict.items():
                exp_comp_dict[experiment_idx][metric] = dict()
                if sensor in timeseries_data.timestamp_dict[metric].keys():
                    value_arr = timeseries_data.value_dict[metric][sensor]['asm']
                    timestamp_arr = timeseries_data.timestamp_dict[metric][sensor]['asm']
                    if len(timestamp_arr) > 0 and experiment not in self.plotted_experiments:
                        self.plotted_experiments.append(experiment)
                    if self.array:
                        plevs_bot_arr = np.array([float(p) for p in timeseries_data.pressure_levs_dict[metric][sensor]['asm']['plev_bot']])
                        plevs_top_arr = np.array([float(p) for p in timeseries_data.pressure_levs_dict[metric][sensor]['asm']['plev_top']])
                        plevs_bnds = np.concatenate([plevs_bot_arr[:-1], plevs_top_arr[-2:]])[:-1]
                
                if metric.split('_')[0] == 'bias' and sensor in timeseries_data.timestamp_dict[metric].keys() and len(timestamp_arr) > 0:
                    # mean error plot
                    if self.array:
                        pos = 2
                        bias_timeseries = pd.DataFrame(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr,
                        ).astype(float)
                    
                    else:
                        bias_timeseries = pd.Series(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr
                        ).astype(float)

                    bias_timeseries = bias_timeseries.combine_first(
                        self.time_domain
                    )
                    
                    if do_seasons:
                        seasonal_mean_diffs = self.diffs_exp_bias.resample('QS-DEC').mean()
                        self.plot_seasons(bias_timeseries, plevs_bnds, pos, experiment, metric_unit=metric_unit,
                                          seasonal_mean_diffs=seasonal_mean_diffs,
                                          xmin=-self.seasonal_bias_xmax,
                                          xmax=self.seasonal_bias_xmax)
                        self.axes[3, pos].set_xlabel(f'bias ({metric_unit})')
                        for season_idx in range(4):
                            if self.dark_theme:
                                self.axes[season_idx, pos].axvline(color='#A2A4A3', lw=0.5)
                            else:
                                self.axes[season_idx, pos].axvline(color='black', lw=0.75, zorder=3)
                                self.axes[season_idx, pos].set_xlim(left=-self.seasonal_bias_xmax, right=self.seasonal_bias_xmax)
                        
                    else:
                        mean_values_smooth = bias_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                        
                    if self.array and not do_seasons:
                        exp_comp_dict[experiment_idx][metric][sensor]={'expname':experiment,'values':bias_timeseries}
                        vmax = var_limits.get('bias')
                        if vmax is None:
                            vmax = np.nanquantile(np.abs(mean_values_smooth.values), 0.97725)
                        if vmax > self.seasonal_bias_xmax and experiment_idx == 0:
                            self.seasonal_bias_xmax = vmax
                        pcmesh = self.axes[axes_row + experiment_idx + pos*iterator, 0].pcolormesh(
                            self.time_domain_bnds.index,
                            plevs_bnds,
                            mean_values_smooth.values[:,:-1].T,
                            cmap=bias_cmap,
                            vmax = self.seasonal_bias_xmax,
                            vmin = -self.seasonal_bias_xmax,
                            shading='flat',
                            rasterized=True,
                            )
                        cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row + experiment_idx+ pos*iterator, 0], aspect=5, pad=0.02)
                        cbar.locator = mticker.MaxNLocator(nbins=5)
                        cbar.update_ticks()
                        cbar.set_label(f'bias ({metric_unit})')
                        self.axes[axes_row + experiment_idx + pos*iterator, 0].set_title(
                            self.friendly_names_dict[experiment], loc='left')
                        
                        if experiment_idx == 1:
                            diffs = exp_comp_dict[experiment_idx-1][metric][sensor]['values'] - exp_comp_dict[experiment_idx][metric][sensor]['values']
                            self.diffs_exp_bias = diffs
                            values_to_plot = diffs.rolling(
                                window=self.window_size,
                                min_periods=self.min_periods,
                                center=True
                            ).mean()
                            label_to_show = f'{self.friendly_names_dict[exp_comp_dict[experiment_idx-1][metric][sensor]["expname"]]} {MINUS} {self.friendly_names_dict[exp_comp_dict[experiment_idx][metric][sensor]["expname"]]}'
                            vmax = var_limits.get('bias_diff')
                            if vmax is None:
                                vmax = np.nanquantile(np.abs(values_to_plot.values), 0.97725)
                            pcmesh = self.axes[axes_row+ 1 + experiment_idx+ pos*iterator, 0].pcolormesh(
                                self.time_domain_bnds.index,
                                plevs_bnds,
                                values_to_plot.values[:,:-1].T,
                                cmap=bias_cmap,
                                vmax = vmax,
                                vmin = -vmax,
                                shading='flat',
                                rasterized=True,
                                )
                            
                            cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row+1 + experiment_idx+ pos*iterator, 0], aspect=5, pad=0.02)
                            cbar.locator = mticker.MaxNLocator(nbins=5)
                            cbar.update_ticks()
                            cbar.set_label(f'bias ({metric_unit})')
                            self.axes[axes_row + 1 + experiment_idx + pos*iterator, 0].set_title(
                                label_to_show, loc='left')
                        elif experiment_idx > 1:
                            warnings.warn("inter-experiment differences not supported for more than two experiments")
                    elif not do_seasons:
                    
                        self.axes[axes_row, 0].plot(
                            bias_timeseries.index,
                            bias_timeseries.values,
                            marker='none',
                            color=self.config_dict['experiment_plot_dict']
                                [experiment]['color'],
                            alpha=alpha_background,
                            lw=0.5,
                            ls='-',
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
                
                elif metric.split('_')[0] == 'rms' and sensor in timeseries_data.timestamp_dict[metric].keys() and len(timestamp_arr) > 0:
                    # RMS error plot
                    if self.array:
                        pos = 1
                        
                        rmse_timeseries = pd.DataFrame(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr
                        ).astype(float)
                    else:
                        rmse_timeseries = pd.Series(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr
                        ).astype(float)
                            
                    rmse_timeseries = rmse_timeseries.combine_first(
                            self.time_domain
                    )
                    
                    if do_seasons:
                        seasonal_mean_diffs = self.diffs_exp_rmsd.resample('QS-DEC').mean()
                        self.plot_seasons(rmse_timeseries, plevs_bnds, axes_row + pos, experiment, metric_unit=metric_unit,
                                          seasonal_mean_diffs=seasonal_mean_diffs,
                                          xmin=0.,
                                          xmax=self.seasonal_rms_xmax)
                        self.axes[3, pos].set_xlabel(f'RMSD ({metric_unit})')
                        for season_idx in range(4):
                            self.axes[season_idx, pos].set_xlim(left=0, right=self.seasonal_rms_xmax)
                            
                        
                    else:
                        rmse_values_smooth = rmse_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                    
                    if self.array and not do_seasons:
                        exp_comp_dict[experiment_idx][metric][sensor] = {'expname':experiment,'values':rmse_timeseries}
                        vmax = var_limits.get('rms')
                        if vmax is None:
                            vmax = np.nanquantile(np.abs(rmse_values_smooth.values), 0.97725)
                        if vmax > self.seasonal_rms_xmax and experiment_idx == 0:
                            self.seasonal_rms_xmax = vmax
                        pcmesh = self.axes[axes_row + experiment_idx + pos*iterator, 0].pcolormesh(
                            self.time_domain_bnds.index,
                            plevs_bnds,
                            rmse_values_smooth.values[:,:-1].T,
                            cmap=figure_style.colormap(figure_style.SEQUENTIAL),
                            vmax = self.seasonal_rms_xmax,
                            vmin = 0,
                            shading='flat',
                            rasterized=True,
                            )
                        
                        cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row + experiment_idx + pos*iterator, 0], aspect=5, pad=0.02)
                        cbar.locator = mticker.MaxNLocator(nbins=5)
                        cbar.update_ticks()
                        cbar.set_label(f'RMSD ({metric_unit})')
                        self.axes[axes_row + experiment_idx + pos*iterator, 0].set_title(
                            self.friendly_names_dict[experiment], loc='left')
                        
                        if experiment_idx == 1:
                            diffs = exp_comp_dict[experiment_idx-1][metric][sensor]['values'] - exp_comp_dict[experiment_idx][metric][sensor]['values']
                            self.diffs_exp_rmsd = diffs
                            values_to_plot = diffs.rolling(
                                window=self.window_size,
                                min_periods=self.min_periods,
                                center=True,
                            ).mean()
                            label_to_show = f'{self.friendly_names_dict[exp_comp_dict[experiment_idx-1][metric][sensor]["expname"]]} {MINUS} {self.friendly_names_dict[exp_comp_dict[experiment_idx][metric][sensor]["expname"]]}'
                            vmax = var_limits.get('rms_diff')
                            if vmax is None:
                                vmax = np.nanquantile(np.abs(values_to_plot.values), 0.97725)
                            pcmesh = self.axes[axes_row+ 1 + experiment_idx + pos*iterator, 0].pcolormesh(
                                self.time_domain_bnds.index,
                                plevs_bnds,
                                values_to_plot.values[:,:-1].T,
                                cmap=figure_style.colormap(figure_style.DIVERGING),
                                vmax = vmax,
                                vmin = -vmax,
                                shading='flat',
                                rasterized=True,
                                )
                            
                            cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row+1 + experiment_idx + pos*iterator, 0], aspect=5, pad=0.02)
                            cbar.locator = mticker.MaxNLocator(nbins=5)
                            cbar.update_ticks()
                            cbar.set_label(f'RMSD ({metric_unit})')
                            self.axes[axes_row + 1 + experiment_idx + pos*iterator, 0].set_title(
                                label_to_show, loc='left')
                        elif experiment_idx > 1:
                            warnings.warn("inter-experiment differences not supported for more than two experiments")
                        
                    elif not do_seasons:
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
                                        
                elif metric.split('_')[0] == 'count' and sensor in timeseries_data.timestamp_dict[metric].keys() and len(timestamp_arr) > 0:
                    if self.array:
                        pos = 0
                        
                        nobs_used_timeseries = pd.DataFrame(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr
                        ).astype(float)
                    else:
                        nobs_used_timeseries = pd.Series(
                            data=np.array(
                                value_arr
                            ),
                            index=timestamp_arr
                        ).astype(float)

                    nobs_used_timeseries = nobs_used_timeseries.combine_first(
                        self.time_domain
                    )
                    
                    if do_seasons:
                        self.plot_seasons(nobs_used_timeseries, plevs_bnds, axes_row + pos, experiment,metric_unit=metric_unit)
                        self.axes[3, pos].set_xlabel('n obs')
                        for season_idx in range(4):
                            self.axes[season_idx, pos].set_xlim(left=0, right=self.seasonal_nobs_xmax)
                        
                    else:
                        nobs_used_smooth = nobs_used_timeseries.rolling(
                            window=self.window_size,
                            min_periods=self.min_periods,
                            center=True,
                        ).mean()
                        
                    if self.array and not do_seasons:
                        exp_comp_dict[experiment_idx][metric][sensor] = {'expname':experiment,'values':nobs_used_timeseries}
                        vmax = np.nanquantile(np.abs(nobs_used_smooth.values), 0.9)
                        if vmax > self.seasonal_nobs_xmax and experiment_idx == 0:
                            self.seasonal_nobs_xmax = vmax
                        pcmesh = self.axes[axes_row + experiment_idx + pos*iterator, 0].pcolormesh(
                            self.time_domain_bnds.index,
                            plevs_bnds,
                            nobs_used_smooth.values[:,:-1].T,
                            cmap=figure_style.colormap(figure_style.SEQUENTIAL),
                            vmax = self.seasonal_nobs_xmax,
                            vmin = 0,
                            shading='flat',
                            rasterized=True,
                            )
                        
                        cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row + experiment_idx +pos*iterator, 0], aspect=5, pad=0.02)
                        cbar.locator = mticker.MaxNLocator(nbins=5)
                        cbar.update_ticks()
                        cbar.set_label('n obs')
                        self.axes[axes_row + experiment_idx + pos*iterator, 0].set_title(
                            self.friendly_names_dict[experiment], loc='left')
                        
                        if experiment_idx == 1:
                            diffs = exp_comp_dict[experiment_idx-1][metric][sensor]['values'] - exp_comp_dict[experiment_idx][metric][sensor]['values']
                            values_to_plot = diffs.rolling(
                                window=self.window_size,
                                min_periods=self.min_periods,
                                center=True,
                            ).mean()
                            label_to_show = f'{self.friendly_names_dict[exp_comp_dict[experiment_idx-1][metric][sensor]["expname"]]} {MINUS} {self.friendly_names_dict[exp_comp_dict[experiment_idx][metric][sensor]["expname"]]}'
                            vmax = np.nanquantile(np.abs(values_to_plot.values), 0.9)
                            pcmesh = self.axes[axes_row+ 1 + experiment_idx +pos*iterator, 0].pcolormesh(
                                self.time_domain_bnds.index,
                                plevs_bnds,
                                values_to_plot.values[:,:-1].T,
                                cmap=figure_style.colormap(figure_style.DIVERGING),
                                vmax = vmax,
                                vmin = -vmax,
                                shading='flat',
                                rasterized=True,
                                )
                            
                            # arrows mark the values beyond the 90th-percentile limits
                            cbar = figure_style.colorbar(pcmesh, ax=self.axes[axes_row+1 + experiment_idx +pos*iterator, 0], aspect=5, pad=0.02)
                            cbar.locator = mticker.MaxNLocator(nbins=5)
                            cbar.update_ticks()
                            cbar.set_label('n obs')
                            self.axes[axes_row + 1 + experiment_idx + pos*iterator, 0].set_title(
                                label_to_show, loc='left')
                        elif experiment_idx > 1:
                            warnings.warn("inter-experiment differences not supported for more than two experiments")
                        
                    elif not do_seasons:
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
                            zorder=3)
            
            experiment_idx += 1                

def prun(experiment_list=None, sensor_list=None, variable_list=None, start_date=None, stop_date=None,
         pressure_bins=False):    
    """Download the metrics and make the figures, splitting the work over MPI ranks.

    The command line is parsed with parse_arguments(), and arguments left as None
    take their values from config(). --sensor and --variable (when not 'all')
    replace sensor_list and variable_list, and --pressure_bins sets
    pressure_bins to True. Rank 0 downloads all metrics with get_data_frame()
    for the GSI stage given by --gsi_stage.

    With pressure bins, rank 0 splits the data by observation type (metric names
    containing str(sensor)), divides sensor_list into contiguous blocks, one per
    rank (the first len(sensor_list) % size ranks get one extra), keeps the first
    block and sends the others with comm.send; every rank then makes the figures
    of its sensors with one GSIConvFit2ObsFig per sensor. Without pressure bins,
    rank 0 makes all figures with a single GSIConvFit2ObsFig and the other ranks
    do nothing. --interactive,
    --days_to_smooth, --da_cycle and --dark_theme are passed to
    build_timeseries().

    Parameters:
        experiment_list: experiments to plot.
        sensor_list: observation type codes.
        variable_list: fit variables.
        start_date, stop_date: time range ('%Y-%m-%d %H:%M:%S').
        pressure_bins: use the pressure-binned (array) metrics and figures.
    """
    # Initialize MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    args = parse_arguments()
    gsi_stage = args.gsi_stage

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
    
    if args.variable != 'all':
        variable_list = [args.variable]
    
    if variable_list is None:
        variable_list = list()
        for var in global_config_dict['variable_list']:
            variable_list.append(var)
    
    if args.pressure_bins:
        pressure_bins=True
    if pressure_bins:
        metric_name_key = 'metric_name'
    else:
        metric_name_key = 'name'
            
    # Rank 0 prepares the data
    if rank == 0:
        global_data_frame = get_data_frame(
            experiment_list,
            sensor_list,
            variable_list,
            start_date=start_date,
            stop_date=stop_date,
            gsi_it=gsi_stage,
            pressure_bins=pressure_bins)

        # Split the data by variable (one part per variable)
        data_frame_parts_dict = dict()
        
        if pressure_bins:
            for sensor in sensor_list:
                data_frame_parts_dict[sensor] = global_data_frame[
                    global_data_frame[metric_name_key].str.contains(str(sensor))]

    else:
        data_frame_parts_dict = None

    if pressure_bins:
        # Calculate how many variables each process should handle
        sensors_per_process = len(sensor_list) // size

        # Handle leftover sensors (remaining variables are distributed to the first few processes)
        leftover_sensors = len(sensor_list) % size
    
        if rank == 0:
            for i in range(0, size):
                # Calculate the subset of variables for this rank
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
                # Only work on data for the specific variable assigned to the process
                experiment_metrics_timeseries_data = GSIConvFit2ObsFig(
                    data_frame=data_frame,
                    input_data_frame=True,
                    gsi_it=gsi_stage,
                    pressure_bins=pressure_bins
                )
            
                experiment_metrics_timeseries_data.variable_list = variable_list
                experiment_metrics_timeseries_data.config_dict['sensor_list'] = sensor_list
                experiment_metrics_timeseries_data.sensor_id = sensor
                experiment_metrics_timeseries_data.experiment_list = experiment_list
                experiment_metrics_timeseries_data.config_dict['start_date'] = start_date
                experiment_metrics_timeseries_data.config_dict['stop_date'] = stop_date
                experiment_metrics_timeseries_data.build_timeseries(interactive_figure=args.interactive,
                                                                    days_to_smooth=args.days_to_smooth,
                                                                    da_cycle=args.da_cycle,
                                                                    dark_theme=args.dark_theme)
            
    elif rank==0: # no parallelization
        if global_data_frame is not None:
        
            experiment_metrics_timeseries_data = GSIConvFit2ObsFig(
                data_frame=global_data_frame,
                input_data_frame=True,
                gsi_it=gsi_stage,
                pressure_bins=pressure_bins
            )
        
            experiment_metrics_timeseries_data.config_dict['sensor_list'] = sensor_list
            experiment_metrics_timeseries_data.experiment_list = experiment_list
            experiment_metrics_timeseries_data.config_dict['start_date'] = start_date
            experiment_metrics_timeseries_data.config_dict['stop_date'] = stop_date
            experiment_metrics_timeseries_data.build_timeseries(interactive_figure=args.interactive,
                                                                days_to_smooth=args.days_to_smooth,
                                                                da_cycle=args.da_cycle,
                                                                dark_theme=args.dark_theme)


def main():
    """Command-line entry point.

    Calls prun() with its defaults; the options are read from the command line
    (see parse_arguments()).
    """
    prun()

if __name__ == "__main__":
    main()
