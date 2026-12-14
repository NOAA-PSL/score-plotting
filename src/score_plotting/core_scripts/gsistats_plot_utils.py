#!/usr/bin/env python

"""line plots of GSI radiance statistics (per channel, per experiment)

usage:

$ python -m score_plotting.core_scripts.gsistats_plot_utils

users shouldn't need to edit anything besides the arguments of run_line_plot(),
which can be customized according to their needs

Figures follow figure_style: they are drawn at the AMS full-page width, every
series in its color_list color (by default the experiment colors of
plot_config), solid and 1.5 pt wide as before (SERIES_STYLE), and saved with
figure_style.save_figure, which writes the PNG (600 ppi), a PDF and the
caption (.txt) side by side.

for any questions, please feel free to contact Adam Schneider 
(Adam.Schneider@noaa.gov)
"""

import os
from datetime import datetime
import warnings

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import colorcet as cc
import pandas as pd

from score_db import score_db_base

from score_plotting.core_scripts import figure_style
from score_plotting.core_scripts.gsistats_timeseries import GSIStatsTimeSeries

FIGURE_WIDTH = 'full'  # AMS full-page width, 6.5 in
FIGURE_HEIGHT = 3.6  # in; taller when the legend needs it (save_comparison)
LEGEND_ROW_HEIGHT = 0.15  # in per legend entry, at the style's 7 pt legend text
FIGURE_MARGINS = 1.2  # in around the axes: title, rotated dates and axis label
# Every series keeps its line style from before figure_style (matplotlib's
# defaults): solid and 1.5 pt, not the style sheet's dash patterns and widths.
SERIES_STYLE = {'ls': '-', 'lw': 1.5}

friendly_names_dict={"scout_run_v1":"NOAA Scout Run", "NASA_GEOSIT_GSISTATS":"NASA GEOS-IT", "std_GSIstage_1":"STD", "bias_post_corr_GSIstage_1":"Bias"}

def run_line_plot(make_line_plot=True, select_array_metric_types=True,
        select_sat_name=True, multi_stat=True, per_channel=True,
        experiment_list=[
                         'NASA_GEOSIT_GSISTATS',
                         'scout_run_v1',
                     ],
        array_metrics_list=['amsua_std_%',
                            'amsua_bias_post_corr_GSIstage_%',
                        ],
        sensor_name = 'AMSUA',
        sat_name = 'NOAA 18',
        channel_list = None, 
        start_date = '1999-01-01 00:00:00',
        stop_date = '2024-12-01 00:00:00',
        color_list = [['#FC3D21', '#003DF2'],  # GEOS-IT: NASA red, a NASA blue
                      ['#000000', '#2E4B73'],  # scout-atm: black, a CU dark blue
                      ],
        stat_pair = ['std_GSIstage_1', 'bias_post_corr_GSIstage_1'],
        y_min = None, 
        y_max = None,
        output_directory="."):
    """Make line plots comparing GSI radiance statistics between experiments.

    Edit the default arguments above to configure the figures. For each
    experiment and metric, the metrics are downloaded from score-db
    (GSIStatsTimeSeries) and flattened by channel, then plotted by one of four
    functions, chosen by multi_stat and per_channel:

        multi_stat  per_channel  figure
        True        True         plot_experiment_comparison_multi_stat_per_channel
        True        False        plot_experiment_comparison_multi_stat_all_channel
        False       True         plot_experiment_comparison_per_channel
        False       False        plot_experiment_comparison

    Parameters:
        make_line_plot: make figures (False only prints the init time)
        select_array_metric_types: use array_metrics_list (False selects
            all metrics matching '%_all_stats_%')
        select_sat_name: only use data from sat_name
        multi_stat: plot the two statistics in stat_pair together
        per_channel: one figure per channel instead of all channels in one
        experiment_list: experiments to compare, in plotting order
        array_metrics_list: score-db metric name patterns ('%' is a wildcard)
        sensor_name: sensor name used in figure titles
        sat_name: satellite to select (when select_sat_name is True), also
            used in figure titles
        channel_list: channels to plot (None plots all channels)
        start_date, stop_date: time range ('YYYY-MM-DD HH:MM:SS')
        color_list: colors for each experiment: a [stat 1, stat 2] pair when
            multi_stat is True, otherwise a single color. Each default pair
            starts with the experiment's color, as in every figure (plot_config:
            GEOS-IT NASA red, scout-atm black); the second colors keep the four
            lines apart (CIE76 dE >= 20 for normal vision and color-vision
            deficiencies, as drawn at alpha 0.6). Every line is solid and 1.5 pt
            wide (SERIES_STYLE)
        stat_pair: the two statistics plotted when multi_stat is True
        y_min, y_max: optional vertical axis limits
        output_directory: directory where the figures (PNG and PDF) and their
            captions (.txt) are written
    """
    
    if not select_array_metric_types:
        array_metrics_list=['%_all_stats_%']

    if multi_stat:
        experiment_timeseries = dict()

        for experiment_name in experiment_list:
            experiment_timeseries[experiment_name] = dict()  # Create a dictionary for each experiment
            for array_metric_type in array_metrics_list:
                timeseries_data = GSIStatsTimeSeries(
                                    start_date, stop_date,
                                    experiment_name=experiment_name, 
                                    select_array_metric_types=select_array_metric_types,
                                    array_metric_types=array_metric_type,
                                    select_sat_name=select_sat_name,
                                    sat_name=sat_name)
                
                # Flatten data for the selected channels
                timeseries_data.flatten_by_channel(channel_list=channel_list)
                
                # Store the timeseries data by experiment name and array metric type
                experiment_timeseries[experiment_name][array_metric_type] = timeseries_data
    else:
        experiment_timeseries = dict()
        for experiment_name in experiment_list:
            for array_metric_type in array_metrics_list:
                timeseries_data = GSIStatsTimeSeries(start_date, stop_date,
                                experiment_name=experiment_name, 
                                select_array_metric_types=select_array_metric_types,
                                array_metric_types=array_metric_type,
                                select_sat_name=select_sat_name,
                                sat_name=sat_name)
                timeseries_data.flatten_by_channel(channel_list=channel_list)
                experiment_timeseries[experiment_name] = timeseries_data

    if make_line_plot:
        if per_channel:
            if multi_stat:
                #multi stat, each channel on their own plot
                plot_experiment_comparison_multi_stat_per_channel(experiment_timeseries, experiment_list, output_directory, stat_pair, array_metrics_list, sensor_name, sat_name, color_list, y_min, y_max)
            else:
                #singular stat, each channel on their own plot
                plot_experiment_comparison_per_channel(experiment_timeseries, experiment_list, output_directory, sensor_name, sat_name, color_list, y_min, y_max)
        else:
            if multi_stat:
                #multi stat, all channels same plot
                plot_experiment_comparison_multi_stat_all_channel(experiment_timeseries, experiment_list, output_directory, stat_pair, array_metrics_list, sensor_name, sat_name, color_list, y_min, y_max) 
            else: 
                #single stat, all channels same plot 
                plot_experiment_comparison(experiment_timeseries, experiment_list, output_directory, channel_list, sensor_name, sat_name, color_list, y_min, y_max) 

    else:
        timeseries_data.print_init_time()

def get_colormap(cmap = cc.cm.CET_D1A, discrete_levels = 51, num_ticks=11,
                 vmin=-5, vmax=5):
    # Create discrete colormap
    colors = cmap(np.linspace(0, 1, discrete_levels))
    cmap_discrete = mcolors.ListedColormap(colors)

    # Create boundaries for the colormap
    boundaries = np.linspace(vmin, vmax, discrete_levels)
    norm = mcolors.BoundaryNorm(boundaries, cmap_discrete.N)
    
    # Adjust tick labels: Use fewer ticks
    tick_positions = np.linspace(vmin, vmax, num_ticks)
    
    return(cmap_discrete, boundaries, norm, tick_positions)

def describe(ax, what, experiment_list):
    """Caption of a comparison figure: ``what`` it shows, the period of the lines
    on ``ax`` and the experiments."""
    times = [pd.DatetimeIndex(line.get_xdata()) for line in ax.get_lines()]
    times = [t for t in times if len(t)]
    period = (f'{min(t.min() for t in times):%Y-%m-%d} to '
              f'{max(t.max() for t in times):%Y-%m-%d}' if times else 'no data')
    names = ', '.join(friendly_names_dict.get(e, e) for e in experiment_list)
    return figure_style.Caption(
        summary=f'{what}, {period}.',
        details=('Lines connect the values at the valid times of the statistics; the '
                 'legend names each line.'),
        data=(f'Experiments: {names}. GSI radiance statistics from the score-db '
              'expt_array_metrics table (GSIStatsTimeSeries).'))

def save_comparison(fig, plot_filepath, title, ylabel, what, experiment_list):
    """Label, check and save a comparison figure with its caption, then close it.

    The title is wrapped to the figure width; the legend keeps its place and
    frame from before figure_style, and the figure grows taller than
    FIGURE_HEIGHT when the legend needs it. figure_style.save_figure writes
    the PNG at plot_filepath (600 ppi), a PDF and the caption (describe) side
    by side.
    """
    ax = fig.gca()
    ax.set_xlabel('Time Valid')
    ax.set_ylabel(ylabel)
    ax.set_title(figure_style.wrap(title, fig.get_size_inches()[0]))
    legend = ax.legend(frameon=True)
    entries = len(legend.get_texts())
    fig.set_size_inches(fig.get_size_inches()[0],
                        max(FIGURE_HEIGHT, entries * LEGEND_ROW_HEIGHT + FIGURE_MARGINS))

    # Rotate x-axis labels for readability
    ax.tick_params(axis='x', labelrotation=45)

    figure_style.save_figure(fig, plot_filepath, describe(ax, what, experiment_list),
                             allow_title=True)
    plt.close(fig)
    print(f"Plot saved: {plot_filepath}")

def make_line_plot_multi_expt(timeseries_dict, experiment_list):
    """
    Plot time series for multiple experiments stored in a dictionary.
    
    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are GSIStatsTimeSeries objects.
    - experiment_list: List of experiment names to plot.
    """
    
    # Prepare the plot
    figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)

    # Loop through each experiment name in experiment_list
    for experiment_name in experiment_list:
        # Access the corresponding GSIStatsTimeSeries object from the dictionary
        timeseries_obj = timeseries_dict.get(experiment_name)

        if timeseries_obj:
            # Extract data from the timeseries object
            time_valid = timeseries_obj.timestamp_dict  # Replace with actual column name
            value = timeseries_obj.value_dict         # Replace with actual column name


            # Plot the data
            plt.plot(time_valid, value, label=experiment_name, **SERIES_STYLE)
        else:
            print(f"No data found for experiment: {experiment_name}")
    
    # Add labels and title
    plt.xlabel('Time')
    plt.ylabel('Number AMSUA Obs Used')
    plt.title(f'Time Series Comparison of Experiments')
    plt.legend()

    # Rotate x-axis labels for readability
    plt.xticks(rotation=45)

    # Show the plot
    plt.show()

#This function plots all channels on the same plot, but each stat and sensor combo gets it's own plot
def plot_experiment_comparison(timeseries_dict, experiment_list, output_dir, channel_list, sensor_name, sat_name, expt_colors=None, y_min=None, y_max=None):
    """
    Plot time series for multiple experiments for multiple stat and sensor combination, and save each plot.
    
    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are GSIStatsTimeSeries objects.
    - experiment_list: List of experiment names to plot.
    - output_dir: Directory where plots will be saved.
    """
    
    # Get statlabel_list and sensorlabel_list from one of the GSIStatsTimeSeries objects
    if not timeseries_dict:
        print("Error: timeseries_dict is empty.")
        return
    
    # Extract the statlabel_list and sensorlabel_list from the first object in timeseries_dict
    first_timeseries_obj = list(timeseries_dict.values())[0]
    statlabel_list = first_timeseries_obj.statlabel_list
    sensorlabel_list = first_timeseries_obj.sensorlabel_list

    # Loop through each stat_label in the statlabel_list
    for stat_label in statlabel_list:
        # Loop through each sensor_label in the sensorlabel_list
        for sensor_label in sensorlabel_list:
            fig = figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)  # Create a new figure for each stat-sensor combination

            # Loop through each experiment in the experiment list
            for i, experiment_name in enumerate(experiment_list):
                # Access the corresponding GSIStatsTimeSeries object from the dictionary
                timeseries_obj = timeseries_dict.get(experiment_name)

                if timeseries_obj:
                    # Safely access the nested dictionary for time_valid and value
                    time_valid = timeseries_obj.timestamp_dict.get(stat_label, {}).get(sensor_label, {})
                    for channel, timestamps in time_valid.items(): 
                        values = timeseries_obj.value_dict.get(stat_label, {}).get(sensor_label, {}).get(channel, [])
                        # Check if data exists for the stat_label and sensor_label
                        if timestamps and values:
                            # Plot the data for this experiment
                            color = expt_colors[i] if expt_colors else None
                            experiment_label = experiment_name
                            if experiment_name in friendly_names_dict:
                                experiment_label = friendly_names_dict[experiment_name]
                            plt.plot(timestamps, values, label=f"{experiment_label} - Ch {channel}", alpha=0.6, color=color, **SERIES_STYLE) #set plot for line or bar for bar or scatter for scatter
                        else:
                            print(f"No data for {stat_label}, {sensor_label} in experiment: {experiment_name}")
                else:
                    print(f"No data for experiment: {experiment_name}")

            # Set y-axis limits if specified
            if y_min is not None or y_max is not None:
                plt.ylim(y_min, y_max)

            # Add labels and title, then save the plot to the specified output directory
            if channel_list is None:
                title = f'Comparison of {stat_label} and {sensor_label} for {sensor_name} {sat_name} across Experiments'
            else:
                title = f'Comparison of {stat_label} and {sensor_label} for {sensor_name} {sat_name} across Experiments for Channels {channel_list}'
            plot_filename = f'{stat_label}_{sensor_label}_comparison.png'
            plot_filepath = os.path.join(output_dir, plot_filename)
            save_comparison(fig, plot_filepath, title, f'{stat_label}',
                            f'{stat_label} of {sensor_label} ({sensor_name} {sat_name}) for each '
                            f'experiment and channel', experiment_list)

#This function plots each channel, stat, sensor combo on it's own plot
def plot_experiment_comparison_per_channel(timeseries_dict, experiment_list, output_dir, sensor_name, sat_name, expt_colors=None, y_min=None, y_max=None):
    """
    Plot time series for multiple experiments for multiple stat and sensor combination, and save each plot.
    
    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are GSIStatsTimeSeries objects.
    - experiment_list: List of experiment names to plot.
    - output_dir: Directory where plots will be saved.
    """
    
    # Get statlabel_list and sensorlabel_list from one of the GSIStatsTimeSeries objects
    if not timeseries_dict:
        print("Error: timeseries_dict is empty.")
        return
    
    # Extract the statlabel_list and sensorlabel_list from the first object in timeseries_dict
    first_timeseries_obj = list(timeseries_dict.values())[0]
    statlabel_list = first_timeseries_obj.statlabel_list
    sensorlabel_list = first_timeseries_obj.sensorlabel_list
    channel_list = first_timeseries_obj.channel_list


    # Loop through each stat_label in the statlabel_list
    for stat_label in statlabel_list:
        # Loop through each sensor_label in the sensorlabel_list
        for sensor_label in sensorlabel_list:
            for channel_label in channel_list:
                fig = figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)  # Create a new figure for each stat-sensor-channel combination

                # Loop through each experiment in the experiment list
                for i, experiment_name in enumerate(experiment_list):
                    # Access the corresponding GSIStatsTimeSeries object from the dictionary
                    timeseries_obj = timeseries_dict.get(experiment_name)

                    if timeseries_obj:
                        # Safely access the nested dictionary for time_valid and value
                        timestamps = timeseries_obj.timestamp_dict.get(stat_label, {}).get(sensor_label, {}).get(channel_label, [])
                        values = timeseries_obj.value_dict.get(stat_label, {}).get(sensor_label, {}).get(channel_label, [])
                        # Check if data exists for the stat_label and sensor_label
                        if timestamps and values:
                            # Plot the data for this experiment
                            color = expt_colors[i] if expt_colors else None
                            experiment_label = experiment_name
                            if experiment_name in friendly_names_dict:
                                experiment_label = friendly_names_dict[experiment_name]
                            plt.plot(timestamps, values, label=f"{experiment_label} - Ch {channel_label}", alpha=0.6, color=color, **SERIES_STYLE) #set plot for line or bar for bar or scatter for scatter
                        else:
                            print(f"No data for {stat_label}, {sensor_label} in experiment: {experiment_name}")
                    else:
                        print(f"No data for experiment: {experiment_name}")

                # Set y-axis limits if specified
                if y_min is not None or y_max is not None:
                    plt.ylim(y_min, y_max)

                # Add labels and title, then save the plot to the specified output directory
                plot_filename = f'{stat_label}_{sensor_label}_{channel_label}_comparison.png'
                plot_filepath = os.path.join(output_dir, plot_filename)
                save_comparison(fig, plot_filepath,
                                f'Comparison of {stat_label} and {sensor_label} for {sensor_name} {sat_name} across Experiments for Channel {channel_label}',
                                f'{stat_label}',
                                f'{stat_label} of {sensor_label} ({sensor_name} {sat_name}) '
                                f'channel {channel_label} for each experiment', experiment_list)

#This function plots stat and sensor combos on the same plot wihtout regard to separate channels (expects channels averaged and a list of which channels are included for title)
def plot_experiment_comparison_multi_stat(timeseries_dict, experiment_list, output_dir, channel_list, stat_pair, array_metrics_list, sensor_name, sat_name, line_colors=None, y_min=None, y_max=None):
    """
    Plot time series for multiple experiments for each stat and sensor combination, and save each plot.

    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are nested dictionaries of array metric types.
    - experiment_list: List of experiment names to plot.
    - output_dir: Directory where plots will be saved.
    - channel_list: List of channel indices to plot.
    - stat_pair: List containing two stat labels to compare (e.g., ['std_GSIstage_1', 'bias_post_corr_GSIstage_1']).
    - array_metrics_list: List of array metric types corresponding to the stat labels.
    - line_colors: List of colors for each line (optional). If None, default colors will be used.
    """

    # Get statlabel_list and sensorlabel_list from one of the GSIStatsTimeSeries objects
    if not timeseries_dict:
        print("Error: timeseries_dict is empty.")
        return

    # Extract the statlabel_list and sensorlabel_list from the first object in timeseries_dict
    first_timeseries_obj = list(timeseries_dict.values())[0].values()
    sensorlabel_list = list(first_timeseries_obj)[0].sensorlabel_list

    # Set default line colors if none are provided
    # if line_colors is None:
    #     line_colors = plt.cm.get_cmap('tab10', len(experiment_list))

    # Loop through each sensor_label in the sensorlabel_list
    for sensor_label in sensorlabel_list:
        fig = figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)  # Create a new figure for each sensor combination

        # Loop through each experiment in the experiment list
        for i, experiment_name in enumerate(experiment_list):
            # Access the corresponding dictionary for the experiment
            experiment_data = timeseries_dict.get(experiment_name)

            if experiment_data:
                # Loop through both stat labels in the stat_pair
                for j, stat_label in enumerate(stat_pair):
                    array_metric_type = array_metrics_list[j]  # Map stat_label to array_metric_type
                    timeseries_obj = experiment_data.get(array_metric_type)

                    if timeseries_obj:
                        # Safely access the nested dictionary for time_valid and value
                        time_valid = timeseries_obj.timestamp_dict.get(stat_label, {}).get(sensor_label, [])
                        value = timeseries_obj.value_dict.get(stat_label, {}).get(sensor_label, [])
                        #TODO: update to handle channels?
                        # Check if data exists for the stat_label and sensor_label
                        if time_valid and value:
                            # Plot the data for this experiment and stat_label with custom color
                            color = line_colors[i][j] if line_colors else None
                            experiment_label = experiment_name
                            stat_friendly = stat_label
                            if experiment_name in friendly_names_dict:
                                experiment_label = friendly_names_dict[experiment_name]
                            if stat_label in friendly_names_dict:
                                stat_friendly = friendly_names_dict[stat_label]
                            plt.plot(time_valid, value, label=f'{experiment_label} - {stat_friendly}', color=color, alpha=0.6, **SERIES_STYLE)
                        else:
                            print(f"No data for {stat_label}, {sensor_label} in experiment: {experiment_name}")
                    else:
                        print(f"No data for array metric type {array_metric_type} in experiment: {experiment_name}")
            else:
                print(f"No data for experiment: {experiment_name}")

        # Set y-axis limits if specified
        if y_min is not None or y_max is not None:
            plt.ylim(y_min, y_max)

        # Add labels and title, then save the plot to the specified output directory
        plot_filename = f'{sensor_label}_comparison_{stat_pair[0]}_{stat_pair[1]}.png'
        plot_filepath = os.path.join(output_dir, plot_filename)
        save_comparison(fig, plot_filepath,
                        f'{stat_pair[0]} and {stat_pair[1]} for {sensor_name} {sat_name} and Channel(s) {channel_list}',
                        'Statistic Values',
                        f'{stat_pair[0]} and {stat_pair[1]} of {sensor_label} ({sensor_name} '
                        f'{sat_name}), channel(s) {channel_list}, for each experiment',
                        experiment_list)

#This function plots stat, sensor, and channels all on the same plot 
def plot_experiment_comparison_multi_stat_all_channel(timeseries_dict, experiment_list, output_dir, stat_pair, array_metrics_list, sensor_name, sat_name, line_colors=None, y_min=None, y_max=None):
    """
    Plot time series for multiple experiments for each stat and sensor combination, and save each plot.

    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are nested dictionaries of array metric types.
    - experiment_list: List of experiment names to plot.
    - output_dir: Directory where plots will be saved.
    - channel_list: List of channel indices to plot.
    - stat_pair: List containing two stat labels to compare (e.g., ['std_GSIstage_1', 'bias_post_corr_GSIstage_1']).
    - array_metrics_list: List of array metric types corresponding to the stat labels.
    - line_colors: List of colors for each line (optional). If None, default colors will be used.
    """

    # Get statlabel_list and sensorlabel_list from one of the GSIStatsTimeSeries objects
    if not timeseries_dict:
        print("Error: timeseries_dict is empty.")
        return

    # Extract the statlabel_list and sensorlabel_list from the first object in timeseries_dict
    first_timeseries_obj = list(timeseries_dict.values())[0].values()
    sensorlabel_list = list(first_timeseries_obj)[0].sensorlabel_list
    channel_list = list(first_timeseries_obj)[0].channel_list

    # Set default line colors if none are provided
    # if line_colors is None:
    #     line_colors = plt.cm.get_cmap('tab10', len(experiment_list))

    # Loop through each sensor_label in the sensorlabel_list
    for sensor_label in sensorlabel_list:
        fig = figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)  # Create a new figure for each sensor combination

        for channel in channel_list:
            # Loop through each experiment in the experiment list
            for i, experiment_name in enumerate(experiment_list):
                # Access the corresponding dictionary for the experiment
                experiment_data = timeseries_dict.get(experiment_name)

                if experiment_data:
                    # Loop through both stat labels in the stat_pair
                    for j, stat_label in enumerate(stat_pair):
                        array_metric_type = array_metrics_list[j]  # Map stat_label to array_metric_type
                        timeseries_obj = experiment_data.get(array_metric_type)

                        if timeseries_obj:
                            # Safely access the nested dictionary for time_valid and value
                            time_valid = timeseries_obj.timestamp_dict.get(stat_label, {}).get(sensor_label, {}).get(channel, [])
                            value = timeseries_obj.value_dict.get(stat_label, {}).get(sensor_label, {}).get(channel, [])
                            # Check if data exists for the stat_label and sensor_label
                            if time_valid and value:
                                # Plot the data for this experiment and stat_label with custom color
                                color = line_colors[i][j] if line_colors else None
                                experiment_label = experiment_name
                                stat_friendly = stat_label
                                if experiment_name in friendly_names_dict:
                                    experiment_label = friendly_names_dict[experiment_name]
                                if stat_label in friendly_names_dict:
                                    stat_friendly = friendly_names_dict[stat_label]
                                plt.plot(time_valid, value, label=f'{experiment_label} - {stat_friendly} - Ch {channel}', color=color, alpha=0.6, **SERIES_STYLE)
                            else:
                                print(f"No data for {stat_label}, {sensor_label}, {channel} in experiment: {experiment_name}")
                        else:
                            print(f"No data for array metric type {array_metric_type} in experiment: {experiment_name}")
                else:
                    print(f"No data for experiment: {experiment_name}")

        # Set y-axis limits if specified
        if y_min is not None or y_max is not None:
            plt.ylim(y_min, y_max)

        # Add labels and title, then save the plot to the specified output directory
        plot_filename = f'{sensor_label}_comparison_{stat_pair[0]}_{stat_pair[1]}.png'
        plot_filepath = os.path.join(output_dir, plot_filename)
        save_comparison(fig, plot_filepath,
                        f'{stat_pair[0]} and {stat_pair[1]} for {sensor_name} {sat_name} and Channel(s) {channel_list}',
                        'Statistic Values',
                        f'{stat_pair[0]} and {stat_pair[1]} of {sensor_label} ({sensor_name} '
                        f'{sat_name}) for each experiment and channel', experiment_list)

#This function plots stat and sensor combos on the same plot but each channel receives it's own plot
def plot_experiment_comparison_multi_stat_per_channel(timeseries_dict, experiment_list, output_dir, stat_pair, array_metrics_list, sensor_name, sat_name, line_colors=None, y_min=None, y_max=None):
    """
    Plot time series for multiple experiments for each stat and sensor combination, and save each plot.

    Parameters:
    - timeseries_dict: Dictionary where keys are experiment names and values are nested dictionaries of array metric types.
    - experiment_list: List of experiment names to plot.
    - output_dir: Directory where plots will be saved.
    - channel_list: List of channel indices to plot.
    - stat_pair: List containing two stat labels to compare (e.g., ['std_GSIstage_1', 'bias_post_corr_GSIstage_1']).
    - array_metrics_list: List of array metric types corresponding to the stat labels.
    - line_colors: List of colors for each line (optional). If None, default colors will be used.
    """

    # Get statlabel_list and sensorlabel_list from one of the GSIStatsTimeSeries objects
    if not timeseries_dict:
        print("Error: timeseries_dict is empty.")
        return

    # Extract the statlabel_list and sensorlabel_list from the first object in timeseries_dict
    first_timeseries_obj = list(timeseries_dict.values())[0].values()
    sensorlabel_list = list(first_timeseries_obj)[0].sensorlabel_list
    channel_list = list(first_timeseries_obj)[0].channel_list

    # Set default line colors if none are provided
    # if line_colors is None:
    #     line_colors = plt.cm.get_cmap('tab10', len(experiment_list))

    for channel in channel_list:
        # Loop through each sensor_label in the sensorlabel_list
        for sensor_label in sensorlabel_list:
            fig = figure_style.new_figure(FIGURE_WIDTH, FIGURE_HEIGHT)  # Create a new figure for each sensor combination

            # Loop through each experiment in the experiment list
            for i, experiment_name in enumerate(experiment_list):
                # Access the corresponding dictionary for the experiment
                experiment_data = timeseries_dict.get(experiment_name)

                if experiment_data:
                    # Loop through both stat labels in the stat_pair
                    for j, stat_label in enumerate(stat_pair):
                        array_metric_type = array_metrics_list[j]  # Map stat_label to array_metric_type
                        timeseries_obj = experiment_data.get(array_metric_type)

                        if timeseries_obj:
                            # Safely access the nested dictionary for time_valid and value
                            time_valid = timeseries_obj.timestamp_dict.get(stat_label, {}).get(sensor_label, {}).get(channel, [])
                            value = timeseries_obj.value_dict.get(stat_label, {}).get(sensor_label, {}).get(channel, [])
                            # Check if data exists for the stat_label and sensor_label
                            if time_valid and value:
                                # Plot the data for this experiment and stat_label with custom color
                                color = line_colors[i][j] if line_colors else None
                                experiment_label = experiment_name
                                stat_friendly = stat_label
                                if experiment_name in friendly_names_dict:
                                    experiment_label = friendly_names_dict[experiment_name]
                                if stat_label in friendly_names_dict:
                                    stat_friendly = friendly_names_dict[stat_label]
                                plt.plot(time_valid, value, label=f'{experiment_label} - {stat_friendly}', color=color, alpha=0.6, **SERIES_STYLE)
                            else:
                                print(f"No data for {stat_label}, {sensor_label}, {channel} in experiment: {experiment_name}")
                        else:
                            print(f"No data for array metric type {array_metric_type} in experiment: {experiment_name}")
                else:
                    print(f"No data for experiment: {experiment_name}")

            # Set y-axis limits if specified
            if y_min is not None or y_max is not None:
                plt.ylim(y_min, y_max)

            # Add labels and title, then save the plot to the specified output directory
            plot_filename = f'{sensor_label}_ch{channel}_comparison_{stat_pair[0]}_{stat_pair[1]}.png'
            plot_filepath = os.path.join(output_dir, plot_filename)
            save_comparison(fig, plot_filepath,
                            f'{stat_pair[0]} and {stat_pair[1]} for {sensor_name} {sat_name} Channel {channel}',
                            'Statistic Values',
                            f'{stat_pair[0]} and {stat_pair[1]} of {sensor_label} ({sensor_name} '
                            f'{sat_name}) channel {channel} for each experiment', experiment_list)


def main():
    run_line_plot()

if __name__=='__main__':
    main()
