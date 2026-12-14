#!/usr/bin/env python

"""
Copyright 2023 NOAA
All rights reserved.

Collection of methods to facilitate handling of score db requests

Figures of the number of files per cycle follow figure_style: they are drawn at
the AMS full-page width (--dark_theme: the dark theme) and saved with
figure_style.save_figure, which writes the PNG (600 ppi), a PDF and the
caption (.txt) side by side.
"""

import os
import pathlib
import argparse
from dataclasses import dataclass, field
from collections import namedtuple
from datetime import datetime
from datetime import date

import math
import numpy as np
import pandas as pd
from pandas import DataFrame
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates

from score_db.expt_file_counts import ExptFileCountRequest
from score_plotting.attrs.file_counts_plot_attrs import plot_attrs
from score_plotting.core_scripts import figure_style
from score_plotting.core_scripts.plot_innov_stats import PlotInnovStatsRequest

UFS_REPLAY_BUCKET = 'noaa-ufs-gefsv13replay-pds'
REPLAY_COLOR = '#0085CA'  # NOAA light blue: Replay's experiment color (plot_config)
# Experiment colors of the dark theme, as plot_config.DARK_THEME_COLORS; other
# experiment colors stay
DARK_THEME_COLORS = {'#003087': '#FFFFFF', '#901200': '#B1DC6B', '#000000': '#B500FF',
                     '#565A5C': '#97FF00'}
# Marker colors of the cycle hours (UTC), light and dark theme: drawn at alpha 0.9,
# each has >= 3:1 contrast on the background, and any two, and each and the
# experiment colors and zero line of these figures, differ by CIE76 dE >= 20 for
# normal vision and color-vision deficiencies (tests/test_replay_figures.py)
CYCLE_COLORS = {0: '#8D7334', 6: '#262D4C', 12: '#CC6688', 18: '#1B5944'}
DARK_CYCLE_COLORS = {0: '#17C3E6', 6: '#E6C78A', 12: '#A6FF4C', 18: '#995C8A'}
FIGURE_WIDTH = 'full'  # AMS full-page width, 6.5 in
FIGURE_HEIGHT = 3.6  # in
LEGEND_MARKER_SCALE = 2  # legend markers 6 pt tall, as before figure_style (markers 3 pt)

def parse_arguments():
    parser = argparse.ArgumentParser()
    
    # Make figure_output_path optional (defaults to $HOME)
    parser.add_argument('figure_output_path', type=str, nargs='?',
                        default=pathlib.Path.home(),
                        help='Path to where figures will be saved')
                        
    # Add DA cycle as an argument (optional, default to 6.0)
    parser.add_argument('--da_cycle', type=float, default=6.,
                        help='The DA cycle duration in hours (default: 6.0)')
    
    parser.add_argument(
        '--dark_theme', 
        action='store_true',  # If this argument is provided, dark_theme will be True
        help="Enable dark theme (default is False)"
    )
    
    args = parser.parse_args()

    return args

RequestData = namedtuple('RequestData', ['datetime_str', 'experiment',
                                         'metric_format_str', 'metric',
                                         'time_valid'],)

plot_control_dict1 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '1981-07-01 00:00:00',
                                    'start': '1979-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': 'black',
                                      'graph_label': 'Number of files',
                                      'name': 'scout_runs_gsi3dvar_1979stream',
                                      'wallclock_start': '2023-12-15 17:30:10'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}

plot_control_dict2 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2000-01-01 00:00:00',
                                    'start': '1994-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': 'black',
                                      'graph_label': 'Number of files',
                                      'name': 'scout_runs_gsi3dvar_rod',
                                      'wallclock_start': '2024-01-14 21:21:35'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}

plot_control_dict3 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2010-01-01 00:00:00',
                                    'start': '2005-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of files',
                                      'name': 'replay_stream3',
                                      'wallclock_start': '2023-01-22 09:22:05'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}
plot_control_dict4 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2015-01-01 00:00:00',
                                    'start': '2010-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of files',
                                      'name': 'replay_stream4',
                                      'wallclock_start': '2023-01-22 09:22:05'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}
plot_control_dict5 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2020-01-01 00:00:00',
                                    'start': '2015-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of files',
                                      'name': 'replay_stream5',
                                      'wallclock_start': '2023-07-08 06:20:22'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}
plot_control_dict6 = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2024-01-01 00:00:00',
                                    'start': '2020-01-01 00:00:00'},
                     'db_request_name': 'expt_file_counts',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of files',
                                      'name': 'replay_stream6',
                                      'wallclock_start': '2023-07-24 20:29:23'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}
                     
plot_control_dict_forward_ext = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2026-09-30 23:59:59',
                                    'start': '2024-10-01 00:00:00'},
                     'db_request_name': 'expt_metrics',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of objects uploaded per cycle',
                                      'name': 'ufs_replay_ext',
                                      'wallclock_start': '2024-10-01 00:00:00'}],
                     'fig_base_fn': 'forward_ext_files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}

plot_control_dict_ext = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2025-09-30 00:00:00',
                                    'start': '1978-10-01 00:00:00'},
                     'db_request_name': 'expt_metrics',
                     'method': 'GET',
                     'experiments': [{'graph_color': REPLAY_COLOR,
                                      'graph_label': 'Number of objects uploaded per cycle',
                                      'name': 'ufs_replay_ext',
                                      'wallclock_start': '2024-10-01 00:00:00'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}

plot_control_dict_weakly_coupled_scout = {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S',
                                    'end': '2026-09-30 23:59:59',
                                    'start': '1978-10-01 00:00:00'},
                     'db_request_name': 'expt_metrics',
                     'method': 'GET',
                     'experiments': [{'graph_color': 'black',
                                      'graph_label': 'Number of objects uploaded per cycle',
                                      'name': '3dvar_coupledreanl_scoutrun_1979streamv1_test',
                                      'wallclock_start': '2025-06-05 17:00:00'}],
                     'fig_base_fn': 'files',
                     'stat_groups': [{'cycles': [0, 21600, 43200, 64800],
                                      'metrics': ['count'],
                                      'stat_group_frmt_str':
                                      'file_{metric}'}],
                     'work_dir': parse_arguments().figure_output_path}


def get_experiment_file_counts(request_data):
    
    expt_metric_name = request_data.metric_format_str.replace(
                                                        '{metric}', 
                                                        request_data.metric)

    time_valid_from = datetime.strftime(request_data.time_valid.start, 
                                        request_data.datetime_str)

    time_valid_to = datetime.strftime(request_data.time_valid.end, 
                                      request_data.datetime_str)
    
    request_dict = {'name': 'expt_file_counts',
                    'method': 'GET',
                    'params': {
                        'filters': {
                            'experiment': {
                                'experiment_name': {
                                    'exact':
                                        request_data.experiment['name']['exact']
                                }
                            }  
                        }
                    }
    }
                                    
    print(f'request_dict: {request_dict}')

    efcr = ExptFileCountRequest(request_dict)
    result = efcr.submit()

    return result.details['records']

def build_base_figure(dark=False):
    """A figure at the AMS full-page width (figure_style; ``dark``: the dark theme)."""
    fig, ax = figure_style.subplots(width=FIGURE_WIDTH, height=FIGURE_HEIGHT, dark=dark)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tick_params(axis='x', which='both', bottom=True, top=False,
                    labelbottom=True)
    
    return(fig, ax)

def format_figure(ax, pa):
    ax.set_xlim([pd.Timestamp(plot_control_dict['date_range']['start']),
                 pd.Timestamp(plot_control_dict['date_range']['end'])])
    ax.set_ylim([pa.axes_attrs.ymin, pa.axes_attrs.ymax])
    plt.xlabel(xlabel=pa.xlabel.label,
               horizontalalignment=pa.xlabel.horizontalalignment)
    
    plt.ylabel(ylabel=pa.ylabel.label,
               horizontalalignment=pa.ylabel.horizontalalignment)

    plt.legend(loc=pa.legend.loc,
               fancybox=pa.legend.fancybox,
               edgecolor=pa.legend.edgecolor,
               framealpha=pa.legend.framealpha,
               shadow=pa.legend.shadow,
               facecolor=pa.legend.facecolor,
               frameon=True,  # the data may lie under the legend
               markerscale=LEGEND_MARKER_SCALE)

def build_fig_dest(work_dir, fig_base_fn, metric, date_range,
                   experiment_name=None, append_date_range=False):
    
    start = datetime.strftime(date_range.start, '%Y%m%dT%HZ')
    end = datetime.strftime(date_range.end, '%Y%m%dT%HZ')
    dest_fn = fig_base_fn
    
    if append_date_range:
        dest_fn += f'_{metric}_{start}_to_{end}.png'
    else:
        dest_fn += f'_{metric}.png'
    
    if experiment_name is not None:
        dest_full_path = os.path.join(work_dir, experiment_name, dest_fn)
    else:
        dest_full_path = os.path.join(work_dir, dest_fn)
    
    parent_dir = pathlib.Path(dest_full_path).parent
    pathlib.Path(parent_dir).mkdir(parents=True, exist_ok=True)
    
    return dest_full_path

def save_figure(fig, dest_full_path, caption):
    """Check and save ``fig`` with its caption (figure_style.save_figure, title kept):
    the PNG at dest_full_path (600 ppi), a PDF and the caption (.txt) beside it."""
    print(f'saving figure to {dest_full_path}')
    figure_style.save_figure(fig, dest_full_path, caption, allow_title=True)

def describe(experiments, date_range, da_cycle, plot_title, today):
    """Caption of a file-count figure: what it shows, the period and the data."""
    return figure_style.Caption(
        summary=(f'{plot_title} for each cycle from '
                 f'{date_range.start:%Y-%m-%d %H} UTC to {date_range.end:%Y-%m-%d %H} UTC.'),
        details=('Markers show the count of each cycle, colored by cycle hour (UTC); '
                 'shading fills from zero up to the counts on the '
                 f'{da_cycle:g}-hourly cycle grid and is absent at cycles without a count. '
                 f'The date at the upper right is the day the figure was made ({today}).'),
        data=(f'File counts of experiment {experiments[0]["name"]["exact"]} from the '
              'score-db expt_file_counts table; the latest record of each cycle is shown.'))

def plot_file_counts(experiments, metric, metrics_df, work_dir, fig_base_fn,
                     date_range, append_date_range=False):
    """Draw and save the file counts of experiments[0] for each cycle of date_range.

    The figure (AMS full-page width, figure_style) shows the count of each cycle
    as a marker in the color of its cycle hour (CYCLE_COLORS; dark theme:
    DARK_CYCLE_COLORS) over a gray fill; other hours take the experiment's
    graph_color (dark theme: DARK_THEME_COLORS). The command line
    (parse_arguments) sets the dark theme and the DA cycle.
    It is saved as <work_dir>/<experiment>/<fig_base_fn>_<metric>.png with a PDF
    and its caption (describe). Counts below the expected number of files of
    their cycle hour are appended to File_count_unexpected.txt in work_dir.
    """
    args = parse_arguments()
    
    graph_color = experiments[0]['graph_color']
    if args.dark_theme:
        default_plot_color = DARK_THEME_COLORS.get(mcolors.to_hex(graph_color).upper(),
                                                   graph_color)
        fill_color = '#565A5C'
        cycle_colors = DARK_CYCLE_COLORS
    else:
        default_plot_color = graph_color
        fill_color = '#A2A4A3'
        cycle_colors = CYCLE_COLORS
    
    da_cycle = args.da_cycle
    
    file_count = open(os.path.join(work_dir,'File_count_unexpected.txt'),'a')
    time_domain = pd.Series(
        data = np.nan,
        index = pd.date_range(
            start = date_range.start,
            end = date_range.end,
            freq = pd.Timedelta(hours=da_cycle)
        )
    )
    if not isinstance(metrics_df, DataFrame):
        msg = 'Input data to plot_file_counts must be type pandas.DataFrame '\
            f'was actually type: {type(metrics_df)}'
        raise TypeError(msg)
    
    plt_attr_key = f'{metric}'
    pa = plot_attrs[plt_attr_key]

    metrics_to_show = metrics_df.drop_duplicates(subset='cycle', keep='last')
    
    (fig, ax) = build_base_figure(dark=args.dark_theme)

    expt_name = experiments[0]['name']['exact']
    
    timestamps = list()
    labels = list()
    counts = list()
    colors = list()
    cycle_labels = list()
    
    for row in metrics_to_show.itertuples():
        if row.cycle >= date_range.start and row.cycle < date_range.end:
            counts.append(row.count)
            timestamps.append(row.cycle)
            '''
            labels.append('%02d-%02d-%04d' % (row.cycle.month,
                                              row.cycle.day,
                                              row.cycle.year,
                                              ))
            '''
            cycle_labels.append('%dZ' % row.cycle.hour)
            if row.cycle.hour == 0:
                colors.append(cycle_colors[0])
                if(row.count < 31):
                    file_count.write('%s count %02d/31 %02d-%02d-%04d %02d\n' % (expt_name,row.count,
					      row.cycle.month,
                                              row.cycle.day,
                                              row.cycle.year,
                                              row.cycle.hour
                                          ))
            elif row.cycle.hour == 6:
                colors.append(cycle_colors[6])
                if(row.count < 74):
                    file_count.write('%s count %02d/74 %02d-%02d-%04d %02d\n' % (expt_name,row.count,
                                              row.cycle.month,
                                              row.cycle.day,
                                              row.cycle.year,
                                              row.cycle.hour
                                          ))
            elif row.cycle.hour == 12:
                colors.append(cycle_colors[12])
                if(row.count < 31):
                    file_count.write('%s count %02d/31 %02d-%02d-%04d %02d\n' % (expt_name,row.count,
                                              row.cycle.month,
                                              row.cycle.day,
                                              row.cycle.year,
                                              row.cycle.hour
                                          ))
            elif row.cycle.hour == 18:
                colors.append(cycle_colors[18])
                if(row.count < 29):
                    file_count.write('%s count %02d/29 %02d-%02d-%04d %02d\n' % (expt_name,row.count,
                                              row.cycle.month,
                                              row.cycle.day,
                                              row.cycle.year,
                                              row.cycle.hour
                                          ))
                                          
            else:
                colors.append(default_plot_color)
    
    if args.dark_theme:
        plt.grid()
        
    counts_timeseries = pd.Series(
        data = counts,
        index = timestamps
    ).combine_first(time_domain)

    plt.fill_between(
        counts_timeseries.index,
        np.nan_to_num(counts_timeseries.values),
        interpolate=True,
        step='mid',
        edgecolor='none',
        lw=0,
        color=fill_color,
        zorder=2
    )
    
    myLabel = set(cycle_labels) 
    for i in range(len(myLabel)):
        """ Plot the first unique cycles to format the legend
        """
        plt.scatter(timestamps[i], counts[i], #s=1,
                c=colors[i], marker='|',
                alpha=0.9, label=cycle_labels[i],
                linewidths=0.5,
                zorder=3)
    
    # proceed with onward
    plt.scatter(timestamps[len(myLabel):], counts[len(myLabel):], #s=1,
                c=colors[len(myLabel):], marker='|', alpha=0.9,
                linewidths=0.5,
                zorder=3)
    
    format_figure(ax, pa)

    today = date.today()
    plt.title(today, loc = "right")
    
    locator = mdates.AutoDateLocator(minticks=8, maxticks=16)
    
    if pd.Timedelta(date_range.end - date_range.start) > pd.Timedelta(days=10957):
        # date range is greater than 30 years; set minor tick interval to 3 months
        month_interval = 3
    else:
        # date range is less than or equal to 30 years; set minor tick interval to 1 month
        month_interval = 1
    month_locator = mdates.MonthLocator(interval=month_interval)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.set_minor_locator(month_locator)

    if expt_name == 'ufs_replay_ext':
        plot_title = f'{experiments[0]["graph_label"]} ({UFS_REPLAY_BUCKET})'
    else:
        plot_title = f'{experiments[0]["graph_label"]} ({expt_name})'
    # leave room for the date at the right
    plt.title(figure_style.wrap(plot_title, 0.75 * fig.get_size_inches()[0]), loc='left')
    format_figure(ax, pa)
    fig_fn = build_fig_dest(work_dir, fig_base_fn, metric, date_range,
                            experiment_name=expt_name, append_date_range=append_date_range)  

    save_figure(fig, fig_fn, describe(experiments, date_range, da_cycle, plot_title, today))
    plt.close(fig)

@dataclass
class PlotFileCountRequest(PlotInnovStatsRequest):
    def submit(self):
        master_list = []
        n_hours = 6
        n_days = 0

        finished = False
        loop_count = 0

        for stat_group in self.stat_groups:
            metrics_data = []
            # gather experiment metrics data for experiment and date range
            for metric in stat_group.metrics:
                m_df = DataFrame()
                for experiment in self.experiments:
                    request_data = RequestData(
                        self.datetime_str,
                        experiment,
                        stat_group.stat_group_frmt_str,
                        metric,
                        self.date_range)
                        
                    e_df = get_experiment_file_counts(request_data)
                    e_df = e_df.sort_values(['cycle', 'created_at'])
                    m_df = pd.concat([m_df, e_df], axis=0)

                plot_file_counts(
                    self.experiments,
                    metric,
                    m_df,
                    self.work_dir,
                    self.fig_base_fn,
                    self.date_range,
                    append_date_range=False)

if __name__=='__main__':
    # figure_style applies the figure style (and --dark_theme) to every figure
    for i, plot_control_dict in enumerate([#plot_control_dict1,
                                           #plot_control_dict2,
                                           #plot_control_dict3,
                                           #plot_control_dict4,
                                           #plot_control_dict5,
                                           #plot_control_dict6,
                                           plot_control_dict_ext,
                                           plot_control_dict_forward_ext,
                                           plot_control_dict_weakly_coupled_scout,
                                         ]):
        plot_request = PlotFileCountRequest(plot_control_dict)
        plot_request.submit()
