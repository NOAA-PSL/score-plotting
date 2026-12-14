#!/usr/bin/env python

"""Read src/score_plotting/plot_config.yaml: shared experiments and the
stream start/stop dates used by the production figure pipeline.
"""

import os
import pathlib

import yaml

from score_plotting.core_scripts import figure_style

DEFAULT_PATH = pathlib.Path(__file__).resolve().parent.parent / 'plot_config.yaml'
STYLE_DEFAULTS = {'marker': '+', 'zorder': 3}
LINE_KEYS = ('color', 'color2', 'ls', 'ls2', 'lw')  # set by add_line_styles only
# Line style of each experiment, the same in every figure: its position here
# picks its color and dash pattern (figure_style.line_style). Experiments of
# plot_config.yaml that are not listed follow, in the order of the YAML file.
LINE_STYLE_ORDER = [
    '3dvar_coupledreanl_scoutrun_v2',                  # scout-2
    'cfsr',                                            # CFSR
    '3dvar_coupledreanl_scoutrun_v2_osst',             # scout-2-osst
    'replay_observer_diagnostic_v1.1',                 # Replay
    'GDAS',
    '3dvar_coupledreanl_scoutrun_v2_overlap',          # scout-2-overlap
    'NASA_GEOSIT_GSISTATS',                            # GEOS-IT
    '3dvar_coupledreanl_scoutrun_sfsv3',               # SFSv0.3
    '3dvar_coupledreanl_scoutrun_sfs',                 # SFS-test
    '3dvar_coupledreanl_scoutrun_v1_test1',            # scout-1
    'scout_run_v1',                                    # scout-atm
    'replay_observer_diagnostic_overlap',
    '3dvar_coupledreanl_scoutrun_test3restart_v22',
    '3dvar_coupledreanl_scoutrun_1979streamv1_test1',
]
GSI_FIGURES = ('conv', 'radiance')
SOCA_FIGURES = ('soca',)

def load():
    """Return the parsed plot_config.yaml (or the file named by $SCORE_PLOTTING_CONFIG)."""
    path = os.environ.get('SCORE_PLOTTING_CONFIG', DEFAULT_PATH)
    with open(path) as f:
        return yaml.safe_load(f) or {}

def stream_names():
    """Return the stream names in the order they appear in plot_config.yaml."""
    return [str(name) for name in load().get('streams', {})]

def get_stream(stream):
    """Return one stream's settings; the KeyError for an unknown stream lists the streams."""
    streams = {str(name): value for name, value in load().get('streams', {}).items()}
    if stream not in streams:
        raise KeyError(f'stream {stream!r} not in plot_config.yaml; '
                       f'choose from {list(streams)}')
    return streams[stream]

def _timestamp(value, default_time):
    """Return value as 'YYYY-MM-DD HH:MM:SS', adding default_time to a date-only value."""
    value = str(value).strip()
    return value if ' ' in value else f'{value} {default_time}'

def stream_dates(stream, figure):
    """Return (start_date, stop_date) strings for a stream and figure type
    ('conv', 'radiance', or 'soca').
    """
    entry = dict(get_stream(stream))
    if figure in SOCA_FIGURES:
        entry.update(entry.get('soca') or {})
        default_time = '12:00:00'
    elif figure in GSI_FIGURES:
        default_time = '00:00:00'
    else:
        raise ValueError(f'unknown figure type {figure!r}')
    return (_timestamp(entry['start'], default_time),
            _timestamp(entry['stop'], default_time))

def add_experiments(config_dict, friendly_names_dict, figure):
    """Append experiments from plot_config.yaml to a module's config().

    Each experiment listed for this figure type (all types unless it has a
    'figures' list) is appended once to experiment_list, gets its 'label' as
    friendly name, and gets an experiment_plot_dict entry: STYLE_DEFAULTS,
    then any other style keys given in the YAML. Then every experiment gets its
    line style (add_line_styles); the YAML cannot set LINE_KEYS.
    Returns (config_dict, friendly_names_dict), updated in place.
    """
    for name, settings in (load().get('experiments') or {}).items():
        settings = dict(settings)
        if figure not in settings.pop('figures', (*GSI_FIGURES, *SOCA_FIGURES)):
            continue
        fixed = sorted(set(settings) & set(LINE_KEYS))
        if fixed:
            raise ValueError(f'plot_config.yaml experiment {name}: {", ".join(fixed)} cannot be '
                             'set; every experiment gets its color, dash pattern and width from '
                             'LINE_STYLE_ORDER (plot_config.py)')
        friendly_names_dict[name] = settings.pop('label', name)
        config_dict['experiment_plot_dict'][name] = {**STYLE_DEFAULTS, **settings}
        if name not in config_dict['experiment_list']:
            config_dict['experiment_list'].append(name)
    add_line_styles(config_dict)
    return config_dict, friendly_names_dict


def line_style(experiment, dark=False):
    """Color and dash pattern of an experiment, the same in every figure.

    The experiment's position in LINE_STYLE_ORDER, followed by the other
    experiments of plot_config.yaml, picks figure_style.line_style.
    """
    order = list(LINE_STYLE_ORDER)
    order += [name for name in (load().get('experiments') or {}) if name not in order]
    if experiment not in order:
        raise KeyError(f'experiment {experiment!r} has no line style: add it to '
                       'LINE_STYLE_ORDER (plot_config.py) or plot_config.yaml')
    return figure_style.line_style(order.index(experiment), dark)


def add_line_styles(config_dict, dark=False):
    """Set LINE_KEYS of every experiment in config_dict['experiment_plot_dict'].

    'color' and 'color2' become the experiment's color, 'ls' and 'ls2' its dash
    pattern (line_style; DARK_LINE_COLORS if ``dark``), and 'lw' the style's
    line width. Returns config_dict, updated in place.
    """
    for name, style in config_dict['experiment_plot_dict'].items():
        line = line_style(name, dark)
        style.update(color=line['color'], color2=line['color'], ls=line['ls'],
                     ls2=line['ls'], lw=figure_style.LINE_WIDTH)
    return config_dict
