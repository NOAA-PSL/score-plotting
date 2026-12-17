#!/usr/bin/env python

"""Read src/score_plotting/plot_config.yaml: shared experiments and the
stream start/stop dates used by the production figure pipeline.
"""

import os
import pathlib

import yaml

DEFAULT_PATH = pathlib.Path(__file__).resolve().parent.parent / 'plot_config.yaml'

STYLE_DEFAULTS = {'marker': '+', 'ls': '-', 'lw': 0.5, 'ls2': '--', 'zorder': 3}

# Experiment colors that are too dark for the dark theme (--dark_theme), and
# their replacements there: NOAA dark blue (GDAS), NOAA Fisheries deep coral
# (CFSR), black (scout-atm) and CU dark gray (scout-2-osst, SFS). With the other
# experiment colors, any two differ by CIE76 dE >= 20 for normal vision and
# every color-vision deficiency, also from the dark background
# (tests/test_plot_config.py).
DARK_THEME_COLORS = {'#003087': '#FFFFFF', '#901200': '#B1DC6B', '#000000': '#B500FF',
                     '#565A5C': '#97FF00'}

# Scalar GSI time series distinguish runs that share a historical color.
# Keep that historical palette for pressure-bin, seasonal and ocean figures.
GSI_TIMESERIES_COLORS = {
    '3dvar_coupledreanl_scoutrun_v1_test1': ('#410F46', '#64FFB4'),
    '3dvar_coupledreanl_scoutrun_v2_osst': ('#1E6441', '#97FF00'),
    '3dvar_coupledreanl_scoutrun_sfsv3': ('#9173FF', '#A0415F'),
}

GSI_FIGURES = ('conv', 'radiance')
SOCA_FIGURES = ('soca',)
OBS_USAGE_FIGURES = ('obs_usage',)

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
    ('conv', 'radiance', 'soca' or 'obs_usage').

    The stream's optional 'soca' or 'obs_usage' block overrides start and stop
    for that figure type.
    """
    entry = dict(get_stream(stream))
    if figure in SOCA_FIGURES:
        entry.update(entry.get('soca') or {})
        default_time = '12:00:00'
    elif figure in OBS_USAGE_FIGURES:
        override = entry.get('obs_usage') or {}
        entry.update({key: override[key] for key in ('start', 'stop') if key in override})
        default_time = '00:00:00'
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
    then color2 = color, then any style keys given in the YAML.
    Returns (config_dict, friendly_names_dict), updated in place.
    """
    if figure in GSI_FIGURES:
        for name, colors in GSI_TIMESERIES_COLORS.items():
            if name in config_dict['experiment_plot_dict']:
                config_dict['experiment_plot_dict'][name]['timeseries_colors'] = colors
    for name, settings in (load().get('experiments') or {}).items():
        settings = dict(settings)
        if figure not in settings.pop('figures', (*GSI_FIGURES, *SOCA_FIGURES)):
            continue
        friendly_names_dict[name] = settings.pop('label', name)
        style = {**STYLE_DEFAULTS, 'color2': settings.get('color'), **settings}
        config_dict['experiment_plot_dict'][name] = style
        if name not in config_dict['experiment_list']:
            config_dict['experiment_list'].append(name)
    return config_dict, friendly_names_dict


def gsi_timeseries_color(style, dark=False):
    """Scalar GSI line color, with explicit YAML styles taking precedence."""
    colors = style.get('timeseries_colors')
    return colors[int(dark)] if colors else style['color']


def use_dark_theme_colors(config_dict):
    """Replace the experiment colors of DARK_THEME_COLORS ('color' and 'color2' of
    config_dict['experiment_plot_dict']) for the dark theme. Returns config_dict."""
    for style in config_dict['experiment_plot_dict'].values():
        for key in ('color', 'color2'):
            if key in style:
                style[key] = DARK_THEME_COLORS.get(str(style[key]).upper(), style[key])
    return config_dict
