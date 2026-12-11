#!/usr/bin/env python

"""Read src/score_plotting/plot_config.yaml: shared experiments and the
stream start/stop dates used by the production figure pipeline.
"""

import os
import pathlib

import yaml

DEFAULT_PATH = pathlib.Path(__file__).resolve().parent.parent / 'plot_config.yaml'

STYLE_DEFAULTS = {'marker': '+', 'ls': '-', 'lw': 0.5, 'ls2': '--', 'zorder': 3}

GSI_FIGURES = ('conv', 'radiance')
SOCA_FIGURES = ('soca',)

def load():
    path = os.environ.get('SCORE_PLOTTING_CONFIG', DEFAULT_PATH)
    with open(path) as f:
        return yaml.safe_load(f) or {}

def stream_names():
    return [str(name) for name in load().get('streams', {})]

def get_stream(stream):
    streams = {str(name): value for name, value in load().get('streams', {}).items()}
    if stream not in streams:
        raise KeyError(f'stream {stream!r} not in plot_config.yaml; '
                       f'choose from {list(streams)}')
    return streams[stream]

def _timestamp(value, default_time):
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
    """Append experiments from plot_config.yaml to a module's config()."""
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
