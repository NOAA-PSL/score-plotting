"""plot_config.yaml: stream dates, experiment registration, and the plot_stream runner."""

import sys
from datetime import datetime

from matplotlib.colors import to_hex
import pytest

from score_plotting.core_scripts import figure_style, plot_config, plot_stream
from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs as conv
from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs_scout_v2 as conv_v2
from score_plotting.core_scripts import plot_gsi_radiance_fit_to_obs as radiance
from score_plotting.core_scripts import plot_soca_diags_fit_to_obs as soca

TEST_YAML = """
experiments:
  new_expt:
    label: new-label
    color: '#123456'
  conv_only_expt:
    label: conv-only
    color: red
    lw: 2.0
    figures: [conv]
streams:
  s1:
    start: '2000-01-01'
    stop: '2001-01-01 06:00:00'
    soca: {stop: '2002-01-01'}
  s2:
    start: '2003-01-01'
    stop: '2004-01-01'
    conv_pressure_bin_experiments: [new_expt, cfsr]
"""


@pytest.fixture
def test_config(tmp_path, monkeypatch):
    path = tmp_path / 'plot_config.yaml'
    path.write_text(TEST_YAML)
    monkeypatch.setenv('SCORE_PLOTTING_CONFIG', str(path))
    monkeypatch.setattr(sys, 'argv', ['prog', str(tmp_path)])


def test_stream_dates_default_times_and_soca_override(test_config):
    assert plot_config.stream_names() == ['s1', 's2']
    assert plot_config.stream_dates('s1', 'conv') == ('2000-01-01 00:00:00', '2001-01-01 06:00:00')
    assert plot_config.stream_dates('s1', 'radiance') == ('2000-01-01 00:00:00',
                                                          '2001-01-01 06:00:00')
    assert plot_config.stream_dates('s1', 'soca') == ('2000-01-01 12:00:00', '2002-01-01 12:00:00')


def test_unknown_stream_lists_the_streams(test_config):
    with pytest.raises(KeyError, match="s1', 's2"):
        plot_config.stream_dates('nope', 'conv')


@pytest.mark.parametrize('module, figure', [(conv, 'conv'), (radiance, 'radiance'), (soca, 'soca')])
def test_yaml_experiments_added_to_each_figure_config(test_config, module, figure):
    config_dict, names = module.config()
    assert config_dict['experiment_list'].count('new_expt') == 1
    assert names['new_expt'] == 'new-label'
    style = config_dict['experiment_plot_dict']['new_expt']
    assert style['color'] == style['color2'] == '#123456'
    assert {'marker', 'ls', 'lw', 'ls2', 'zorder'} <= set(style)
    assert ('conv_only_expt' in config_dict['experiment_list']) == (figure == 'conv')
    config_dict, _ = plot_config.add_experiments(config_dict, names, figure)
    assert config_dict['experiment_list'].count('new_expt') == 1


def test_conv_only_style_override(test_config):
    style = conv.config()[0]['experiment_plot_dict']['conv_only_expt']
    assert (style['lw'], style['color2']) == (2.0, 'red')


def test_plot_stream_passes_only_figure_arguments_on(test_config, monkeypatch):
    seen = {}
    monkeypatch.setattr(conv_v2, 'run', lambda **kw: seen.update(kw, args=conv.parse_arguments()))
    monkeypatch.setattr(sys, 'argv', ['plot_stream', 'conv', 's2', '--gsi_stage', '2', '/out'])
    plot_stream.main()
    assert seen['args'].gsi_stage == 2 and seen['args'].figure_output_path == '/out'
    assert seen['experiment_list'] == ['new_expt', 'cfsr']
    assert (seen['start_date'], seen['stop_date']) == ('2003-01-01 00:00:00',
                                                       '2004-01-01 00:00:00')


def test_plot_stream_list(test_config, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['plot_stream', 'list'])
    plot_stream.main()
    assert capsys.readouterr().out.split() == ['s1', 's2']


def test_production_config_is_valid(monkeypatch):
    """The real plot_config.yaml: every stream has start < stop for every figure type."""
    monkeypatch.delenv('SCORE_PLOTTING_CONFIG', raising=False)
    config = plot_config.load()
    for name, settings in config['experiments'].items():
        assert settings.get('label') and settings.get('color'), name
    for stream in plot_config.stream_names():
        for figure in ('conv', 'radiance', 'soca'):
            start, stop = (datetime.strptime(d, '%Y-%m-%d %H:%M:%S')
                           for d in plot_config.stream_dates(stream, figure))
            assert start < stop, (stream, figure)


VISION = (None, 'protanopia', 'deuteranopia', 'tritanopia')


def plotted_colors(module, dark=False):
    """Colors of the experiments a figure plots by default, by experiment."""
    config_dict = module.config()[0]
    if dark:
        plot_config.use_dark_theme_colors(config_dict)
    styles = config_dict['experiment_plot_dict']
    return {name: str(styles[name]['color']).upper() for name in config_dict['experiment_list']}


@pytest.fixture
def production_config(tmp_path, monkeypatch):
    monkeypatch.delenv('SCORE_PLOTTING_CONFIG', raising=False)
    monkeypatch.setattr(sys, 'argv', ['prog', str(tmp_path)])


@pytest.mark.parametrize('module', [conv, radiance, soca])
def test_experiment_colors_are_accessible(production_config, module):
    light = sorted(set(plotted_colors(module).values()))
    assert min(figure_style.contrast_ratio(c) for c in light) >= 3
    assert min(figure_style.min_color_difference(light, v) for v in VISION) >= 20
    dark = sorted(set(plotted_colors(module, dark=True).values()))
    assert min(figure_style.contrast_ratio(c, figure_style.BACKGROUND) for c in dark) >= 3
    assert min(figure_style.min_color_difference([*dark, figure_style.BACKGROUND], v)
               for v in VISION) >= 20


def test_each_experiment_has_one_color_in_every_figure(production_config):
    colors = {}
    for module in (conv, radiance, soca):
        for name, color in plotted_colors(module).items():
            colors.setdefault(name, set()).add(color)
    assert {name: c for name, c in colors.items() if len(c) > 1} == {}


@pytest.mark.parametrize('dark', [False, True])
def test_gsi_time_series_palette_keeps_distinct_experiment_identities(production_config, dark):
    palettes = []
    for module in (conv, radiance):
        cfg, names = module.config()
        if dark:
            plot_config.use_dark_theme_colors(cfg)
        colors = {names[e]: to_hex(plot_config.gsi_timeseries_color(cfg['experiment_plot_dict'][e], dark))
                  for e in cfg['experiment_list']}
        assert len(set(colors.values())) == len(colors), colors
        bg = figure_style.BACKGROUND if dark else '#FFFFFF'
        assert min(figure_style.contrast_ratio(c, bg) for c in colors.values()) >= 3
        for pair in [('scout-1', 'scout-2'), ('scout-2-osst', 'SFSv0.3'),
                     ('scout-atm', 'scout-2-osst')]:
            pair_colors = [colors[e] for e in pair]
            assert min(figure_style.min_color_difference(pair_colors, v) for v in VISION) >= 20
            a, b = figure_style.lightness(pair_colors)
            assert abs(a - b) >= 18  # preserve luminance separation in grayscale
        palettes.append(colors)
    assert palettes[0] == palettes[1]


def test_cfsr_and_gdas_have_their_own_colors(production_config):
    for module in (conv, radiance):
        for dark in (False, True):
            colors = plotted_colors(module, dark)
            assert colors['cfsr'] != colors['GDAS']
