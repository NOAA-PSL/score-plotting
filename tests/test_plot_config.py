"""plot_config.yaml: stream dates, experiment registration, and the plot_stream runner."""

import sys
from datetime import datetime

import pytest

from score_plotting.core_scripts import plot_config, plot_stream
from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs as conv
from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs_scout_v2 as conv_v2
from score_plotting.core_scripts import plot_gsi_radiance_fit_to_obs as radiance
from score_plotting.core_scripts import plot_soca_diags_fit_to_obs as soca

TEST_YAML = """
experiments:
  new_expt:
    label: new-label
  conv_only_expt:
    label: conv-only
    zorder: 5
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
    assert style['color'] == style['color2'] == plot_config.line_style('new_expt')['color']
    assert {'marker', 'ls', 'lw', 'ls2', 'zorder'} <= set(style)
    assert ('conv_only_expt' in config_dict['experiment_list']) == (figure == 'conv')
    config_dict, _ = plot_config.add_experiments(config_dict, names, figure)
    assert config_dict['experiment_list'].count('new_expt') == 1


def test_conv_only_style_override(test_config):
    style = conv.config()[0]['experiment_plot_dict']['conv_only_expt']
    assert style['zorder'] == 5


@pytest.mark.parametrize('module', [conv, radiance, soca])
def test_every_experiment_has_its_own_line_style_in_every_figure(test_config, module):
    styles = module.config()[0]['experiment_plot_dict']
    pairs = {name: (s['color'], str(s['ls'])) for name, s in styles.items()}
    assert len(set(pairs.values())) == len(pairs)
    for name, pair in pairs.items():
        assert pair == (plot_config.line_style(name)['color'], str(plot_config.line_style(name)['ls']))


def test_yaml_cannot_set_line_styles(test_config, tmp_path, monkeypatch):
    path = tmp_path / 'colored.yaml'
    path.write_text("experiments:\n  x:\n    label: x\n    color: red\n")
    monkeypatch.setenv('SCORE_PLOTTING_CONFIG', str(path))
    with pytest.raises(ValueError, match='LINE_STYLE_ORDER'):
        soca.config()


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
        assert settings.get('label'), name
        assert plot_config.line_style(name), name
    for stream in plot_config.stream_names():
        for figure in ('conv', 'radiance', 'soca'):
            start, stop = (datetime.strptime(d, '%Y-%m-%d %H:%M:%S')
                           for d in plot_config.stream_dates(stream, figure))
            assert start < stop, (stream, figure)
