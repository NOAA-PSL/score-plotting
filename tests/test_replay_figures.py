"""Replay file-count and increment time series, innovation-statistics profiles and GSI
statistics comparisons: drawn at AMS widths and saved with captions, from fake score-db
records."""

import importlib
import inspect
import itertools
import pathlib
import sys
import types
from collections import namedtuple
from datetime import datetime
from fnmatch import fnmatch

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection

from score_plotting.core_scripts import figure_style, gsistats_timeseries

START, END = '2020-01-01 00:00:00', '2020-03-01 00:00:00'
VISIONS = (None, 'protanopia', 'deuteranopia', 'tritanopia')
CYCLES = pd.date_range('2020-01-01', '2020-02-29 18:00', freq='6h')
CREATED = datetime(2026, 1, 1)
AMS = figure_style.WIDTHS['ams']


def load(module, monkeypatch, tmp_path, *options):
    """The module, with the command line of a cron run (output directory and options)."""
    monkeypatch.setattr(sys, 'argv', [f'{module}.py', str(tmp_path), *options])
    return importlib.import_module(f'score_plotting.core_scripts.{module}')


def fake_request(records):
    """Stand-in for a score-db request class whose submit() returns ``records``."""
    class Request:
        def __init__(self, request_dict):
            self.request_dict = request_dict

        def submit(self):
            return types.SimpleNamespace(details={'records': records(self.request_dict)})
    return Request


def control(work_dir, fig_base_fn, stat_group, name='replay_stream6', label='increment',
            color='#0085CA'):
    return {'date_range': {'datetime_str': '%Y-%m-%d %H:%M:%S', 'start': START, 'end': END},
            'experiments': [{'graph_color': color, 'graph_label': label, 'name': name,
                             'wallclock_start': '2023-07-24 20:29:23'}],
            'fig_base_fn': fig_base_fn, 'stat_groups': [stat_group], 'work_dir': str(work_dir)}


@pytest.fixture(autouse=True)
def date_range(monkeypatch):
    """score_db.time_utils is a stand-in (tests/conftest.py): give the requests a DateRange."""
    from score_plotting.core_scripts import plot_innov_stats
    monkeypatch.setattr(plot_innov_stats, 'DateRange', namedtuple('DateRange', ['start', 'end']))


@pytest.fixture
def saved(monkeypatch):
    """Figures passed to figure_style.save_figure, by file name."""
    monkeypatch.setenv('SCORE_FIGURE_FORMATS', 'png')
    captured = {}
    save_figure = figure_style.save_figure

    def capture(fig, path, caption, **kwargs):
        captured[pathlib.Path(path).name] = types.SimpleNamespace(
            fig=fig, ax=fig.axes[0], size=tuple(fig.get_size_inches()), caption=caption,
            kwargs=kwargs)
        return save_figure(fig, path, caption, **kwargs)

    monkeypatch.setattr(figure_style, 'save_figure', capture)
    return captured


def hour_marker_colors(ax):
    """Marker color of each cycle hour in the legend."""
    return {c.get_label(): mcolors.to_hex(c.get_edgecolor()[0]) for c in ax.collections
            if isinstance(c, PathCollection) and not c.get_label().startswith('_')}


@pytest.mark.parametrize('dark', [False, True])
def test_file_counts(monkeypatch, tmp_path, saved, dark):
    pfc = load('plot_file_counts', monkeypatch, tmp_path, *(['--dark_theme'] if dark else []))
    counts = pd.DataFrame({'cycle': CYCLES, 'created_at': CREATED,
                           'count': np.tile([31, 74, 31, 29], len(CYCLES) // 4)})
    monkeypatch.setattr(pfc, 'ExptFileCountRequest', fake_request(lambda request: counts))
    plot_control = control(tmp_path, 'files', {'metrics': ['count'],
                                               'stat_group_frmt_str': 'file_{metric}'},
                           label='Number of files')
    # format_figure takes the time axis limits from the plot_control_dict of __main__
    monkeypatch.setattr(pfc, 'plot_control_dict', plot_control, raising=False)
    pfc.PlotFileCountRequest(plot_control).submit()

    figure = saved['files_count.png']
    assert figure.size == pytest.approx((AMS['full'], pfc.FIGURE_HEIGHT))
    assert figure_style.is_dark(figure.fig) == dark
    cycle_colors = pfc.DARK_CYCLE_COLORS if dark else pfc.CYCLE_COLORS
    assert hour_marker_colors(figure.ax) == {
        f'{hour}Z': color.lower() for hour, color in cycle_colors.items()}
    assert figure.ax.get_title(loc='left') == 'Number of files (replay_stream6)'
    assert figure.caption.summary == ('Number of files (replay_stream6) for each cycle from '
                                      '2020-01-01 00 UTC to 2020-03-01 00 UTC.')
    for suffix in ('png', 'txt'):
        assert (tmp_path / 'replay_stream6' / f'files_count.{suffix}').is_file()


def test_increments(monkeypatch, tmp_path, saved):
    pin = load('plot_increments', monkeypatch, tmp_path)
    units = {'pt_inc': 'C', 'u_inc_atm': 'm/s'}

    def records(request):
        metric = request['params']['filters']['metric_types']['name']['exact'][0]
        return pd.DataFrame({'time_valid': CYCLES, 'created_at': CREATED,
                             'value': np.sin(np.arange(len(CYCLES)) / 10.),
                             'metric_unit': units[metric.split('_', 1)[1]]})

    monkeypatch.setattr(pin, 'ExptMetricRequest', fake_request(records))
    plot_control = control(tmp_path, 'increment', {
        'stats': ['mean'], 'metrics': list(units),
        'stat_group_frmt_str': 'metric_type_{stat}_{metric}'}, name='ufs_replay_ext')
    monkeypatch.setattr(pin, 'plot_control_dict', plot_control, raising=False)
    pin.PlotIncrementRequest(plot_control).submit()

    figure = saved['increment_mean_pt_inc.png']
    assert figure.size == pytest.approx((AMS['full'], pin.FIGURE_HEIGHT))
    assert figure.kwargs == {'allow_title': True, 'statistics': True}
    zero_line, mean_line = figure.ax.get_lines()
    # the running mean in the experiment's graph_color; line styles as before figure_style:
    # a solid 1.5-pt running mean and a 0.75-pt black zero line
    assert (mean_line.get_label(), mean_line.get_color(), mean_line.get_linestyle(),
            mean_line.get_linewidth(), mean_line.get_alpha()) == ('8 day SMA', '#0085CA', '-',
                                                                  1.5, 0.9)
    assert (zero_line.get_color(), zero_line.get_linewidth()) == ('black', 0.75)
    assert figure.ax.get_ylabel() == 'Potential temperature increment (°C)'
    assert figure.fig._suptitle.get_text() == pin.UFS_REPLAY_BUCKET
    assert figure.caption.statistics == (
        'The 8 day SMA line is the centered 8-day simple moving average (running mean) of the '
        'values, drawn where its window holds at least 8 values.')
    assert saved['increment_mean_u_inc_atm.png'].ax.get_ylabel() == 'Speed increment (m s$^{-1}$)'
    caption = (tmp_path / 'ufs_replay_ext' / 'increment_mean_pt_inc.txt').read_text()
    assert caption.startswith('Global mean ocean potential temperature increment of '
                              'noaa-ufs-gefsv13replay-pds for each cycle from 2020-01-01 00 UTC')


def test_innov_stats_profiles(monkeypatch, tmp_path, saved):
    pis = load('plot_innov_stats', monkeypatch, tmp_path)
    levels = [850., 700., 500., 300.]

    def records(request):
        name = request['params']['filters']['experiment']['expt_name']
        offset = {'expt_a': 0.0, 'expt_b': 0.5}[name]
        return pd.DataFrame([dict(expt_name=name, elevation=p, region=r, value=offset + v,
                                  time_valid=t)
                             for t in CYCLES[:8] for r in ('global', 'tropics')
                             for p in levels for v in (-0.2, 0.2)])

    monkeypatch.setattr(pis, 'ExptMetricRequest', fake_request(records))
    config = control(tmp_path, 'innov', {'metrics': ['temperature'], 'stats': ['bias'],
                                         'regions': ['global', 'tropics'],
                                         'elevation_unit': 'plevs',
                                         'stat_group_frmt_str': 'innov_stats_{metric}_{stat}'})
    config['experiments'] = [{'name': name, 'wallclock_start': '2023-01-01 00:00:00',
                              'graph_color': color, 'graph_label': name.upper()}
                             for name, color in (('expt_a', 'red'), ('expt_b', 'blue'))]
    pis.PlotInnovStatsRequest(config).submit()

    figure = saved['innov__temperature_bias_tropics__20200101T00Z_to_20200301T00Z.png']
    assert figure.size == pytest.approx((AMS['double'], pis.FIGURE_HEIGHT))
    lines = figure.ax.get_lines()
    # as before figure_style: each experiment's graph_color, solid 1.5-pt lines
    assert [(line.get_label(), line.get_color(), line.get_linestyle(), line.get_linewidth())
            for line in lines] == [('EXPT_A', 'red', '-', 1.5), ('EXPT_B', 'blue', '-', 1.5)]
    assert list(lines[1].get_xdata()) == pytest.approx([0.5] * len(levels))
    assert figure.caption.summary == (
        'Tropics Region Innovation Statistics: first-guess temperature bias by pressure level '
        'for each experiment, 2020-01-01 00 UTC to 2020-03-01 00 UTC.')
    assert 'mean, at each pressure level' in figure.caption.statistics
    assert (tmp_path / 'innov__temperature_bias_global__20200101T00Z_to_20200301T00Z.txt'
            ).is_file()


EXPERIMENTS = ['NASA_GEOSIT_GSISTATS', 'scout_run_v1']
STD, BIAS = 'std_GSIstage_1', 'bias_post_corr_GSIstage_1'
# default color_list: one [std, bias] pair of colors per experiment
SINGLE = ['#FC3D21', '#000000']  # one color per experiment for a single statistic


@pytest.fixture
def gsi_db(monkeypatch):
    """GSI radiance statistics of AMSU-A channels 1-3 on NOAA-18, served for any request."""
    records = pd.DataFrame([
        dict(expt_name=expt, metric_name=f'amsua_{stat}', metric_instrument_name='amsua',
             sat_short_name='n18', time_valid=t, created_at=CREATED,
             array_index_values=[1, 2, 3], value=[base + 0.1 * i + 0.01 * ch for ch in (1, 2, 3)])
        for i, expt in enumerate(EXPERIMENTS) for stat, base in ((STD, 0.3), (BIAS, 0.0))
        for t in CYCLES[:40]])

    def handle_request(request_dict):
        filters = request_dict['params']['filters']
        names = filters['experiment']['experiment_name']['exact']
        patterns = [p.replace('%', '*') for p in filters['array_metric_types']['name']['exact']]
        selected = records[records.expt_name.isin(names) & records.metric_name.map(
            lambda name: any(fnmatch(name, p) for p in patterns))]
        return types.SimpleNamespace(details={'records': selected.copy()})

    monkeypatch.setattr(gsistats_timeseries.score_db_base, 'handle_request', handle_request,
                        raising=False)


@pytest.mark.parametrize(('multi_stat', 'per_channel', 'files'), [
    (True, True, [f'n18_amsua_ch{ch}_comparison_{STD}_{BIAS}.png' for ch in (1, 2)]),
    (True, False, [f'n18_amsua_comparison_{STD}_{BIAS}.png']),
    (False, True, [f'{STD}_n18_amsua_{ch}_comparison.png' for ch in (1, 2)]),
    (False, False, [f'{STD}_n18_amsua_comparison.png']),
])
def test_gsistats_comparisons(gsi_db, saved, tmp_path, multi_stat, per_channel, files):
    from score_plotting.core_scripts import gsistats_plot_utils as gpu

    # one statistic: one color per experiment (the default pairs are for multi_stat)
    colors = {} if multi_stat else {'color_list': SINGLE}
    gpu.run_line_plot(multi_stat=multi_stat, per_channel=per_channel,
                      experiment_list=EXPERIMENTS,
                      array_metrics_list=['amsua_std_%', 'amsua_bias_post_corr_GSIstage_%'][
                          :2 if multi_stat else 1],
                      channel_list=[1, 2], start_date=START, stop_date=END,
                      output_directory=str(tmp_path), **colors)

    assert sorted(saved) == sorted(files)
    for name in files:
        figure = saved[name]
        lines = figure.ax.get_lines()
        # as before figure_style: the color_list colors (per channel: experiment, then
        # statistic; one statistic: experiment, then channel), every line solid and 1.5 pt
        if multi_stat:
            pairs = gsi_default_colors()
            expected = [pairs[i][j] for i in range(2) for j in range(2)] * (len(lines) // 4)
        else:
            expected = [c for c in SINGLE for _ in range(len(lines) // 2)]
        assert [line.get_color() for line in lines] == expected
        assert {(line.get_linestyle(), line.get_linewidth(), line.get_alpha())
                for line in lines} == {('-', 1.5, 0.6)}
        assert figure.ax.get_legend().get_frame_on()
        assert figure.size == pytest.approx((AMS['full'], gpu.FIGURE_HEIGHT))
        assert figure.caption.data.startswith('Experiments: NASA GEOS-IT, NOAA Scout Run.')
        assert figure.caption.summary.endswith(', 2020-01-01 to 2020-01-10.')
        assert (tmp_path / name).with_suffix('.txt').is_file()


def test_gsistats_figure_grows_to_fit_a_long_legend(saved, tmp_path):
    from score_plotting.core_scripts import gsistats_plot_utils as gpu

    fig = figure_style.new_figure(gpu.FIGURE_WIDTH, gpu.FIGURE_HEIGHT)
    for i in range(24):  # e.g. 6 channels of 2 statistics of 2 experiments
        gpu.plt.plot(CYCLES[:3], [0, 1, 2], label=f'line {i}', **gpu.SERIES_STYLE)
    gpu.save_comparison(fig, tmp_path / 'long.png', 'Title', 'Values', 'Lines', EXPERIMENTS)

    figure = saved['long.png']
    assert figure.size[1] > gpu.FIGURE_HEIGHT
    FigureCanvasAgg(fig).draw()  # lay the closed figure out again
    legend, axes = figure.ax.get_legend().get_window_extent(), figure.ax.bbox
    assert axes.y0 <= legend.y0 and legend.y1 <= axes.y1


def gsi_default_colors():
    """Default color_list of gsistats_plot_utils.run_line_plot: [std, bias] per experiment."""
    from score_plotting.core_scripts import gsistats_plot_utils as gpu
    return inspect.signature(gpu.run_line_plot).parameters['color_list'].default


def drawn(color, alpha, background='#FFFFFF'):
    """``color`` as drawn at ``alpha`` over ``background``."""
    c, b = np.array(mcolors.to_rgb(color)), np.array(mcolors.to_rgb(background))
    return tuple(alpha * c + (1 - alpha) * b)


def colors_shown_together(monkeypatch, tmp_path):
    """Default colors drawn together in each figure: (background, {label: (color, alpha)})."""
    pfc = load('plot_file_counts', monkeypatch, tmp_path)
    pin = load('plot_increments', monkeypatch, tmp_path)
    assert (pfc.CYCLE_COLORS, pfc.DARK_CYCLE_COLORS, pfc.DARK_THEME_COLORS) == (
        pin.CYCLE_COLORS, pin.DARK_CYCLE_COLORS, pin.DARK_THEME_COLORS)
    (geos_std, geos_bias), (scout_std, scout_bias) = gsi_default_colors()
    replay = pin.plot_control_dict_ext['experiments'][0]['graph_color']
    scout = pfc.plot_control_dict_weakly_coupled_scout['experiments'][0]['graph_color']

    def dark(color):
        return pin.DARK_THEME_COLORS.get(mcolors.to_hex(color).upper(), color)

    def hours(colors):  # markers, drawn at alpha 0.9
        return {f'{hour}Z': (color, 0.9) for hour, color in colors.items()}

    white, background = '#FFFFFF', figure_style.BACKGROUND
    return {
        'GSI comparison': (white, {'GEOS-IT std': (geos_std, 0.6),
                                   'GEOS-IT bias': (geos_bias, 0.6),
                                   'scout-atm std': (scout_std, 0.6),
                                   'scout-atm bias': (scout_bias, 0.6)}),
        # Replay increments (Replay file counts show a subset: no zero line)
        'Replay': (white, {**hours(pin.CYCLE_COLORS), 'Replay': (replay, 0.9),
                           'zero line': ('black', 1.0)}),
        'Replay, dark': (background, {**hours(pin.DARK_CYCLE_COLORS),
                                      'Replay': (dark(replay), 0.9),
                                      'zero line': ('#A2A4A3', 1.0)}),
        'scout run file counts': (white, {**hours(pfc.CYCLE_COLORS), 'scout': (scout, 0.9)}),
        'scout run file counts, dark': (background, {**hours(pfc.DARK_CYCLE_COLORS),
                                                     'scout': (dark(scout), 0.9)}),
    }


def test_default_colors_shown_together_differ(monkeypatch, tmp_path):
    """Any two differ by CIE76 dE >= 20, as drawn and undiluted, for normal vision and
    protanopia, deuteranopia and tritanopia."""
    close = []
    for figure, (background, colors) in colors_shown_together(monkeypatch, tmp_path).items():
        for (a, (color_a, alpha_a)), (b, (color_b, alpha_b)) in itertools.combinations(
                colors.items(), 2):
            for alphas in ((alpha_a, alpha_b), (1.0, 1.0)):
                pair = [drawn(color_a, alphas[0], background),
                        drawn(color_b, alphas[1], background)]
                if min(figure_style.min_color_difference(pair, v) for v in VISIONS) < 20:
                    close.append((figure, a, b, alphas))
    assert close == []


def test_default_colors_have_contrast(monkeypatch, tmp_path):
    """Every color has at least 3:1 contrast on its background as drawn (with its alpha)."""
    low = {}
    for figure, (background, colors) in colors_shown_together(monkeypatch, tmp_path).items():
        for label, (color, alpha) in colors.items():
            ratio = figure_style.contrast_ratio(drawn(color, alpha, background), background)
            if ratio < 3:
                low[figure, label] = round(ratio, 1)
    # except GEOS-IT's NASA red, fixed in every figure (plot_config): at the comparison
    # lines' alpha of 0.6 it has 2.3:1 on white
    assert low == {('GSI comparison', 'GEOS-IT std'): 2.3}
