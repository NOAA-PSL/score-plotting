"""GSI conventional fit-to-obs figures (plot_gsi_conv_fit_to_obs), using fake score-db records."""

import sys
import types
from collections import namedtuple
from datetime import datetime

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest

from score_plotting.core_scripts import gsistats_conv_timeseries
from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs as conv

Scalar = namedtuple('Scalar', ['expt_name', 'ensemble_member', 'name', 'usage', 'time_valid',
                               'created_at', 'metric_instrument_name', 'metric_unit',
                               'metric_long_name', 'metric_obs_platform', 'value'])
Array = namedtuple('Array', ['expt_name', 'ensemble_member', 'metric_name', 'assimilated', 'usage',
                             'time_valid', 'created_at', 'metric_instrument_name', 'metric_unit',
                             'metric_long_name', 'metric_obs_platform', 'array_coord_labels',
                             'array_index_values', 'value'])

SCOUT, CFSR = '3dvar_coupledreanl_scoutrun_v2', 'cfsr'
DB_NAME = 'score_internal_db'
CREATED = datetime(2026, 1, 1)
# GSI fit-file layers (hPa): 1200-1000 hPa, ..., 100-50 hPa, then the whole column (2000-0 hPa)
PLEV_BOT = [1200., 1000., 900., 800., 600., 400., 300., 250., 200., 150., 100., 2000.]
PLEV_TOP = [1000., 900., 800., 600., 400., 300., 250., 200., 150., 100., 50., 0.]
LINE_START, LINE_STOP = '2020-01-01 00:00:00', '2020-02-29 23:59:59'
SEASON_START, SEASON_STOP = '2018-12-01 00:00:00', '2023-11-30 23:59:59'


def cycles(start, stop, hours):
    return list(pd.date_range(start, stop, freq=f'{hours}h').to_pydatetime())


class FakeDB:
    """Records served by a stand-in for score_db_base.handle_request (expt_metrics and
    expt_array_metrics GET requests)."""

    def __init__(self, seed=0):
        self.scalar, self.array = [], []
        self.rng = np.random.default_rng(seed)

    def add(self, expt, variable, obs_type, instrument, platform, times, bias, rms, count,
            unit='K', long_name='fit of temperature data', array=False, stage=1):
        layers = len(PLEV_BOT) if array else 1
        for t in times:
            noise = self.rng.normal(0., 0.2, size=(3, layers))
            stats = {'bias': bias + noise[0], 'rms': rms + noise[1],
                     'count': np.maximum(count * (1. + noise[2]), 0.).round()}
            for stat, values in stats.items():
                name = f'{stat}_{variable}_{obs_type}_GSIstage_{stage}'
                metric_unit = None if stat == 'count' else unit
                if array:
                    self.array.append(Array(expt, None, name, True, 'asm', t, CREATED, instrument,
                                            metric_unit, long_name, platform,
                                            ['plev_bot', 'plev_top'], [PLEV_BOT, PLEV_TOP],
                                            [float(v) for v in values]))
                else:
                    self.scalar.append(Scalar(expt, None, name, 'asm', t, CREATED, instrument,
                                              metric_unit, long_name, platform, float(values[0])))

    def handle_request(self, request_dict):
        f = request_dict['params']['filters']
        t0, t1 = pd.Timestamp(f['time_valid']['from']), pd.Timestamp(f['time_valid']['to'])
        if request_dict['db_request_name'] == 'expt_array_metrics':
            expts, names = f['experiment']['experiment_name']['exact'], f['array_metric_types']
            recs = [r for r in self.array if r.expt_name in expts
                    and r.metric_name in names['name']['exact'] and t0 <= r.time_valid <= t1]
            columns = Array._fields
        else:
            expts, names = f['experiment']['name']['exact'], f['metric_types']
            recs = [r for r in self.scalar if r.expt_name in expts
                    and r.name in names['name']['exact'] and t0 <= r.time_valid <= t1]
            columns = Scalar._fields
        return types.SimpleNamespace(details={'records': pd.DataFrame(recs, columns=columns)})


@pytest.fixture
def db(monkeypatch, tmp_path):
    fake = FakeDB()
    # score_db_base is a test stand-in (tests/conftest.py); create the attribute for this test
    monkeypatch.setattr(gsistats_conv_timeseries.score_db_base, 'handle_request',
                        fake.handle_request, raising=False)
    monkeypatch.setenv('SCORE_POSTGRESQL_DB_NAME', DB_NAME)
    monkeypatch.setattr(sys, 'argv', ['plot_gsi_conv_fit_to_obs.py', str(tmp_path)])
    return fake


@pytest.fixture
def figures(monkeypatch):
    """Size, title, caption and panels of every saved figure, by file name."""
    captured = {}
    save_figure = conv.figure_style.save_figure
    monkeypatch.setenv('SCORE_FIGURE_FORMATS', 'png')

    def capture(fig, path, caption, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panels = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        meshes = [ax.collections[0] for ax in panels
                  if ax.collections and getattr(ax.collections[0], 'colorbar', None)]
        width, height = fig.get_size_inches()
        box = fig.get_tightbbox(renderer)
        title = fig._suptitle.get_window_extent(renderer)
        captured[str(path).rsplit('/', 1)[-1]] = dict(
            size=(width, height), title=fig.get_suptitle(), caption=caption.body(), fig=fig,
            facecolor=mcolors.to_hex(fig.get_facecolor()),
            labels=[t.get_text() for ax in panels for t in ax.texts],
            panel_titles=[ax.get_title(loc='left') for ax in panels],
            colorbars=[(m.colorbar.ax.get_ylabel(), m.colorbar.extend, m.get_cmap().name,
                        m.norm.vmin, m.norm.vmax, float(np.nanmean(m.get_array())))
                       for m in meshes],
            # nothing cut off at the figure edges, no colorbar label longer than its colorbar
            inside=(box.x0 > -0.01 and box.y0 > -0.01 and box.x1 < width + 0.01
                    and box.y1 < height + 0.01),
            title_clear=not any(title.overlaps(artist.get_tightbbox(renderer))
                                for artist in [*fig.legends, *fig.axes]),
            long_colorbar_labels=[
                m.colorbar.ax.get_ylabel() for m in meshes
                if m.colorbar.ax.yaxis.label.get_window_extent(renderer).height
                > m.colorbar.ax.get_window_extent(renderer).height],
            hatches=[p.get_hatch() for ax in panels for p in ax.patches if p.get_hatch()])
        return save_figure(fig, path, caption, **kwargs)

    monkeypatch.setattr(conv.figure_style, 'save_figure', capture)
    return captured


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_line_figure_keeps_the_experiment_line_styles_at_full_width(db, figures, monkeypatch,
                                                                    tmp_path, theme):
    if theme == 'dark':
        monkeypatch.setattr(sys, 'argv', [*sys.argv, '--dark_theme'])
    times = cycles(LINE_START, LINE_STOP, 6)
    for expt, bias in ((SCOUT, 0.3), (CFSR, -0.2)):
        for obs_type, instrument, platform in ((120, 'rawinsonde', 'ADPUPA'),
                                               (181, 'synop', 'ADPSFC')):
            db.add(expt, 'fit_psfc_data', obs_type, instrument, platform, times, bias, 1.2,
                   4000., unit='mb', long_name='fit of surface pressure data')
    conv.prun(experiment_list=[SCOUT, CFSR], sensor_list=[120, 181],
              variable_list=['fit_psfc_data'], start_date=LINE_START, stop_date=LINE_STOP)

    figure = figures['gdas_gsi_conv_asm_fit_psfc_data_omb.png']
    assert figure['size'][0] == pytest.approx(6.5) and figure['inside'] and figure['title_clear']
    assert figure['labels'] == []  # no panel letters on web figures
    fig = figure['fig']
    assert [ax.get_ylabel() for ax in fig.axes[:3]] == ['Bias (hPa)', 'RMS (hPa)', 'Obs assimilated']
    # the experiment legend in the left panel of every row, none below the panels
    assert fig.legends == []
    assert [[t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else None
            for ax in fig.axes] == [['scout-2', 'CFSR'], None, None] * 2
    # the experiments' line styles: running means 4 * 'lw' wide, cycle values 0.5 pt
    styles = conv.config()[0]['experiment_plot_dict']
    lines = {(line.get_label() if line.get_alpha() == 1 else 'cycle', line.get_linewidth(),
              line.get_linestyle(), mcolors.to_hex(line.get_color()), line.get_alpha())
             for line in fig.axes[0].get_lines() if line.get_alpha() is not None}
    expected = set()
    for expt, label in ((SCOUT, 'scout-2'), (CFSR, 'CFSR')):
        color = styles[expt]['color']
        if theme == 'dark':
            color = conv.plot_config.DARK_THEME_COLORS.get(color.upper(), color)
        color = mcolors.to_hex(color)
        expected |= {(label, 4 * styles[expt]['lw'], styles[expt]['ls'], color, 1.0),
                     ('cycle', 0.5, '-', color, 0.1)}
    assert lines == expected
    assert 'metrics downloaded' in figure['title'] and DB_NAME not in figure['title']
    caption = figure['caption']
    assert 'observation minus background, O-B' in caption
    assert 'window 2020-01-01 to 2020-02-29' in caption
    assert 'rawinsonde (ADPUPA), synop (ADPSFC)' in caption
    assert 'centered 8-day running means of the 6-hourly values' in caption
    assert 'assimilated (used) observations' in caption
    assert 'the legend in the left panel of each row' in caption
    assert 'Experiments: scout-2, CFSR. Metrics from score-db, downloaded' in caption
    assert DB_NAME not in caption
    assert (figure['facecolor'] == conv.figure_style.BACKGROUND.lower()) == (theme == 'dark')
    assert (tmp_path / 'gdas_gsi_conv_asm_fit_psfc_data_omb.txt').read_text().strip() == caption


@pytest.mark.parametrize(('stage', 'fit'), [(1, 'omb'), (2, 'oma')])
def test_surface_pressure_keeps_common_axes_and_flags_cycle_excursions(db, figures, monkeypatch,
                                                                      stage, fit):
    duration = cycles(LINE_START, LINE_STOP, 6)
    missing, high, low = duration[110], duration[140], duration[160]
    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--gsi_stage', str(stage)])
    for expt in ('scout_run_v1', SCOUT):
        db.add(expt, 'fit_psfc_data', 'all', 'pressure sensor, multiple', 'all',
               [t for t in duration if t != missing], 0., 1.4, 8000., unit='mb', stage=stage)
        db.add(expt, 'fit_psfc_data', 182, 'splash-level dropsonde', 'ADPSFC',
               duration, 0., 1.5, 200., unit='mb', stage=stage)
    spikes = {('bias', high): 4.0, ('rms', high): 6.0, ('bias', low): -5.0}
    db.scalar = [
        row._replace(value=spikes.get((row.name.split('_')[0], row.time_valid), row.value))
        if '_182_' in row.name else row for row in db.scalar
    ]

    conv.prun(experiment_list=['scout_run_v1', SCOUT], sensor_list=['all', 182],
              start_date=LINE_START, stop_date=LINE_STOP)
    figure = figures[f'gdas_gsi_conv_asm_fit_psfc_data_{fit}.png']
    all_bias, all_rms, all_count, splash_bias, splash_rms, splash_count = figure['fig'].axes
    assert all_bias.get_ylim() == splash_bias.get_ylim() == (-1.5, 1.5)
    assert all_rms.get_ylim() == splash_rms.get_ylim() == (0., 2.5)
    assert all_count.get_ylim()[0] == splash_count.get_ylim()[0] == 0.
    assert all_count.get_ylim()[1] > splash_count.get_ylim()[1]
    assert 'Axis labels flag values outside those limits' in figure['caption']
    assert all(line.get_marker() in ('None', 'none') for ax in figure['fig'].axes for line in ax.lines)
    assert all_bias.get_ylabel() == 'Bias (hPa)'
    assert all_rms.get_ylabel() == 'RMS (hPa)'
    assert splash_bias.get_ylabel().endswith('\nOff scale: above and below')
    assert splash_rms.get_ylabel().endswith('\nOff scale: above')
    for ax, spike in ((splash_bias, 4.), (splash_rms, 6.)):
        raw, smoothed = (line for line in ax.lines if line.get_alpha() in (0.1, 1.0)
                         and mcolors.to_hex(line.get_color()) == '#000000')
        pos = pd.DatetimeIndex(raw.get_xdata()).get_loc(high)
        assert raw.get_ydata()[pos] == spike
        assert smoothed.get_ydata()[pos] < ax.get_ylim()[1]

    raw, smoothed = all_bias.lines[:2]
    times = pd.DatetimeIndex(raw.get_xdata())
    gap = times.get_loc(missing)
    assert np.isnan(raw.get_ydata()[gap])
    assert np.isnan(smoothed.get_ydata()[gap - 15:gap + 16]).all()
    assert np.isfinite(smoothed.get_ydata()[gap - 20])
    assert np.isfinite(smoothed.get_ydata()[gap + 20])
    assert figure['inside'] and figure['title_clear']


def test_pressure_bin_figures_label_differences_and_data(db, figures, monkeypatch,
                                                               tmp_path):
    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--da_cycle', '24'])
    db.add(SCOUT, 'fit_t_data', 120, 'rawinsonde', 'ADPUPA',
           cycles('2018-12-03', SEASON_STOP, 24), 0.5, 1.5, 300., array=True)
    db.add(CFSR, 'fit_t_data', 120, 'rawinsonde', 'ADPUPA',
           cycles(SEASON_START, '2023-11-28', 24), 0.1, 1.2, 280., array=True)
    conv.prun(experiment_list=[SCOUT, CFSR], sensor_list=[120], variable_list=['fit_t_data'],
              start_date=SEASON_START, stop_date=SEASON_STOP, pressure_bins=True)

    figure = figures['type_120_gdas_gsi_conv_asm_fit_t_data_omb.png']
    assert figure['size'][0] == pytest.approx(6.5) and figure['inside'] and figure['title_clear']
    assert figure['labels'] == []
    assert figure['panel_titles'] == ['scout-2', 'CFSR', 'scout-2 \N{MINUS SIGN} CFSR'] * 3
    assert [c[0] for c in figure['colorbars']] == ['n obs'] * 3 + ['RMSD (K)'] * 3 + [
        'bias (K)'] * 3
    assert figure['long_colorbar_labels'] == []
    count_difference, bias, bias_difference = (figure['colorbars'][i] for i in (2, 6, 8))
    assert count_difference[1] != 'neither'  # +/- the 90th percentile: clipped values get arrows
    assert bias[3] == -bias[4] and bias_difference[3] == -bias_difference[4]
    assert bias_difference[5] == pytest.approx(0.4, abs=0.05)  # scout-2 minus CFSR
    # the colormaps of the production figures
    assert [c[2] for c in figure['colorbars']] == [
        conv.figure_style.colormap(name).name
        for name in ['CET_L1_r', 'CET_L1_r', 'CET_D7_r', 'CET_L3_r', 'CET_L3_r', 'CET_D7',
                     'CET_D1A_r', 'CET_D1A_r', 'CET_D1A_r']]
    coverage = 'window 2018-12-01 to 2023-11-30; data 2018-12-03 00 UTC to 2023-11-28 00 UTC'
    assert coverage in figure['title'] and DB_NAME not in figure['title']
    caption = figure['caption']
    assert ('Panels, top to bottom: the number of observations assimilated, the RMS of O-B and '
            'the bias (mean O-B), 3 panels each; in each group, scout-2, CFSR and the difference '
            'scout-2 minus CFSR') in caption
    assert 'centered 8-day running means of the 24-hourly values' in caption
    assert 'observation type 120 (rawinsonde, ADPUPA)' in caption
    common = len(pd.date_range('2018-12-03', '2023-11-28', freq='D'))
    assert (f'records at {common} common cycles, from 2018-12-03 00 UTC to 2023-11-28 00 UTC, '
            'in the window 2018-12-01 to 2023-11-30') in caption
    assert DB_NAME not in caption

    seasonal = figures['seasonal_type_120_gdas_gsi_conv_asm_fit_t_data_omb.png']
    assert seasonal['size'][0] == pytest.approx(6.5) and seasonal['inside']
    assert seasonal['title_clear']
    assert seasonal['labels'] == []
    assert coverage in seasonal['title']
    assert '...' in seasonal['hatches'] and 'x*' not in seasonal['hatches']
    # mean profiles in each experiment's 'ls2' style, 1 pt
    styles = conv.config()[0]['experiment_plot_dict']
    profiles = {(c.get_label(), c.lines[0].get_linestyle(), c.lines[0].get_linewidth(),
                 mcolors.to_hex(c.lines[0].get_color()))
                for c in seasonal['fig'].axes[0].containers}
    assert profiles == {(label, styles[expt]['ls2'], 1.0, mcolors.to_hex(styles[expt]['color']))
                        for expt, label in ((SCOUT, 'scout-2'), (CFSR, 'CFSR'))}
    caption = seasonal['caption']
    assert 'paired, two-sided t test' in caption and 'p < 0.01 (99% confidence)' in caption
    assert 'seasonal-mean differences scout-2 minus CFSR' in caption
    assert 'The tests use 5 DJF, 5 MAM, 5 JJA, 5 SON seasonal means.' in caption
    assert 'cross-hatching' not in caption
    assert (tmp_path / 'seasonal_type_120_gdas_gsi_conv_asm_fit_t_data_omb.png').is_file()
