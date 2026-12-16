"""GSI radiance fit-to-obs figures (one row per satellite), using fake score-db records."""

import os
import sys
import types
from collections import namedtuple
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from score_plotting.core_scripts import gsistats_timeseries
from score_plotting.core_scripts import plot_gsi_radiance_fit_to_obs as radiance
from score_plotting.core_scripts.instrument_channel_nums import get_instrument_channels

Rec = namedtuple('Rec', ['expt_name', 'metric_name', 'metric_instrument_name', 'sat_short_name',
                         'time_valid', 'created_at', 'value'])

SCOUT, CFSR = '3dvar_coupledreanl_scoutrun_v2', 'cfsr'
START, STOP = '2020-01-01 00:00:00', '2020-02-29 18:00:00'
TIMES = pd.date_range(START, STOP, freq='6h')
CREATED = datetime(2026, 1, 1)
AMSUA_CH5 = 'Advanced Microwave Sounding Unit-A chan 5'


class FakeDB:
    """Records served by a stand-in for score_db_base.handle_request (expt_array_metrics GET)."""

    def __init__(self):
        self.records = []

    def add(self, expt, sensor, sat, bias, obs_error=0.3, nobs_used=5000., nobs_tossed=500.,
            use=1, stage=1, noise=0., seed=0, variance=None):
        """Per-channel records of every statistic of one experiment and satellite at TIMES.

        use is the use flag of every channel, or a function of the time and the channel number.
        noise is the standard deviation of random changes of the bias, RMS and counts.
        variance is the stored "variance" of every channel. By default it is what GSI writes:
        the obs-error standard deviation obs_error (K), negative where the use flag is below 1.
        """
        channels = np.array(get_instrument_channels()[sensor])
        rng = np.random.default_rng(seed)
        for t in TIMES:
            change = noise * rng.standard_normal(3)
            flags = [use(t, c) for c in channels] if callable(use) else [use] * channels.size
            values = {
                'bias_post_corr': bias + change[0],
                'std': obs_error,
                'variance': (np.where(np.array(flags) >= 1, obs_error, -obs_error)
                             if variance is None else variance),
                'sqrt_bias': np.hypot(bias, obs_error) * (1 + change[1]),
                'nobs_used': nobs_used * (1 + change[2]),
                'nobs_tossed': nobs_tossed * (1 - change[2]),
            }
            for stat, value in values.items():
                self.records.append(Rec(expt, f'{sensor}_{stat}_GSIstage_{stage}', sensor, sat, t,
                                        CREATED, list(np.broadcast_to(value, channels.shape))))
            self.records.append(Rec(expt, f'{sensor}_use_GSIstage_None', sensor, sat, t, CREATED,
                                    flags))

    def handle_request(self, request_dict):
        f = request_dict['params']['filters']
        t0, t1 = pd.Timestamp(f['time_valid']['from']), pd.Timestamp(f['time_valid']['to'])
        recs = [r for r in self.records
                if r.expt_name in f['experiment']['experiment_name']['exact']
                and r.metric_name in f['array_metric_types']['name']['exact']
                and t0 <= r.time_valid <= t1]
        return types.SimpleNamespace(details={'records': pd.DataFrame(recs, columns=Rec._fields)})


@pytest.fixture
def db(monkeypatch):
    fake = FakeDB()
    # score_db_base is a test stand-in (tests/conftest.py); create the attribute for this test
    monkeypatch.setattr(gsistats_timeseries.score_db_base, 'handle_request',
                        fake.handle_request, raising=False)
    monkeypatch.setenv('SCORE_POSTGRESQL_DB_NAME', 'test_db')
    return fake


@pytest.fixture
def figures(monkeypatch):
    """Every saved figure, by file name: size, titles, panel labels, lines and caption."""
    captured = {}
    save_figure = radiance.figure_style.save_figure
    monkeypatch.setenv('SCORE_FIGURE_FORMATS', 'png')

    def capture(fig, path, caption, **kwargs):
        captured[os.path.basename(path)] = dict(
            size=tuple(fig.get_size_inches()),
            suptitle=' '.join(fig._suptitle.get_text().split()),
            titles=[' '.join(ax.get_title().split()) for ax in fig.axes],
            panel_labels=[text.get_text() for ax in fig.axes for text in ax.texts],
            ylabels=[ax.get_ylabel() for ax in fig.axes],
            ylims=[ax.get_ylim() for ax in fig.axes],
            lines=[[(line.get_color(), line.get_linewidth(), line.get_linestyle(), line.get_ydata())
                    for line in ax.get_lines()] for ax in fig.axes],
            caption=caption.body())
        return save_figure(fig, path, caption, **kwargs)

    monkeypatch.setattr(radiance.figure_style, 'save_figure', capture)
    return captured


def run(monkeypatch, output, *options, experiments=(SCOUT, CFSR)):
    monkeypatch.setattr(sys, 'argv', ['plot_gsi_radiance_fit_to_obs.py', str(output),
                                      '--channel', '5', *options])
    radiance.prun(experiment_list=list(experiments), sensor_list=['amsua'],
                  start_date=START, stop_date=STOP)


def test_figure_is_saved_at_the_ams_width_with_titles_and_caption_but_no_panel_letters(
        db, figures, monkeypatch, tmp_path):
    db.add(SCOUT, 'amsua', 'n15', 0.1)
    db.add(SCOUT, 'amsua', 'metop-b', -0.1)
    db.add(CFSR, 'amsua', 'n15', 0.2)
    run(monkeypatch, tmp_path)
    figure = figures['gsi_radiance_amsua_ch5_omb.png']
    assert figure['size'][0] == pytest.approx(6.5)
    assert figure['titles'] == [f'{stat}: {AMSUA_CH5} ({sat})' for sat in ('MetOp-B', 'NOAA-15')
                                for stat in ('Mean Ob - Bg', 'RMS Ob - Bg', 'Nobs used')]
    assert figure['suptitle'].startswith('GSI radiance data anal fit to obs (Ob - Bg), '
                                         'brightness temperature [metrics downloaded')
    assert 'test_db' not in figure['suptitle'] and 'test_db' not in figure['caption']
    assert figure['panel_labels'] == []
    tossed = [y for *_, y in figure['lines'][5] if np.nanmin(y, initial=0) < 0]
    assert tossed and all(np.nanmin(y) == pytest.approx(-500.) for y in tossed)
    caption = figure['caption']
    assert 'channel 5 brightness temperatures, 2020-01-01 to 2020-02-29' in caption
    assert 'one row per satellite (MetOp-B, NOAA-15)' in caption
    assert ('Thick lines are centered 8-day running means of the 6-hourly values, drawn where '
            'all 32 cycles of the window have data') in caption
    assert 'Experiments: scout-2, CFSR. Metrics from score-db' in caption
    stem = tmp_path / 'amsua' / 'gsi_radiance_amsua_ch5_omb'
    assert stem.with_suffix('.png').exists()
    assert stem.with_suffix('.txt').read_text().strip() == caption


def test_analysis_fit_keeps_its_file_name(db, figures, monkeypatch, tmp_path):
    db.add(SCOUT, 'amsua', 'n15', 0.1, stage=2)
    run(monkeypatch, tmp_path, '--gsi_stage', '2', '--days_to_smooth', '4',
        experiments=[SCOUT])
    figure = figures['gsi_radiance_amsua_ch5_oma.png']
    assert figure['titles'][0] == f'Mean Ob - Anal: {AMSUA_CH5} (NOAA-15)'
    assert 'GSI radiance fit to observations (O−A, observation minus analysis)' in \
        figure['caption']
    assert 'centered 4-day running means' in figure['caption']
    assert (tmp_path / 'amsua' / 'gsi_radiance_amsua_ch5_oma.png').exists()


def test_running_means_keep_their_original_line_styles(db, figures, monkeypatch, tmp_path):
    # thick solid: channel assimilated; thin dotted: monitored only (use flag below 1)
    db.add(SCOUT, 'amsua', 'n15', 0.1, use=-1)
    db.add(CFSR, 'amsua', 'n15', 0.2, use=1)
    run(monkeypatch, tmp_path)
    figure = figures['gsi_radiance_amsua_ch5_omb.png']
    styles = radiance.config()[0]['experiment_plot_dict']
    drawn = {(color, width, ls) for color, width, ls, y in figure['lines'][0]
             if np.isfinite(y).any()}
    assert drawn == {(radiance.figure_style.CU['black'], 0.75, '-'),  # zero line
                     (styles[SCOUT]['color'], styles[SCOUT]['lw'], ':'),
                     (styles[CFSR]['color'], 4 * styles[CFSR]['lw'], '-')}
    assert 'thin and dotted where its use flag is below 1' in figure['caption']


@pytest.mark.parametrize('n15, metop_b, mean_limits, rms_limits', [
    (dict(obs_error=4.), dict(obs_error=1.), (-2., 2.), (0., 12.)),
    (dict(obs_error=4., use=-1), dict(obs_error=1., use=0), (-2., 2.), (0., 12.)),
    (dict(obs_error=4., use=lambda t, c: 1 if t.day % 2 else -1), dict(obs_error=1., use=0),
     (-2., 2.), (0., 12.)),
    (dict(variance=np.nan), dict(variance=np.nan), (-0.25, 0.25), (0., 1.5)),
    (dict(variance=np.inf), dict(obs_error=4., use=-1), (-2., 2.), (0., 12.)),
], ids=['assimilated', 'passive', 'mixed', 'missing', 'non-finite'])
def test_axes_span_the_largest_obs_error_sd_in_kelvin(db, figures, monkeypatch, tmp_path,
                                                      n15, metop_b, mean_limits, rms_limits):
    # default scaling (3): mean ±3/6 and RMS 0 to 3 times the largest |"variance"|, at least 0.5 K
    db.add(SCOUT, 'amsua', 'n15', 0.1, **n15)
    db.add(SCOUT, 'amsua', 'metop-b', -0.1, **metop_b)
    run(monkeypatch, tmp_path, experiments=[SCOUT])
    figure = figures['gsi_radiance_amsua_ch5_omb.png']
    assert figure['ylims'][0::3] == [pytest.approx(mean_limits)] * 2
    assert figure['ylims'][1::3] == [pytest.approx(rms_limits)] * 2
    assert figure['ylabels'][:3] == ['Mean Ob - Bg (K)', 'RMS Ob - Bg (K)',
                                     'Obs used (+), tossed (−)']
    assert ('±0.5 and 0 to 3 times the largest observation error standard deviation of the '
            'figure (at least 0.5 K)') in figure['caption']


def test_radiance_figures_are_png_only_unless_asked(db, figures, monkeypatch, tmp_path):
    db.add(SCOUT, 'amsua', 'n15', 0.1)
    monkeypatch.delenv('SCORE_FIGURE_FORMATS')
    run(monkeypatch, tmp_path / 'default')
    assert sorted(p.suffix for p in (tmp_path / 'default' / 'amsua').iterdir()) == ['.png', '.txt']
    monkeypatch.setenv('SCORE_FIGURE_FORMATS', 'png pdf')
    run(monkeypatch, tmp_path / 'both')
    assert sorted(p.suffix for p in (tmp_path / 'both' / 'amsua').iterdir()) == [
        '.pdf', '.png', '.txt']
