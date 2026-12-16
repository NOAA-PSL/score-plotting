"""SOCA fit-to-obs figures: one row per (sensor, satellite, level), using fake score-db records."""

import sys
import types
import warnings
from collections import namedtuple
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from score_plotting.core_scripts import plot_soca_diags_fit_to_obs as soca
from score_plotting.core_scripts import soca_diags_timeseries

Rec = namedtuple('Rec', ['expt_name', 'name', 'metric_type', 'metric_instrument_name', 'sat_name',
                         'sat_short_name', 'level', 'region_name', 'time_valid', 'usage',
                         'created_at', 'value'])

EXP1, EXP2 = '3dvar_coupledreanl_scoutrun_v2', '3dvar_coupledreanl_scoutrun_1979streamv1_test1'
REPLAY = 'replay_observer_diagnostic_v1.1'
SST, ICE = 'seaSurfaceTemperature', 'seaIceFraction'
START, STOP = '2020-01-01 00:00:00', '2020-02-29 23:59:59'
TIMES = [datetime(2020, 1, 1, 12) + timedelta(hours=6 * i) for i in range(4 * 59)]
CREATED = datetime(2026, 1, 1)


class FakeDB:
    """Records served by a stand-in for score_db_base.handle_request (expt_metrics GET)."""

    def __init__(self):
        self.records = []

    def add(self, expt, var, sensor, sat, level, region, bias, nobs, sat_name=None,
            usage='effectiveQC_eq_0'):
        for t in TIMES:
            for stat, val in [('mean', bias), ('StdDev', 0.5), ('rms', np.hypot(bias, 0.5)),
                              ('count', nobs)]:
                self.records.append(Rec(expt, f'{stat}_{var}_{sensor}_ombg', var, sensor, sat_name,
                                        sat, level, region, t, usage, CREATED, val))
            self.records.append(Rec(expt, f'mean_{var}_{sensor}_ObsError', var, sensor, sat_name,
                                    sat, level, region, t, usage, CREATED, 0.4))

    def handle_request(self, request_dict):
        f = request_dict['params']['filters']
        t0, t1 = pd.Timestamp(f['time_valid']['from']), pd.Timestamp(f['time_valid']['to'])
        recs = [r for r in self.records if r.expt_name in f['experiment']['name']['exact']
                and r.name in f['metric_types']['name']['exact']
                and r.region_name in f['regions']['name']['exact'] and t0 <= r.time_valid <= t1]
        return types.SimpleNamespace(details={'records': pd.DataFrame(recs, columns=Rec._fields)})


@pytest.fixture
def db(monkeypatch, tmp_path):
    fake = FakeDB()
    # score_db_base is a test stand-in (tests/conftest.py); create the attribute for this test
    monkeypatch.setattr(soca_diags_timeseries.score_db_base, 'handle_request',
                        fake.handle_request, raising=False)
    monkeypatch.setattr(sys, 'argv', ['plot_soca_diags_fit_to_obs.py', str(tmp_path)])
    return fake


@pytest.fixture
def figures(monkeypatch):
    """Rows of every saved figure: titles, legend entries and plotted bias values."""
    captured = {}
    save_figure = soca.figure_style.save_figure
    monkeypatch.setenv('SCORE_FIGURE_FORMATS', 'png')

    def capture(fig, path, caption, **kwargs):
        labels = set(soca.config()[1].values())
        rows = []
        for r in range(len(fig.axes) // 3):
            ax_bias = fig.axes[3 * r]
            legend = ax_bias.get_legend()
            lines = ax_bias.get_lines()
            rows.append(dict(
                title=' '.join(ax_bias.get_title().split()),
                sat_level=ax_bias.get_title().split('\n')[-1],
                experiments=[t.get_text() for t in legend.get_texts()] if legend else [],
                texts=[t.get_text() for ax in fig.axes[3 * r:3 * r + 3] for t in ax.texts],
                ylims=[ax.get_ylim() for ax in fig.axes[3 * r:3 * r + 3]],
                bias_means=[float(np.nanmean(line.get_ydata())) for line in lines
                            if line.get_label() in labels],
                max_bias=max([np.nanmax(np.abs(line.get_ydata())) for line in lines
                              if np.isfinite(line.get_ydata()).any()], default=np.nan)))
        captured[str(path).rsplit('/', 1)[-1]] = rows
        captured[str(path).rsplit('/', 1)[-1] + ' caption'] = caption.body()
        result = save_figure(fig, path, caption, **kwargs)
        renderer = fig.canvas.get_renderer()
        captured[str(path).rsplit('/', 1)[-1] + ' wide titles'] = [
            ax.get_title() for ax in fig.axes
            if ax.title.get_window_extent(renderer).width > ax.get_window_extent(renderer).width]
        return result

    monkeypatch.setattr(soca.figure_style, 'save_figure', capture)
    return captured


def run_sst(sensors=('avhrr', 'viirs'), experiments=(REPLAY, EXP1, EXP2)):
    soca.prun(sensor_list=list(sensors), variable_list=[SST], region='global', da_cycle=6.,
              experiment_list=list(experiments), start_date=START, stop_date=STOP)


def test_one_row_per_sensor_satellite_and_level(db, figures):
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.2, 20000)
    db.add(EXP1, SST, 'avhrr', 'metop-c', 'l3u', 'global', -0.2, 15000)
    db.add(EXP1, SST, 'avhrr', 'n15', 'l3c', 'global', 0.5, 5000)
    db.add(EXP2, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.25, 21000)
    db.add(EXP2, SST, 'avhrr', 'n15', 'l3u', 'global', -0.5, 6000)
    db.add(REPLAY, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.15, 19000)
    db.add(EXP1, SST, 'viirs', 'npp', 'l3u', 'global', 0.1, 30000, sat_name='Suomi NPP')
    db.add(EXP1, SST, 'viirs', 'n20', 'l3u', 'global', -0.1, 32000, sat_name='NOAA-20')
    run_sst()
    rows = figures['gdas_ocean_seaSurfaceTemperature_omb.png']
    assert [r['sat_level'] for r in rows] == [
        'MetOp-B l3u', 'MetOp-C l3u', 'NOAA-15 l3c', 'NOAA-15 l3u', 'NOAA-20 l3u',
        'Suomi NPP l3u']
    assert sorted(rows[0]['experiments']) == sorted(
        ['Replay', 'scout-2', 'weakly coupled 1979stream (3DVar)'])
    assert [len(r['experiments']) for r in rows[1:]] == [1, 1, 1, 1, 1]
    assert [r['texts'] for r in rows] == [[]] * 6  # no panel letters on web figures
    # the configured SST bias and RMSE axes in every row (and in the O-A figures); each count
    # axis starts at zero and fits its own row
    for r in rows:
        assert r['ylims'][0] == pytest.approx((-0.5, 0.5)) and r['ylims'][1] == pytest.approx((0, 1))
        assert r['ylims'][2][0] == 0
    assert rows[0]['ylims'][2][1] < rows[4]['ylims'][2][1]  # NOAA-20 has more observations
    # long sensor names are re-wrapped to their panel
    assert figures['gdas_ocean_seaSurfaceTemperature_omb.png wide titles'] == []


def test_stale_duplicates_and_noqc_records_are_not_plotted(db, figures):
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.2, 20000)
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 7.0, 99999, usage='noQC')
    db.records.append(Rec(EXP1, f'mean_{SST}_avhrr_ombg', SST, 'avhrr', None, 'metop-b', 'l3u',
                          'global', TIMES[10], 'effectiveQC_eq_0', CREATED - timedelta(days=30),
                          99.))
    run_sst(sensors=['avhrr'], experiments=[EXP1])
    rows = figures['gdas_ocean_seaSurfaceTemperature_omb.png']
    assert len(rows) == 1 and rows[0]['max_bias'] < 5


def test_unknown_satellite_and_level_are_left_out_of_titles(db, figures):
    db.add(EXP1, SST, 'avhrr', 'n15', 'unknown', 'global', 0.3, 25000)
    db.add(EXP1, SST, 'multiple', 'ODYSSEA', 'l3', 'global', -0.1, 400000)
    db.add(EXP1, SST, 'multiple', 'NG-GODAS', 'unknown', 'global', 0.2, 300000)
    run_sst(sensors=['multiple', 'avhrr'], experiments=[EXP1])
    rows = figures['gdas_ocean_seaSurfaceTemperature_omb.png']
    assert sorted(r['title'] for r in rows) == [
        'Bias: Advanced Very-High Resolution Radiometer NOAA-15',
        'Bias: Multi-sensor SST NG-GODAS',
        'Bias: Multi-sensor SST ODYSSEA l3']
    odyssea = next(r for r in rows if 'ODYSSEA' in r['title'])
    assert odyssea['bias_means'] == pytest.approx([-0.1])


def test_records_without_satellite_get_their_own_row(db, figures):
    db.add(EXP1, SST, 'viirs', 'npp', 'l3u', 'global', 0.1, 30000, sat_name='Suomi NPP')
    db.add(EXP1, SST, 'viirs', None, None, 'global', 0.3, 1000)
    run_sst(sensors=['viirs'], experiments=[EXP1])
    rows = figures['gdas_ocean_seaSurfaceTemperature_omb.png']
    assert [r['sat_level'] for r in rows] == ['Suomi NPP l3u', '']
    assert rows[1]['bias_means'] == pytest.approx([0.3])


def test_region_without_records_still_draws_sensor_rows(db, figures):
    db.add(EXP1, ICE, 'ssmis', 'dmsp', None, 'nh', -0.03, 7000)
    soca.prun(sensor_list=['amsr2', 'ssmis'], variable_list=[ICE], region='sh',
              experiment_list=[EXP1], start_date=START, stop_date=STOP)
    rows = figures['gdas_sh_seaIceFraction_omb.png']
    assert len(rows) == 2 and all(r['experiments'] == [] for r in rows)


def test_qc_threshold_selects_usage(db):
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.2, 20000)
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 7.0, 99999, usage='noQC')
    metric = f'mean_{SST}_avhrr_ombg'
    df = soca_diags_timeseries.get_data_frame([EXP1], [metric], region='global',
                                              start_date=START, stop_date=STOP)
    ts = soca_diags_timeseries.SOCADiagsTimeSeries(START, STOP, data_frame=df,
                                                   input_data_frame=True, experiment_name=EXP1,
                                                   metric_types=metric)
    ts.build(qc_threshold=None)
    assert set(ts.value_dict[f'mean_{SST}_metop-b_l3u_ombg']['avhrr']) == {7.0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ts.build(qc_threshold=5)
    assert any('nonzero QC thresholds' in str(w.message) for w in caught)


def test_figure_is_saved_with_a_caption_stating_the_statistics(db, figures, tmp_path,
                                                                monkeypatch):
    monkeypatch.setenv('SCORE_POSTGRESQL_DB_NAME', 'rnr_test_db')
    db.add(EXP1, SST, 'avhrr', 'metop-b', 'l3u', 'global', 0.2, 20000)
    run_sst(sensors=['avhrr'], experiments=[EXP1])
    caption = figures['gdas_ocean_seaSurfaceTemperature_omb.png caption']
    assert 'running means of the 6-hourly values' in caption
    assert 'Experiments: scout-2.' in caption
    assert ('share the bias axis (\N{MINUS SIGN}0.5 to 0.5 °C) and the RMS error axis (0 to 1 °C)'
            in caption)
    assert 'Metrics from score-db' in caption and 'rnr_test_db' not in caption
    assert (tmp_path / 'gdas_ocean_seaSurfaceTemperature_omb.txt').read_text().strip() == caption
