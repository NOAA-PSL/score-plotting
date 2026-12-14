"""Staging one figure for the website: stage_figure (render, checks, atomic publish to the
outbox) and onprem/score_pull.sh (pull, checksum, publish, staleness, rollback), with fake
score-db records, a stand-in for the figure where drawing does not matter, and the pull in
local mode (no Slurm, database or SSH)."""

import fcntl
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import types
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from score_plotting.core_scripts import gsistats_conv_timeseries, stage_figure

REPO = Path(__file__).resolve().parents[1]
PULL = REPO / 'onprem' / 'score_pull.sh'
OVERLAP, SCOUT = '3dvar_coupledreanl_scoutrun_v2_overlap', '3dvar_coupledreanl_scoutrun_v2'
NAME = 'type_all_gdas_gsi_conv_asm_fit_t_data_omb'
FILES = [f'{NAME}.png', f'{NAME}.txt', f'{NAME}.manifest.json', f'{NAME}.sha256']
METRICS = [f'{stat}_fit_t_data_all_GSIstage_1' for stat in ('count', 'bias', 'rms')]
START, STOP = '1996-12-01 00:00:00', '1996-12-11 00:00:00'
CYCLES = list(pd.date_range(START, STOP, freq='6h'))
SECRETS = {'SCORE_POSTGRESQL_DB_NAME': 'internal_test_db',
           'SCORE_POSTGRESQL_DB_ENDPOINT': 'db.internal.example',
           'SCORE_POSTGRESQL_DB_USERNAME': 'db_test_user',
           'SCORE_POSTGRESQL_DB_PASSWORD': 'not-a-real-password'}
T1, T2 = '1997-04-03T12:00:00Z', '1997-04-04T00:00:00Z'

Array = namedtuple('Array', ['expt_name', 'ensemble_member', 'metric_name', 'assimilated', 'usage',
                             'time_valid', 'created_at', 'metric_instrument_name', 'metric_unit',
                             'metric_long_name', 'metric_obs_platform', 'array_coord_labels',
                             'array_index_values', 'value'])
PLEV_BOT = [1200., 1000., 900., 800., 600., 400., 300., 250., 200., 150., 100., 2000.]
PLEV_TOP = [1000., 900., 800., 600., 400., 300., 250., 200., 150., 100., 50., 0.]


def records(experiment, cycles, metrics=METRICS, usage='asm'):
    """score-db array-metric records of an experiment, one per metric and cycle."""
    rows = []
    for time in cycles:
        for metric in metrics:
            stat = metric.split('_')[0]
            value = {'count': 1000., 'bias': 0.2, 'rms': 1.5}[stat] + 0.01 * np.arange(12)
            rows.append(Array(experiment, None, metric, True, usage, time.to_pydatetime(),
                              datetime(2026, 1, 1), 'all', None if stat == 'count' else 'K',
                              'fit of temperature data', 'all', ['plev_bot', 'plev_top'],
                              [PLEV_BOT, PLEV_TOP], list(value)))
    return rows


def snapshot(directory):
    """Contents of the files in a directory, by name."""
    directory = Path(directory)
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir()) if p.is_file()} \
        if directory.is_dir() else {}


def current(directory):
    """snapshot() without the .prev copies."""
    return {k: v for k, v in snapshot(directory).items() if '.prev.' not in k}


def subdirectories(directory):
    return [p.name for p in Path(directory).iterdir() if p.is_dir()]


def checks(directory):
    """sha256sum -c --strict of NAME.sha256 in directory passes."""
    return subprocess.run(['sha256sum', '-c', '--strict', f'{NAME}.sha256'], cwd=directory,
                          capture_output=True).returncode == 0


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A 10-day overlap stream, fake score-db records (all cycles of both experiments),
    database settings that must not leak, and a results directory."""
    config = tmp_path / 'plot_config.yaml'
    config.write_text(f"""
experiments:
  {OVERLAP}:
    label: scout-2-overlap
    color: '#7b3294'
streams:
  overlap:
    start: '{START}'
    stop: '{STOP}'
    conv_pressure_bin_experiments: [{OVERLAP}, {SCOUT}]
""")
    monkeypatch.setenv('SCORE_PLOTTING_CONFIG', str(config))
    for setting, value in SECRETS.items():
        monkeypatch.setenv(setting, value)
    monkeypatch.setenv('SLURM_JOB_ID', '4242')
    db = types.SimpleNamespace(rows=records(OVERLAP, CYCLES) + records(SCOUT, CYCLES))

    def handle_request(request):
        filters = request['params']['filters']
        start, stop = (pd.Timestamp(filters['time_valid'][key]) for key in ('from', 'to'))
        rows = [r for r in db.rows
                if r.expt_name in filters['experiment']['experiment_name']['exact']
                and r.metric_name in filters['array_metric_types']['name']['exact']
                and start <= r.time_valid <= stop]
        # like score-db, no 'records' without records
        return types.SimpleNamespace(
            details={'records': pd.DataFrame(rows, columns=Array._fields)} if rows else {})

    # score_db_base is a test stand-in (tests/conftest.py); create the attribute for this test
    monkeypatch.setattr(gsistats_conv_timeseries.score_db_base, 'handle_request', handle_request,
                        raising=False)
    results = tmp_path / 'results'
    return types.SimpleNamespace(db=db, results=results, args=['--results', str(results)],
                                 outbox=results / 'outbox' / 'conv_t_omb_overlap',
                                 work=results / 'staging' / 'work')


@pytest.fixture
def draw(monkeypatch):
    """Stand-in for stage_figure.render: writes a different PNG (and a caption) on each call."""
    state = types.SimpleNamespace(size=(800, 1000), broken=None, calls=0)

    def render(diagnostic, experiments, start, stop, work_dir):
        state.calls += 1
        if state.broken == 'raise':
            raise RuntimeError('prun failed')
        png = Path(work_dir) / f'{diagnostic.name}.png'
        if state.broken != 'missing':
            Image.new('RGB', state.size, (255, 255, 255 - state.calls)).save(png)
            (Path(work_dir) / f'{diagnostic.name}.txt').write_text(f'caption {state.calls}\n')
        if state.broken == 'truncated':
            png.write_bytes(png.read_bytes()[:-40])
        return {OVERLAP: 'scout-2-overlap', SCOUT: 'scout-2'}

    monkeypatch.setattr(stage_figure, 'render', render)
    return state


@pytest.fixture
def pull(tmp_path):
    """Run onprem/score_pull.sh in local mode, from the outbox to a target directory;
    the result's .log is the last line of its log."""
    outbox = tmp_path / 'results' / 'outbox' / 'conv_t_omb_overlap'
    target, root = tmp_path / 'site', tmp_path / 'score_staging'
    target.mkdir()
    log = tmp_path / 'logs' / 'score_pull.log'
    env = dict(os.environ, SCORE_REMOTE='', SCORE_REMOTE_OUTBOX=str(outbox),
               SCORE_TARGET_DIR=str(target), SCORE_STAGING_ROOT=str(root),
               SCORE_PULL_LOG=str(log), HOME=str(tmp_path / 'home'))

    def run(*args, **extra_env):
        result = subprocess.run(['bash', str(PULL), *args], env=dict(env, **extra_env),
                                capture_output=True, text=True, timeout=60)
        lines = log.read_text().splitlines() if log.exists() else []
        result.log = lines[-1] if lines else ''
        return result

    run.outbox, run.target, run.root = outbox, target, root
    return run


def publish(outbox, through, rendered=None, caption=True, allow_older=False):
    """Publish a version of the figure with stage_figure.publish; returns the outbox files."""
    source = outbox.parent.parent / 'source'
    source.mkdir(parents=True, exist_ok=True)
    figure, text = source / 'figure.png', source / 'caption.txt'
    figure.write_bytes(b'\x89PNG\r\n\x1a\n' + f'figure through {through} '.encode() * 100)
    text.write_text(f'caption through {through}\n')
    rendered = rendered or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    manifest = {'diagnostic': 'conv_t_omb_overlap', 'figure': f'{NAME}.png',
                'caption': f'{NAME}.txt' if caption else None,
                'data_coverage': {'last_common_cycle': through},
                'data_through': through, 'rendered_at': rendered}
    stage_figure.publish(outbox, NAME, figure, text if caption else None, manifest, allow_older)
    return snapshot(outbox)


# ---- stage_figure -------------------------------------------------------------------------

def test_coverage_counts_common_cycles_and_missing_records():
    cycles = list(pd.date_range('1996-12-01', '1996-12-03', freq='6h'))  # 9 cycles
    rows = (records(OVERLAP, cycles[:3] + cycles[4:8])
            + records(OVERLAP, cycles[3:4], METRICS[:2])  # no rms at the 4th cycle
            + records(OVERLAP, cycles[8:], usage='mon')   # only 'asm' records count
            + records(SCOUT, cycles[1:5] + cycles[6:])
            + records(SCOUT, cycles[1:2]))                # a duplicate
    cov = stage_figure.coverage(pd.DataFrame(rows, columns=Array._fields), (OVERLAP, SCOUT),
                                METRICS, '1996-12-01 00:00:00', '1996-12-03 00:00:00')
    assert cov == {
        'first_common_cycle': '1996-12-01T06:00:00Z',
        'last_common_cycle': '1996-12-02T18:00:00Z',
        'matched_cycles': 5,
        'cycles_first_to_last': 7,
        'matched_fraction': round(5 / 7, 6),
        'missing_cycles': {OVERLAP: ['1996-12-01T18:00:00Z'], SCOUT: ['1996-12-02T06:00:00Z']},
    }


def test_stage_publishes_figure_caption_manifest_and_checksums(setup, draw):
    assert stage_figure.main(setup.args) == 0
    assert sorted(snapshot(setup.outbox)) == sorted(FILES)
    assert subdirectories(setup.outbox) == [] and not setup.work.joinpath('4242').exists()
    assert checks(setup.outbox)
    listed = (setup.outbox / f'{NAME}.sha256').read_text().splitlines()
    assert [line.split('  ')[1] for line in listed] == FILES[:3]

    text = (setup.outbox / f'{NAME}.manifest.json').read_text()
    manifest = json.loads(text)
    assert manifest['diagnostic'] == 'conv_t_omb_overlap'
    assert (manifest['figure'], manifest['caption']) == (f'{NAME}.png', f'{NAME}.txt')
    assert manifest['experiments'] == [{'name': OVERLAP, 'label': 'scout-2-overlap'},
                                       {'name': SCOUT, 'label': 'scout-2'}]
    assert manifest['difference'] == {'definition': 'first minus second', 'first': OVERLAP,
                                      'second': SCOUT, 'label': 'scout-2-overlap minus scout-2'}
    assert (manifest['variable'], manifest['observation_type'], manifest['gsi_stage']) == \
        ('fit_t_data', 'all', 1)
    assert manifest['configured_window'] == {'stream': 'overlap', 'start': '1996-12-01T00:00:00Z',
                                             'stop': '1996-12-11T00:00:00Z'}
    coverage = manifest['data_coverage']
    assert (coverage['first_common_cycle'], coverage['last_common_cycle']) == \
        ('1996-12-01T00:00:00Z', '1996-12-11T00:00:00Z')
    assert (coverage['matched_cycles'], coverage['missing_cycles']) == \
        (len(CYCLES), {OVERLAP: [], SCOUT: []})
    assert manifest['data_through'] == '1996-12-11T00:00:00Z'
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', manifest['rendered_at'])
    assert manifest['code_revision'] and manifest['slurm_job_id'] == '4242'
    for file in FILES[:2]:
        data = (setup.outbox / file).read_bytes()
        assert manifest['files'][file] == {'sha256': hashlib.sha256(data).hexdigest(),
                                           'bytes': len(data)}
    for forbidden in [*SECRETS.values(), socket.gethostname(), '@']:
        assert forbidden not in text


@pytest.mark.parametrize('failure', ['render raises', 'no figure', 'truncated figure',
                                     'tiny figure', 'no records', 'too few matched cycles',
                                     'older data', 'secret in manifest'])
def test_a_failure_leaves_the_published_outbox_untouched(setup, draw, monkeypatch, failure):
    assert stage_figure.main(setup.args) == 0
    published = snapshot(setup.outbox)
    monkeypatch.setenv('SLURM_JOB_ID', '4243')
    if failure == 'render raises':
        draw.broken = 'raise'
    elif failure == 'no figure':
        draw.broken = 'missing'
    elif failure == 'truncated figure':
        draw.broken = 'truncated'
    elif failure == 'tiny figure':
        draw.size = (100, 100)
    elif failure == 'no records':
        setup.db.rows = []
    elif failure == 'too few matched cycles':
        setup.db.rows = records(OVERLAP, CYCLES) + records(SCOUT, CYCLES[::2])
    elif failure == 'older data':
        setup.db.rows = records(OVERLAP, CYCLES[:-1]) + records(SCOUT, CYCLES[:-1])
    elif failure == 'secret in manifest':
        monkeypatch.setenv('SCORE_POSTGRESQL_DB_USERNAME', 'scout-2-overlap')

    if failure == 'render raises':
        with pytest.raises(RuntimeError):
            stage_figure.main(setup.args)
    else:
        assert stage_figure.main(setup.args) == 1
    assert snapshot(setup.outbox) == published and subdirectories(setup.outbox) == []
    # a drawing is kept for a look; coverage failures stop before drawing
    drawn = failure not in ('no records', 'too few matched cycles')
    assert setup.work.joinpath('4243').is_dir() == drawn and draw.calls == 1 + drawn

    if failure == 'older data':
        # retry: an operator can publish it anyway (in a fresh work directory)
        assert stage_figure.main([*setup.args, '--allow-older']) == 0
        manifest = json.loads((setup.outbox / f'{NAME}.manifest.json').read_text())
        assert manifest['data_through'] == '1996-12-10T18:00:00Z' and checks(setup.outbox)


@pytest.mark.parametrize('failing_rename', [1, 2, 3, 4])
def test_interrupted_publish_is_refused_by_the_pull_and_a_retry_repairs_it(
        setup, draw, pull, monkeypatch, failing_rename):
    assert stage_figure.main(setup.args) == 0
    old = snapshot(setup.outbox)
    assert pull().returncode == 0
    published = snapshot(pull.target)

    replace, renames = os.replace, []

    def interrupted(source, destination):
        if Path(destination).parent == setup.outbox:
            renames.append(Path(destination).name)
            if len(renames) == failing_rename:
                raise OSError('disk full')
        replace(source, destination)

    monkeypatch.setattr(os, 'replace', interrupted)
    with pytest.raises(OSError):
        stage_figure.main(setup.args)
    monkeypatch.setattr(os, 'replace', replace)
    assert renames == FILES[:failing_rename]  # figure, caption, manifest, then the .sha256
    assert subdirectories(setup.outbox) == []
    # the old commit marker remains: it matches the old files, or not the new ones
    assert (setup.outbox / f'{NAME}.sha256').read_bytes() == old[f'{NAME}.sha256']
    if failing_rename == 1:
        assert snapshot(setup.outbox) == old
    else:
        assert not checks(setup.outbox)
        result = pull()
        assert result.returncode == 1 and ' FAIL ' in result.log
    assert snapshot(pull.target) == published

    assert stage_figure.main(setup.args) == 0
    assert checks(setup.outbox)
    result = pull()
    assert result.returncode == 0 and ' OK ' in result.log
    assert current(pull.target) == snapshot(setup.outbox)


def test_stage_draws_the_figure_with_prun(setup, monkeypatch):
    # stage_figure's own options must not reach the conv figure code's argparse
    argv = ['stage_figure', *setup.args, '--min-matched-fraction', '0.9']
    monkeypatch.setattr(sys, 'argv', list(argv))
    assert stage_figure.main() == 0
    assert sys.argv == argv
    assert checks(setup.outbox)
    with Image.open(setup.outbox / f'{NAME}.png') as image:
        assert image.format == 'PNG' and min(image.size) >= 500
    text = (setup.outbox / f'{NAME}.manifest.json').read_text()
    assert json.loads(text)['data_coverage']['matched_cycles'] == len(CYCLES)
    assert SECRETS['SCORE_POSTGRESQL_DB_NAME'] not in text


# ---- onprem/score_pull.sh -------------------------------------------------------------------

def test_pull_publishes_a_checked_copy_then_reports_unchanged(pull):
    files = publish(pull.outbox, T1)
    result = pull()
    figure_sha = hashlib.sha256(files[f'{NAME}.png']).hexdigest()
    assert result.returncode == 0, result.stderr
    assert ' OK ' in result.log and f'data_through={T1}' in result.log
    assert f'sha256={figure_sha}' in result.log
    assert snapshot(pull.target) == files and checks(pull.target)
    assert subdirectories(pull.target) == [] and subdirectories(pull.root) == []

    result = pull()
    assert result.returncode == 0 and ' UNCHANGED ' in result.log
    assert snapshot(pull.target) == files


@pytest.mark.parametrize('damage, reason', [('truncated figure', 'checksums do not match'),
                                            ('changed manifest', 'checksums do not match'),
                                            ('missing caption', 'cannot copy'),
                                            ('unexpected file', 'unexpected file')])
def test_a_damaged_outbox_fails_without_touching_the_target(pull, damage, reason):
    publish(pull.outbox, T1)
    assert pull().returncode == 0
    published = snapshot(pull.target)
    publish(pull.outbox, T2)
    figure, manifest = pull.outbox / f'{NAME}.png', pull.outbox / f'{NAME}.manifest.json'
    if damage == 'truncated figure':  # an interrupted transfer
        figure.write_bytes(figure.read_bytes()[:100])
    elif damage == 'changed manifest':
        manifest.write_text(manifest.read_text().replace(T2, '1997-05-01T00:00:00Z'))
    elif damage == 'missing caption':
        (pull.outbox / f'{NAME}.txt').unlink()
    elif damage == 'unexpected file':
        script = pull.outbox / f'{NAME}.php'
        script.write_text('<?php ?>')
        with open(pull.outbox / f'{NAME}.sha256', 'a') as f:
            f.write(f'{hashlib.sha256(script.read_bytes()).hexdigest()}  {script.name}\n')

    result = pull()
    assert result.returncode == 1 and ' FAIL ' in result.log and reason in result.log
    assert snapshot(pull.target) == published
    assert subdirectories(pull.target) == [] and subdirectories(pull.root) == []

    # retry after the fix
    (pull.outbox / f'{NAME}.php').unlink(missing_ok=True)
    files = publish(pull.outbox, T2, allow_older=True)  # the damaged manifest had a later date
    result = pull()
    assert result.returncode == 0 and ' OK ' in result.log
    assert current(pull.target) == files and checks(pull.target)


def test_older_data_is_refused_unless_allowed(pull):
    publish(pull.outbox, T2)
    assert pull().returncode == 0
    published = snapshot(pull.target)
    older = publish(pull.outbox, T1, allow_older=True)
    result = pull()
    assert result.returncode == 1 and ' FAIL ' in result.log and 'earlier' in result.log
    assert snapshot(pull.target) == published

    result = pull('--allow-older')
    assert result.returncode == 0 and f'data_through={T1}' in result.log
    assert current(pull.target) == older


def test_check_stale(pull):
    result = pull('--check-stale', '24')
    assert result.returncode == 1 and result.stdout.startswith('STALE')
    two_hours_ago = datetime.now(timezone.utc) - timedelta(hours=2)
    publish(pull.outbox, T1, rendered=two_hours_ago.strftime('%Y-%m-%dT%H:%M:%SZ'))
    assert pull().returncode == 0

    result = pull('--check-stale', '24')
    assert result.returncode == 0 and result.stdout.startswith('FRESH') and T1 in result.stdout
    result = pull('--check-stale', '1')
    assert result.returncode == 1 and result.stdout.startswith('STALE') and T1 in result.stdout


def test_rollback_restores_the_previous_copy_and_holds_pulls(pull):
    result = pull('--rollback')
    assert result.returncode == 1 and 'nothing restored' in result.log
    first = publish(pull.outbox, T1)
    assert pull().returncode == 0
    second = publish(pull.outbox, T2, caption=False)
    assert pull().returncode == 0
    assert current(pull.target) == second  # the old caption is gone too

    result = pull('--rollback')
    assert result.returncode == 0 and ' ROLLBACK ' in result.log
    assert current(pull.target) == first and checks(pull.target)
    hold = pull.root / f'{NAME}.hold'
    assert hold.is_file()
    result = pull()
    assert result.returncode == 0 and ' SKIP ' in result.log
    assert current(pull.target) == first

    hold.unlink()
    assert pull().returncode == 0
    assert current(pull.target) == second

    # a damaged previous copy is not restored
    (pull.target / f'{NAME}.prev.png').write_bytes(b'damaged')
    before = snapshot(pull.target)
    result = pull('--rollback')
    assert result.returncode == 1 and 'nothing restored' in result.log
    assert snapshot(pull.target) == before


def test_another_run_holding_the_lock_makes_a_pull_skip(pull):
    publish(pull.outbox, T1)
    pull.root.mkdir()
    with open(pull.root / 'score_pull.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = pull()
    assert result.returncode == 0 and ' SKIP ' in result.log
    assert snapshot(pull.target) == {}


def test_remote_mode_copies_with_scp(pull, tmp_path):
    files = publish(pull.outbox, T1)
    bin_dir, calls, key = tmp_path / 'bin', tmp_path / 'scp_calls', tmp_path / 'KEY'
    bin_dir.mkdir()
    key.write_text('not a key')
    scp = bin_dir / 'scp'
    # stand-in scp: copies HOST:PATH (the second-last argument) to the last argument
    scp.write_text(f'#!/bin/bash\necho "$*" >> {calls}\n'
                   '[[ -z ${SCP_FAILS:-} ]] || { echo "$SCP_FAILS" >&2; exit 1; }\n'
                   'source=${@: -2:1}\ncp "${source#*:}" "${@: -1}"\n')
    scp.chmod(0o755)
    remote = dict(SCORE_REMOTE='user@cluster.example', SCORE_SSH_KEY=str(key),
                  PATH=f'{bin_dir}:{os.environ["PATH"]}')

    result = pull(**remote, SCP_FAILS='Permission denied (publickey).')
    assert result.returncode == 1 and 'Permission denied' in result.log
    assert snapshot(pull.target) == {}

    result = pull(**remote)
    assert result.returncode == 0 and ' OK ' in result.log
    assert snapshot(pull.target) == files
    copied = calls.read_text().splitlines()[1:]
    assert [line.split()[-2] for line in copied] == \
        [f'user@cluster.example:{pull.outbox}/{file}' for file in (FILES[3], *FILES[:3])]
    assert all(f'-i {key}' in line and '-o BatchMode=yes' in line for line in copied)
