"""cron/crontab, cron/submit.sh, scout_movies and the obs_usage stream figures (no Slurm needed)."""

import os
import re
import subprocess
import sys
from pathlib import Path
from time import sleep

import pytest

from score_plotting.core_scripts import plot_stream, scout_movies

REPO = Path(__file__).resolve().parents[1]
SUBMIT = REPO / 'cron' / 'submit.sh'
INSTALL = REPO / 'cron' / 'install.sh'


def write_script(path, text):
    path.write_text('#!/bin/bash\n' + text)
    path.chmod(0o755)


@pytest.fixture
def slurm(tmp_path):
    """Stand-in squeue and sbatch that log their arguments; SQUEUE_OUT sets the queue."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    calls = tmp_path / 'calls'
    write_script(bin_dir / 'squeue', f'echo "squeue $*" >> {calls}\nprintf "%s" "$SQUEUE_OUT"\n')
    write_script(bin_dir / 'sbatch', f'echo "sbatch $* (cwd $PWD)" >> {calls}\n'
                                     f'echo "job env SCORE_PLOTTING=$SCORE_PLOTTING" >> {calls}\n'
                                     'echo "4242;cluster"\n')
    env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}', USER='tester',
               SCORE_PLOTTING_RESULTS=str(tmp_path / 'results'), SQUEUE_OUT='',
               SCORE_PLOTTING_SBATCH_OPTIONS='')

    def run(*args, **extra_env):
        result = subprocess.run(['bash', str(SUBMIT), *args], env=dict(env, **extra_env),
                                capture_output=True, text=True, timeout=30)
        result.calls = calls.read_text().splitlines() if calls.exists() else []
        calls.unlink(missing_ok=True)
        return result

    run.log_dir = tmp_path / 'results' / 'logs' / 'batch'
    return run


def test_submit_is_quiet_logs_and_runs_from_log_dir(slurm):
    result = slurm('plot_gdas_ocean_diags_fit_to_obs', '--partition=batch',
                   SCORE_PLOTTING_SBATCH_OPTIONS='--mail-type=FAIL')
    assert result.returncode == 0 and result.stdout == '' and result.stderr == ''
    assert result.calls[0] == ('squeue --noheader --user=tester --name=gdas_ocean_diags_plots '
                               '--format=%i %Z')
    script = REPO / 'batch_scripts' / 'plot_gdas_ocean_diags_fit_to_obs.sbatch'
    assert result.calls[1] == (f'sbatch --parsable --mail-type=FAIL --partition=batch {script} '
                               f'(cwd {slurm.log_dir})')
    assert result.calls[2] == f'job env SCORE_PLOTTING={REPO}'
    assert 'submitted job 4242' in (slurm.log_dir / 'submit.log').read_text()


def test_submit_skips_a_job_that_is_still_queued(slurm):
    slurm.log_dir.mkdir(parents=True)
    queue = f'101 {slurm.log_dir}\n102 {slurm.log_dir}\n'
    result = slurm('plot_gsi_conv_fit_to_obs', SQUEUE_OUT=queue)
    assert result.returncode == 0
    assert 'still queued or running (101 102)' in result.stderr
    assert not any(call.startswith('sbatch') for call in result.calls)


def test_submit_ignores_the_same_job_of_another_checkout(slurm):
    result = slurm('plot_gsi_conv_fit_to_obs', SQUEUE_OUT='101 /home/someone\n')
    assert result.returncode == 0 and result.stderr == ''
    assert any(call.startswith('sbatch') for call in result.calls)


def test_submit_rejects_unknown_jobs(slurm):
    for job in ('no_such_job', '../etc/passwd'):
        result = slurm(job)
        assert result.returncode == 1 and result.calls == []


def test_submit_prunes_old_job_logs(slurm):
    slurm.log_dir.mkdir(parents=True)
    old, new = slurm.log_dir / 'plot_gsi1.log', slurm.log_dir / 'plot_gsi2.log'
    for path in (old, new):
        path.write_text('x')
    os.utime(old, (0, 0))
    assert slurm('make_scout_movies', SCORE_PLOTTING_LOG_DAYS='60').returncode == 0
    assert new.exists() and not old.exists()


def crontab_entries():
    lines = (REPO / 'cron' / 'crontab').read_text().splitlines()
    return [line for line in lines if re.match(r'^[0-9*]', line)]


def test_crontab_jobs_exist_and_keep_their_times():
    entries = crontab_entries()
    jobs = {}
    for line in entries:
        if 'crontab -l' in line:  # the hourly copy of the crontab (test below)
            continue
        minute, hour, *_ = line.split()
        match = re.search(r'submit\.sh (\S+)', line)
        if match:
            jobs[match.group(1)] = (int(hour), int(minute))
            assert (REPO / 'batch_scripts' / f'{match.group(1)}.sbatch').is_file(), line
        else:
            pytest.fail(f'job not run through cron/submit.sh (compute nodes): {line}')
    assert jobs == {
        'plot_gsi_conv_fit_to_obs': (11, 0),
        'plot_gsi_radiance_fit_to_obs_daily_update': (0, 0),
        'plot_gsi_radiance_fit_to_obs_serial': (22, 30),
        'plot_gdas_ocean_diags_fit_to_obs': (5, 30),
        'make_scout_movies': (9, 0),
        'plot_obs_usage_dashboard': (7, 15),
        'plot_replay_file_counts': (6, 5),
        'plot_replay_increments': (6, 25),
    }
    # backups stay off until their dry runs are reviewed (cron/README.md, Backups)
    lines = (REPO / 'cron' / 'crontab').read_text().splitlines()
    for job, (hour, minute) in {'backup_media_darr': (1, 0), 'backup_homes': (0, 45)}.items():
        assert any(re.fullmatch(rf'# {minute} +{hour} .*submit\.sh {job}', line) for line in lines), job


def run_backup(job, **settings):
    return subprocess.run(['bash', str(REPO / 'batch_scripts' / f'{job}.sbatch')],
                          env=dict(os.environ, **settings), capture_output=True, text=True)


def test_backup_adds_and_updates_but_never_deletes(tmp_path):
    source, dest, other_disk = tmp_path / 'darr', tmp_path / 'contrib', tmp_path / 'other_disk'
    for directory in ('share', 'results', 'src/repo/__pycache__', 'opt/micromamba/envs/env'):
        (source / directory).mkdir(parents=True)
    (source / 'share' / 'info.txt').write_text('info')
    (source / 'src' / 'repo' / 'code.py').write_text('code')
    (source / 'src' / 'repo' / '__pycache__' / 'code.pyc').write_text('pyc')
    (source / 'opt' / 'micromamba' / 'envs' / 'env' / 'python').write_text('python')
    (other_disk / 'figures').mkdir(parents=True)
    (other_disk / 'figures' / 'figure.png').write_text('png')
    (other_disk / 'data_raw').mkdir()
    (source / 'results' / 'figures').symlink_to(other_disk / 'figures')
    (source / 'data_raw').symlink_to(other_disk / 'data_raw')
    (source / 'changed.txt').write_text('old')
    (source / 'deleted.txt').write_text('deleted')
    settings = {'SCORE_BACKUP_SOURCE': str(source), 'SCORE_BACKUP_DEST': str(dest)}

    result = run_backup('backup_media_darr', **settings)
    assert result.returncode == 1 and 'does not exist' in result.stderr and not dest.exists()
    dest.mkdir()
    assert run_backup('backup_media_darr', **settings).returncode == 0
    (source / 'changed.txt').write_text('new version')
    (source / 'deleted.txt').unlink()
    (source / 'added.txt').write_text('added')
    assert run_backup('backup_media_darr', **settings).returncode == 0
    assert {p.name: p.read_text() for p in dest.glob('*.txt')} == {
        'changed.txt': 'new version', 'deleted.txt': 'deleted', 'added.txt': 'added'}
    assert (dest / 'share' / 'info.txt').read_text() == 'info'
    figures = dest / 'results' / 'figures'
    assert not figures.is_symlink() and (figures / 'figure.png').read_text() == 'png'
    assert (dest / 'src' / 'repo' / 'code.py').exists()
    assert not (dest / 'src' / 'repo' / '__pycache__').exists()
    assert not (dest / 'opt').exists() and not os.path.lexists(dest / 'data_raw')


def test_home_archives_are_full_then_incremental_and_restore(tmp_path):
    home, dest = tmp_path / 'home' / 'someone', tmp_path / 'backups'
    (home / '.cache').mkdir(parents=True)
    (home / '.cache' / 'big').write_text('cache')
    (home / 'notes.txt').write_text('first')
    settings = {'SCORE_BACKUP_HOMES': f'{home}/', 'SCORE_BACKUP_HOME_DEST': str(dest)}

    assert run_backup('backup_homes', **settings).returncode == 1 and not dest.exists()
    dest.mkdir()
    assert run_backup('backup_homes', **settings).returncode == 0
    sleep(1.1)  # archive names are to the second
    (home / 'notes.txt').write_text('second version')
    (home / 'new.txt').write_text('new')
    assert run_backup('backup_homes', **settings).returncode == 0
    full, incremental = sorted((dest / 'someone').glob('*.tar.gz'))
    assert full.name.endswith('_full.tar.gz') and incremental.name.endswith('_incr.tar.gz')
    assert oct(full.stat().st_mode & 0o777) == '0o600'
    restored = tmp_path / 'restored'
    restored.mkdir()
    for archive in (full, incremental):
        subprocess.run(['tar', '-xzf', archive, '--listed-incremental=/dev/null', '-C', restored],
                       check=True)
    assert (restored / 'someone' / 'notes.txt').read_text() == 'second version'
    assert (restored / 'someone' / 'new.txt').exists()
    assert not (restored / 'someone' / '.cache').exists()


def make_frames(directory, times, prefix='fv3pwv'):
    directory.mkdir(parents=True, exist_ok=True)
    for time in times:
        (directory / f'{prefix}_{time}.png').write_bytes(b'png')


def test_frames_are_in_time_order_and_newest_copy_wins(tmp_path):
    make_frames(tmp_path / 'install1' / 'run1' / '19970102T00', ['1997010200'])
    make_frames(tmp_path / 'install1' / 'run1' / '19961231T18', ['1996123118'])
    make_frames(tmp_path / 'install2' / 'run1' / '19970102T00', ['1997010200'])
    rerun = tmp_path / 'install2' / 'run1' / '19970102T00' / 'fv3pwv_1997010200.png'
    os.utime(rerun, (2e9, 2e9))
    frames, duplicates = scout_movies.select_frames([str(tmp_path / 'install*/run*/*/fv3pwv_*.png')])
    assert [Path(f).name for f in frames] == ['fv3pwv_1996123118.png', 'fv3pwv_1997010200.png']
    assert frames[1] == str(rerun) and duplicates == 1


@pytest.fixture
def ffmpeg(tmp_path, monkeypatch):
    """Stand-in ffmpeg: writes its frame count to the output, or fails if FAIL is set."""
    fake = tmp_path / 'ffmpeg'
    write_script(fake, 'if [ -n "$FAIL" ]; then echo broken >&2; exit 1; fi\n'
                       'while [ "$1" != -i ]; do shift; done\n'
                       'ls "$(dirname "$2")" | wc -l > "${@: -1}"\n')
    monkeypatch.setenv('FFMPEG', str(fake))


def test_movie_replaces_output_and_archives_the_old_one(tmp_path, ffmpeg):
    make_frames(tmp_path / 'work', ['1997010100', '1997010106'])
    (tmp_path / 'work' / 'fv3pwv_1997010100.txt').write_text('PWV. Map projection: Equal Earth.\n')
    out, archive = tmp_path / 'results' / 'fv3pwv.mpg', tmp_path / 'results' / 'movies'
    out.parent.mkdir()
    out.write_text('yesterday')
    out.with_suffix('.txt').write_text("yesterday's caption")
    status = scout_movies.main(['--archive-dir', str(archive), str(out),
                                str(tmp_path / 'work' / 'fv3pwv_*.png')])
    assert status == 0
    assert out.read_text().strip() == '2'
    assert (archive / 'fv3pwv.mpg').read_text() == 'yesterday'
    assert (archive / 'fv3pwv.txt').read_text() == "yesterday's caption"
    caption = out.with_suffix('.txt').read_text()
    assert caption.startswith('fv3pwv.mpg: 2 frames, 25 per second (0.1 s), one map per cycle '
                              'in time order, from 1997-01-01 00 UTC to 1997-01-01 06 UTC.')
    assert caption.endswith('PWV. Map projection: Equal Earth.\n')
    assert sorted(p.name for p in out.parent.iterdir()) == ['fv3pwv.mpg', 'fv3pwv.txt', 'movies']


def test_failed_movie_leaves_the_old_one(tmp_path, ffmpeg, monkeypatch):
    out = tmp_path / 'fv3pwv.mpg'
    out.write_text('yesterday')
    assert scout_movies.main([str(out), str(tmp_path / 'none_*.png')]) == 1
    make_frames(tmp_path / 'work', ['1997010100'])
    monkeypatch.setenv('FAIL', '1')
    assert scout_movies.main([str(out), str(tmp_path / 'work' / '*.png')]) == 1
    assert out.read_text() == 'yesterday'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['ffmpeg', 'fv3pwv.mpg', 'work']


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    """A stand-in score-monitoring checkout whose dashboard logs its arguments."""
    script = tmp_path / 'monitoring' / 'scripts' / 'obs_usage_dashboard.py'
    script.parent.mkdir(parents=True)
    script.write_text('import sys\nopen(sys.argv[0] + ".log", "a").write(" ".join(sys.argv[1:]) + "\\n")\n')
    archive = tmp_path / 'archive'
    monkeypatch.setenv('SCORE_MONITORING_DIR', str(tmp_path / 'monitoring'))
    monkeypatch.setenv('OBS_USAGE_ARCHIVE_DIR', str(archive))
    monkeypatch.delenv('SCORE_PLOTTING_CONFIG', raising=False)
    monkeypatch.delenv('SCORE_FIGURE_FORMATS', raising=False)
    return archive, Path(str(script) + '.log')


def test_obs_usage_dashboard_for_the_overlap_stream(dashboard):
    archive, log = dashboard
    (archive / '3dvar_coupledreanl_scoutrun_v2_overlap').mkdir(parents=True)
    assert plot_stream.obs_usage_months('overlap') == ('1996-12', '1997-05')
    assert plot_stream.run_obs_usage('overlap', ['--width', '4.5', '/out/overlap'])
    calls = log.read_text().splitlines()
    common = (f'--archive {archive} --experiment 3dvar_coupledreanl_scoutrun_v2_overlap '
              '--start 1996-12 --end 1997-05 --title scout-2-overlap --changed-only '
              '--output-dir /out/overlap --format png --width 4.5')
    assert calls == [common + ' --resolution month', common + ' --resolution cycle']


def test_obs_usage_skips_streams_without_experiment(dashboard, capsys):
    assert plot_stream.run_obs_usage('2023', ['/out']) is None
    assert 'no obs_usage experiment' in capsys.readouterr().out
    assert not dashboard[1].exists()


def test_obs_usage_fails_without_records(dashboard):
    """A missing archive fails the job instead of leaving old figures in place."""
    with pytest.raises(SystemExit, match='no obs usage records.*dashboard not updated'):
        plot_stream.run_obs_usage('overlap', ['/out'])
    assert not dashboard[1].exists()


def test_obs_usage_runs_from_the_command_line(dashboard, monkeypatch):
    archive, log = dashboard
    (archive / '3dvar_coupledreanl_scoutrun_v2_overlap').mkdir(parents=True)
    monkeypatch.setattr(sys, 'argv', ['plot_stream', 'obs_usage', 'overlap', '/out/x'])
    plot_stream.main()
    assert len(log.read_text().splitlines()) == 2


@pytest.fixture
def crontab(tmp_path):
    """Stand-in crontab command keeping the installed crontab in a file."""
    bin_dir = tmp_path / 'cronbin'
    bin_dir.mkdir()
    store = tmp_path / 'installed'
    write_script(bin_dir / 'crontab',
                 f'if [ "$1" = -l ]; then [ -f {store} ] || exit 1; cat {store}; '
                 f'else cat "$1" > {store}; fi\n')
    env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}', HOME=str(tmp_path),
               XDG_STATE_HOME=str(tmp_path / 'state'))

    def run(*args):
        return subprocess.run(['bash', str(INSTALL), *args], env=env, capture_output=True,
                              text=True, timeout=30)

    run.store = store
    return run


def blocks(text):
    return re.findall(r'^# BEGIN score-plotting (\S+)$', text, re.M)


def test_install_adds_a_named_block_and_keeps_other_lines(crontab):
    crontab.store.write_text('0 1 * * * echo other job\n')
    result = crontab('--name', 'beta', '--set',
                     'SCORE_MONITORING_DIR=/media/darr/src/score-monitor-beta')
    assert result.returncode == 0, result.stderr
    text = crontab.store.read_text()
    assert text.startswith('0 1 * * * echo other job\n')
    assert blocks(text) == ['beta']
    assert f'\nSCORE_PLOTTING={REPO}\n' in text
    assert '\nSCORE_MONITORING_DIR=/media/darr/src/score-monitor-beta\n' in text
    assert 'score-monitoring\n' not in text
    assert text.rstrip().endswith('# END score-plotting beta')
    assert len(list((crontab.store.parent / 'state' / 'score-plotting').iterdir())) == 1


def test_reinstall_replaces_only_its_block(crontab):
    assert crontab('--name', 'production').returncode == 0
    assert crontab('--name', 'beta').returncode == 0
    assert crontab('--name', 'beta', '--set', 'MAILTO=').returncode == 0
    text = crontab.store.read_text()
    assert blocks(text) == ['production', 'beta']
    assert text.count('\nMAILTO=\n') == 1
    assert crontab('--name', 'beta', '--remove').returncode == 0
    assert blocks(crontab.store.read_text()) == ['production']


def test_install_warns_about_jobs_scheduled_outside_the_block(crontab):
    crontab.store.write_text('0 11 * * * sbatch /media/darr/src/score-plot/batch_scripts/'
                             'plot_gsi_conv_fit_to_obs.sbatch\n')
    result = crontab('-n', '--name', 'beta')
    assert result.returncode == 0
    assert 'plot_gsi_conv_fit_to_obs is also scheduled outside this block' in result.stderr
    assert 'Dry run' in result.stdout and 'BEGIN' not in crontab.store.read_text()


def test_crontab_keeps_a_copy_of_itself_for_a_cluster_rebuild(crontab, tmp_path):
    copy_lines = [line for line in crontab_entries() if 'crontab -l' in line]
    assert len(copy_lines) == 1
    command = copy_lines[0].split(None, 5)[5]
    env = dict(os.environ, PATH=f'{tmp_path / "cronbin"}:{os.environ["PATH"]}',
               SCORE_PLOTTING_RESULTS=str(tmp_path / 'results'))
    copy = tmp_path / 'results' / 'logs' / 'crontab.txt'
    crontab.store.write_text('the installed crontab\n')
    subprocess.run(['bash', '-c', command], env=env, check=True)
    assert copy.read_text() == 'the installed crontab\n'
    crontab.store.unlink()  # no crontab, as after a rebuild: the copy is kept
    assert subprocess.run(['bash', '-c', command], env=env, capture_output=True).returncode != 0
    assert copy.read_text() == 'the installed crontab\n'


def test_install_rejects_bad_settings(crontab):
    assert crontab('--set', 'lower=x').returncode == 1
    assert crontab('--name', 'a b').returncode == 1
    assert not crontab.store.exists()
