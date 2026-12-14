#!/usr/bin/env python

"""Stage one monitoring figure for the website: render it, check it and publish
it to an outbox, from which the on-prem server pulls it (onprem/score_pull.sh).

usage:
    mpiexec -n 1 python -m score_plotting.core_scripts.stage_figure [options]
    (batch_scripts/stage_conv_t_omb_overlap.sbatch; see cron/README.md)

The diagnostic conv_t_omb_overlap is the conventional temperature O-B
pressure-bin figure of the overlap stream, type_all_gdas_gsi_conv_asm_fit_t_data_omb.png:
observation type 'all', fit_t_data, GSI stage 1, 6-hourly cycles, 8-day running
means, for the stream's conv_pressure_bin_experiments in plot_config.yaml
(differences are the first minus the second), over the stream's conv window.

Steps; any failure exits with status 1 and leaves the published files as they were:
  1. Coverage: the unsmoothed 'asm' count, bias and rms records of both
     experiments are read from score-db; common cycles are the 6-hourly cycles of
     the window where both experiments have all three. It fails without a common
     cycle, or if fewer than --min-matched-fraction of the cycles from the first
     to the last common cycle are matched. data_through is the last common cycle.
  2. Render: plot_gsi_conv_fit_to_obs.prun draws this one figure (and its
     seasonal companion, which is not staged) into a fresh work directory,
     $SCORE_PLOTTING_RESULTS/staging/work/<SLURM_JOB_ID or UTC time>/. The PNG
     must have been written by this run, open and have sane dimensions.
  3. Publish to $SCORE_PLOTTING_RESULTS/outbox/<diagnostic>/:
         NAME.png            the figure
         NAME.txt            its caption, if the figure code writes one
         NAME.manifest.json  what the figure shows and the data it was drawn from
         NAME.sha256         sha256sum of the files above; the commit marker
     Refused if data_through is earlier than in the published manifest (unless
     --allow-older). The files are written to a temporary directory in the
     outbox and renamed into place in that order, the .sha256 file last, so an
     interrupted publish leaves a .sha256 file that does not match and the pull
     refuses it; the next run repairs it. The work directory is removed after a
     successful run and kept after a failure.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from score_plotting.core_scripts import plot_config

STATS = ('count', 'bias', 'rms')
TIME_FORMAT = '%Y-%m-%dT%H:%M:%SZ'
MIN_PIXELS, MAX_PIXELS = 500, 20000
# temporary publish directories left by a killed run are removed after a day
STALE_SECONDS = 86400
# settings whose values must never appear in a manifest (score-db reads them from its .env)
SECRET_SETTINGS = ('SCORE_POSTGRESQL_DB_NAME', 'SCORE_POSTGRESQL_DB_ENDPOINT',
                   'SCORE_POSTGRESQL_DB_USERNAME', 'SCORE_POSTGRESQL_DB_PASSWORD')


class StageError(Exception):
    """A check failed; nothing was published."""


@dataclasses.dataclass(frozen=True)
class Diagnostic:
    """One pressure-bin figure of plot_gsi_conv_fit_to_obs for the experiment pair of a stream."""
    id: str
    stream: str
    variable: str
    sensor: str
    gsi_stage: int
    description: str
    da_cycle: float = 6.
    days_to_smooth: float = 8.

    @property
    def name(self):
        """Base name of the figure file, as plot_gsi_conv_fit_to_obs.finalize_fig names it."""
        departure = 'omb' if self.gsi_stage == 1 else 'oma'
        return f'type_{self.sensor}_gdas_gsi_conv_asm_{self.variable}_{departure}'

    @property
    def metrics(self):
        return [f'{stat}_{self.variable}_{self.sensor}_GSIstage_{self.gsi_stage}'
                for stat in STATS]


DIAGNOSTICS = {d.id: d for d in [
    Diagnostic('conv_t_omb_overlap', stream='overlap', variable='fit_t_data', sensor='all',
               gsi_stage=1,
               description='GSI conventional temperature observation minus background '
                           '(Ob - Bg), all observation types, by pressure layer'),
]}


def utc_now(fmt=TIME_FORMAT):
    return datetime.now(timezone.utc).strftime(fmt)


def utc(time_stamp):
    """A naive UTC time stamp as 'YYYY-MM-DDTHH:MM:SSZ'."""
    return pd.Timestamp(time_stamp).strftime(TIME_FORMAT)


def stream_experiments(stream):
    pair = plot_config.get_stream(stream).get('conv_pressure_bin_experiments') or []
    if len(pair) != 2:
        raise StageError(f'stream {stream}: conv_pressure_bin_experiments must name two '
                         'experiments in plot_config.yaml')
    return tuple(pair)


def coverage(records, experiments, metrics, start, stop, cycle_hours=6.):
    """Common cycles of the experiments in score-db array-metric records.

    Only 'asm' records count. The cycles are the figure's time grid, every
    cycle_hours from start to stop; a cycle is common when every experiment has
    records of every metric. Records are not smoothed, so a missing cycle is one
    missing record, not the wider gap it leaves in the running means.

    Returns a dict: first_common_cycle and last_common_cycle (None if there is
    none), matched_cycles, cycles_first_to_last, matched_fraction, and
    missing_cycles: per experiment, the cycles from the first to the last common
    cycle it lacks. Times are 'YYYY-MM-DDTHH:MM:SSZ'.
    """
    grid = pd.date_range(start, stop, freq=pd.Timedelta(hours=cycle_hours))
    present = {experiment: np.zeros(len(grid), bool) for experiment in experiments}
    if len(records):
        if 'usage' in records:
            records = records[records['usage'] == 'asm']
        times = pd.to_datetime(records['time_valid'])
        for experiment in experiments:
            have = np.ones(len(grid), bool)
            for metric in metrics:
                rows = (records['expt_name'] == experiment) & (records['metric_name'] == metric)
                have &= grid.isin(times[rows])
            present[experiment] = have
    common = grid[np.logical_and.reduce(list(present.values()))]
    if common.empty:
        return {'first_common_cycle': None, 'last_common_cycle': None, 'matched_cycles': 0,
                'cycles_first_to_last': 0, 'matched_fraction': 0.,
                'missing_cycles': {experiment: [] for experiment in experiments}}
    span = (grid >= common[0]) & (grid <= common[-1])
    return {
        'first_common_cycle': utc(common[0]),
        'last_common_cycle': utc(common[-1]),
        'matched_cycles': len(common),
        'cycles_first_to_last': int(span.sum()),
        'matched_fraction': round(len(common) / int(span.sum()), 6),
        'missing_cycles': {experiment: [utc(t) for t in grid[span & ~present[experiment]]]
                           for experiment in experiments},
    }


def read_coverage(diagnostic, experiments, start, stop):
    """coverage() of the diagnostic's records in score-db (run on a compute node)."""
    from score_plotting.core_scripts import gsistats_conv_timeseries
    try:
        records = gsistats_conv_timeseries.get_data_frame(
            list(experiments), diagnostic.metrics, start_date=start, stop_date=stop, array=True)
    except KeyError as err:
        # score-db leaves 'records' out of its response when there are none or the request failed
        raise StageError(f'no records from score-db for {", ".join(experiments)} '
                         f'(missing {err})') from err
    return coverage(records, experiments, diagnostic.metrics, start, stop, diagnostic.da_cycle)


def describe_coverage(cov):
    missing = []
    for experiment, times in cov['missing_cycles'].items():
        listed = ', '.join(times[:5]) + (', ...' if len(times) > 5 else '')
        missing.append(f'{experiment} {len(times)}' + (f' ({listed})' if times else ''))
    return (f"{cov['matched_cycles']} common cycles of the {cov['cycles_first_to_last']} from "
            f"{cov['first_common_cycle']} to {cov['last_common_cycle']}; missing: "
            + '; '.join(missing))


def check_coverage(cov, min_matched_fraction):
    if not cov['matched_cycles']:
        raise StageError('no cycle with records of both experiments in the window')
    if cov['matched_cycles'] < min_matched_fraction * cov['cycles_first_to_last']:
        raise StageError(f"only {cov['matched_cycles']} of the {cov['cycles_first_to_last']} "
                         f"cycles from {cov['first_common_cycle']} to {cov['last_common_cycle']} "
                         f'have records of both experiments (minimum {min_matched_fraction:g})')


@contextlib.contextmanager
def command_line(args):
    """Set sys.argv to [program, *args] in the block: the conv figure code reads its options there."""
    saved = sys.argv
    sys.argv = [saved[0] if saved else 'stage_figure', *map(str, args)]
    try:
        yield
    finally:
        sys.argv = saved


def render(diagnostic, experiments, start, stop, work_dir):
    """Draw the diagnostic's figure into work_dir with plot_gsi_conv_fit_to_obs.prun.

    Only this figure (and the seasonal figure prun draws with it): the
    experiment pair, the diagnostic's variable, observation type and GSI stage,
    and the window. Returns the experiments' labels in the figure.
    """
    from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs as conv
    if conv.MPI.COMM_WORLD.Get_size() != 1:
        raise StageError('run with a single MPI rank (mpiexec -n 1)')
    with command_line([work_dir, '--gsi_stage', diagnostic.gsi_stage,
                       '--da_cycle', diagnostic.da_cycle,
                       '--days_to_smooth', diagnostic.days_to_smooth]):
        labels = conv.config()[1]
        conv.prun(experiment_list=list(experiments), sensor_list=[diagnostic.sensor],
                  variable_list=[diagnostic.variable], start_date=start, stop_date=stop,
                  pressure_bins=True)
    return {experiment: labels.get(experiment, experiment) for experiment in experiments}


def check_png(path, written_after):
    """(width, height) of the PNG at path; StageError unless this run wrote it and it
    opens with sane dimensions."""
    from PIL import Image
    if not path.is_file():
        raise StageError(f'{path.name} was not drawn')
    if path.stat().st_mtime < written_after:
        raise StageError(f'{path.name} was not written by this run')
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            kind, size = image.format, image.size
    except Exception as err:  # PIL raises several kinds for broken or truncated files
        raise StageError(f'{path.name} does not open as an image: {err}') from err
    if kind != 'PNG' or not all(MIN_PIXELS <= n <= MAX_PIXELS for n in size):
        raise StageError(f'{path.name} is a {kind} image of {size[0]} x {size[1]} pixels; '
                         f'expected a PNG with sides of {MIN_PIXELS} to {MAX_PIXELS} pixels')
    return size


def code_revision():
    """git describe --always --dirty of the checkout this code runs from, or 'unknown'."""
    try:
        result = subprocess.run(['git', 'describe', '--always', '--dirty'],
                                cwd=Path(__file__).resolve().parent,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    return (result.returncode == 0 and result.stdout.strip()) or 'unknown'


def build_manifest(diagnostic, experiments, labels, window, cov, rendered_at, caption):
    """The manifest of a staged figure; publish() adds the files' checksums and sizes."""
    first, second = experiments
    return {
        'diagnostic': diagnostic.id,
        'description': diagnostic.description,
        'figure': f'{diagnostic.name}.png',
        'caption': f'{diagnostic.name}.txt' if caption else None,
        'experiments': [{'name': e, 'label': labels[e]} for e in experiments],
        'difference': {'definition': 'first minus second', 'first': first, 'second': second,
                       'label': f'{labels[first]} minus {labels[second]}'},
        'observation_type': diagnostic.sensor,
        'variable': diagnostic.variable,
        'gsi_stage': diagnostic.gsi_stage,
        'cycle_hours': diagnostic.da_cycle,
        'running_mean_days': diagnostic.days_to_smooth,
        'configured_window': {'stream': diagnostic.stream,
                              'start': utc(window[0]), 'stop': utc(window[1])},
        'data_coverage': {'records': "unsmoothed 'asm' records of " + ', '.join(diagnostic.metrics),
                          **cov},
        'data_through': cov['last_common_cycle'],
        'rendered_at': rendered_at,
        'code_revision': code_revision(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
    }


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_file(path, data=None, source=None):
    """Write data (bytes), or a copy of the file source, to path and flush it to disk."""
    with open(path, 'wb') as f:
        if source is None:
            f.write(data)
        else:
            with open(source, 'rb') as s:
                shutil.copyfileobj(s, f)
        f.flush()
        os.fsync(f.fileno())


def check_no_secrets(text):
    """StageError if text holds a database setting, this host's name or an e-mail address."""
    found = [name for name in SECRET_SETTINGS if len(os.environ.get(name, '')) >= 3
             and os.environ[name] in text]
    host = socket.gethostname()
    if len(host) >= 4 and host in text:
        found.append('the host name')
    if '@' in text:
        found.append("'@'")
    if found:
        raise StageError(f'the manifest would contain {", ".join(found)}; not published')


def published_data_through(manifest_path):
    """data_through of a published manifest, or None if there is none or it cannot be read."""
    try:
        value = json.loads(manifest_path.read_text())['data_through']
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError) as err:
        print(f'stage_figure: warning: cannot read data_through of {manifest_path}: {err!r}',
              file=sys.stderr, flush=True)
        return None
    if not (isinstance(value, str) and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', value)):
        print(f'stage_figure: warning: {manifest_path}: unexpected data_through {value!r}',
              file=sys.stderr, flush=True)
        return None
    return value


def publish(outbox, name, figure, caption, manifest, allow_older=False):
    """Publish the figure (and caption), its manifest and NAME.sha256 to outbox.

    The files are written to a temporary directory in outbox and renamed into
    place: NAME.png and NAME.txt, then NAME.manifest.json, then NAME.sha256.
    Returns the manifest with the files' sha256 and sizes.
    """
    outbox.mkdir(parents=True, exist_ok=True)
    previous = published_data_through(outbox / f'{name}.manifest.json')
    if previous and manifest['data_through'] < previous and not allow_older:
        raise StageError(f"data_through {manifest['data_through']} is earlier than the "
                         f'published {previous} (--allow-older publishes it)')
    for leftover in outbox.glob('.incoming-*'):
        if leftover.is_dir() and time.time() - leftover.stat().st_mtime > STALE_SECONDS:
            shutil.rmtree(leftover, ignore_errors=True)
    incoming = Path(tempfile.mkdtemp(prefix='.incoming-', dir=outbox))
    try:
        files = [(figure, f'{name}.png')] + ([(caption, f'{name}.txt')] if caption else [])
        for source, file in files:
            write_file(incoming / file, source=source)
        manifest = dict(manifest, files={
            file: {'sha256': sha256(incoming / file), 'bytes': (incoming / file).stat().st_size}
            for _, file in files})
        text = json.dumps(manifest, indent=2) + '\n'
        check_no_secrets(text)
        write_file(incoming / f'{name}.manifest.json', text.encode())
        order = [file for _, file in files] + [f'{name}.manifest.json']
        write_file(incoming / f'{name}.sha256',
                   ''.join(f'{sha256(incoming / file)}  {file}\n' for file in order).encode())
        for file in order + [f'{name}.sha256']:
            os.replace(incoming / file, outbox / file)
        if not caption:
            (outbox / f'{name}.txt').unlink(missing_ok=True)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    return manifest


def fresh_directory(parent, name):
    parent.mkdir(parents=True, exist_ok=True)
    for n in range(100):
        path = parent / (name if n == 0 else f'{name}.{n}')
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise StageError(f'cannot make a fresh work directory {parent / name}')


def stage(diagnostic, results, min_matched_fraction=0.95, allow_older=False, keep_work=False):
    """Render, check and publish one diagnostic (see the module docstring).

    Returns the published manifest; raises StageError when a check fails.
    """
    start, stop = plot_config.stream_dates(diagnostic.stream, 'conv')
    experiments = stream_experiments(diagnostic.stream)
    print(f'stage_figure: {diagnostic.id}: {" minus ".join(experiments)}, window {start} to '
          f'{stop}', flush=True)

    # coverage is read before drawing: the figure has at least these records, so
    # data_through never claims more than it shows
    cov = read_coverage(diagnostic, experiments, start, stop)
    print(f'stage_figure: coverage: {describe_coverage(cov)}', flush=True)
    check_coverage(cov, min_matched_fraction)

    work = fresh_directory(Path(results) / 'staging' / 'work',
                           os.environ.get('SLURM_JOB_ID') or utc_now('%Y%m%dT%H%M%SZ'))
    began = work.stat().st_mtime
    print(f'stage_figure: drawing in {work}', flush=True)
    labels = render(diagnostic, experiments, start, stop, work)
    rendered_at = utc_now()
    figure = work / f'{diagnostic.name}.png'
    width, height = check_png(figure, began)
    caption = work / f'{diagnostic.name}.txt'
    caption = caption if caption.is_file() else None
    print(f'stage_figure: drew {figure.name} ({width} x {height} pixels)'
          + (f' and {caption.name}' if caption else ''), flush=True)

    manifest = build_manifest(diagnostic, experiments, labels, (start, stop), cov,
                              rendered_at, caption)
    manifest = publish(Path(results) / 'outbox' / diagnostic.id, diagnostic.name, figure,
                       caption, manifest, allow_older)
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return manifest


def fraction(value):
    value = float(value)
    if not 0. < value <= 1.:
        raise argparse.ArgumentTypeError('must be greater than 0 and at most 1')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Render one figure, check it and the data coverage, and publish it '
                    'with a manifest and checksums to $SCORE_PLOTTING_RESULTS/outbox/DIAGNOSTIC/.')
    parser.add_argument('--diagnostic', choices=sorted(DIAGNOSTICS), default='conv_t_omb_overlap',
                        help='figure to stage (default: %(default)s)')
    parser.add_argument('--results', type=Path,
                        default=Path(os.environ.get('SCORE_PLOTTING_RESULTS', '/media/darr/results')),
                        help='results directory, with staging/work/ and outbox/ '
                             '(default: $SCORE_PLOTTING_RESULTS or /media/darr/results)')
    parser.add_argument('--min-matched-fraction', type=fraction, default=0.95,
                        help='minimum fraction of the cycles from the first to the last common '
                             'cycle that both experiments have (default: %(default)s)')
    parser.add_argument('--allow-older', action='store_true',
                        help='publish even if data_through is earlier than in the published manifest')
    parser.add_argument('--keep-work', action='store_true',
                        help='keep the work directory after a successful run')
    return parser.parse_args(argv)


def main(argv=None):
    """Command-line entry point; returns the exit status (0: published, 1: failed)."""
    args = parse_args(argv)
    diagnostic = DIAGNOSTICS[args.diagnostic]
    try:
        manifest = stage(diagnostic, args.results, args.min_matched_fraction,
                         args.allow_older, args.keep_work)
    except StageError as err:
        print(f'stage_figure: FAIL {diagnostic.id}: {err}', file=sys.stderr, flush=True)
        return 1
    figure = manifest['files'][manifest['figure']]
    print(f"stage_figure: OK {diagnostic.id}: data_through {manifest['data_through']}, "
          f"{manifest['figure']} sha256 {figure['sha256']}, published to "
          f"{Path(args.results) / 'outbox' / diagnostic.id}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
