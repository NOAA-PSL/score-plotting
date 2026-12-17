#!/usr/bin/env python

"""Run one production figure type for one stream, with dates from
plot_config.yaml.

usage:
    python -m score_plotting.core_scripts.plot_stream list
    [mpiexec] python -m score_plotting.core_scripts.plot_stream FIGURE STREAM [figure args] output_dir

    FIGURE is one of: conv, radiance, radiance_daily, soca, obs_usage
    STREAM is a key under 'streams:' in plot_config.yaml (e.g. 2023, overlap)
    [figure args] are passed through, e.g. --gsi_stage 2 or --sensor mws

obs_usage runs score-monitoring's obs_usage_dashboard.py (score-monitoring #39)
for the stream's obs_usage experiment, from the records its cylc workflow
writes to $OBS_USAGE_ARCHIVE_DIR (default $SCORE_PLOTTING_RESULTS/obs_usage_archive,
or /media/darr/results/obs_usage_archive). The script is found in
$SCORE_MONITORING_DIR/scripts (default /media/darr/src/score-monitoring). It draws
the monthly overview and one page per month, redrawing only pages whose records
changed; [figure args] are passed to the dashboard (e.g. --width 4.5).
"""

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from score_plotting.core_scripts import plot_config

FIGURES = ('conv', 'radiance', 'radiance_daily', 'soca', 'obs_usage')

DAILY_SENSOR_LIST = [
    # microwave sounders:
    'amsua',
    'amsub',
    'atms',
    'ssmi',
    'ssmis',
    # infrared sounders:
    'airs',
    # TIROS operational vertical sounders (TOVS):
    'hirs2',
    'hirs3',
    'hirs4',
    'ssu',
    'msu',
    # Advanced Very-High-Resolution Radiometers:
    'avhrr2',
    'avhrr3',
    # others
    'gmi',
    'mhs',
    'saphir',
    'sndr',
    'sndrD1',
    'sndrD2',
    'sndrD3',
    'sndrD4',
    'amsre',
    'amrs2',
    'tmi'
]

def obs_usage_months(stream):
    """Return the first and last month ('YYYY-MM') of a stream's obs usage dashboard."""
    start, stop = (datetime.strptime(date, '%Y-%m-%d %H:%M:%S')
                   for date in plot_config.stream_dates(stream, 'obs_usage'))
    return f'{start:%Y-%m}', f'{stop - timedelta(seconds=1):%Y-%m}'


def run_obs_usage(stream, args):
    """Draw a stream's observation usage dashboard; args are [dashboard options] output_dir.

    Does nothing (returns None) if the stream has no obs_usage experiment, and
    exits with an error if the experiment has no records in the archive (a moved
    or missing archive must not leave the old figures looking current);
    otherwise returns the dashboard commands.
    The figures are PNGs for the web unless $SCORE_FIGURE_FORMATS (e.g. "png pdf")
    or a --format option says otherwise.
    """
    experiment = (plot_config.get_stream(stream).get('obs_usage') or {}).get('experiment')
    if not experiment:
        print(f'stream {stream}: no obs_usage experiment in plot_config.yaml; skipped')
        return None
    if not args:
        sys.exit('usage: plot_stream obs_usage STREAM [dashboard options] output_dir')
    *options, output_dir = args
    monitoring = Path(os.getenv('SCORE_MONITORING_DIR', '/media/darr/src/score-monitoring'))
    script = monitoring / 'scripts' / 'obs_usage_dashboard.py'
    if not script.is_file():
        sys.exit(f'{script} not found: set SCORE_MONITORING_DIR to a score-monitoring '
                 'checkout with the obs usage dashboard (score-monitoring #39)')
    results = os.getenv('SCORE_PLOTTING_RESULTS', '/media/darr/results')
    archive = os.getenv('OBS_USAGE_ARCHIVE_DIR') or os.path.join(results, 'obs_usage_archive')
    if not os.path.isdir(os.path.join(os.path.expanduser(archive), experiment)):
        sys.exit(f'stream {stream}: no obs usage records for {experiment} in {archive}; '
                 'dashboard not updated')
    start, end = obs_usage_months(stream)
    label = ((plot_config.load().get('experiments') or {}).get(experiment) or {}).get('label')
    formats = os.getenv('SCORE_FIGURE_FORMATS', 'png').replace(',', ' ').split()
    command = [sys.executable, str(script), '--archive', archive, '--experiment', experiment,
               '--start', start, '--end', end, '--title', label or experiment,
               '--changed-only', '--output-dir', output_dir, '--format', *formats, *options]
    commands = [command + ['--resolution', 'month'], command + ['--resolution', 'cycle']]
    for command in commands:
        subprocess.run(command, check=True)
    return commands


def run(figure, stream):
    """Make one figure type for one stream, with the stream's dates from plot_config.yaml.

    For conv figures, the stream's optional conv_pressure_bin_experiments replace the
    default pair of experiments in the pressure-level figures.
    """
    if figure == 'conv':
        from score_plotting.core_scripts import plot_gsi_conv_fit_to_obs_scout_v2
        start_date, stop_date = plot_config.stream_dates(stream, 'conv')
        kwargs = {}
        pair = plot_config.get_stream(stream).get('conv_pressure_bin_experiments')
        if pair:
            kwargs['experiment_list'] = list(pair)
        plot_gsi_conv_fit_to_obs_scout_v2.run(start_date=start_date,
                                              stop_date=stop_date, **kwargs)
    elif figure in ('radiance', 'radiance_daily'):
        from score_plotting.core_scripts import plot_gsi_radiance_fit_to_obs
        start_date, stop_date = plot_config.stream_dates(stream, 'radiance')
        sensor_list = DAILY_SENSOR_LIST if figure == 'radiance_daily' else None
        plot_gsi_radiance_fit_to_obs.prun(sensor_list=sensor_list,
                                          start_date=start_date,
                                          stop_date=stop_date)
    elif figure == 'obs_usage':
        run_obs_usage(stream, sys.argv[1:])
    elif figure == 'soca':
        from score_plotting.core_scripts import plot_soca_diags_fit_to_obs
        start_date, stop_date = plot_config.stream_dates(stream, 'soca')
        plot_soca_diags_fit_to_obs.main(start_date=start_date,
                                        stop_date=stop_date)
    else:
        raise ValueError(f'unknown figure type {figure!r}; choose from {FIGURES}')

def main():
    """Command-line entry point; see the module docstring for usage."""
    if len(sys.argv) > 1 and sys.argv[1] == 'list':
        print(' '.join(plot_config.stream_names()))
        return
    if len(sys.argv) < 3 or sys.argv[1] not in FIGURES:
        sys.exit(__doc__)
    figure, stream = sys.argv[1], sys.argv[2]
    plot_config.get_stream(stream)
    # remove our own arguments so the figure module's argparse sees only its own
    del sys.argv[1:3]
    run(figure, stream)

if __name__ == '__main__':
    main()
