#!/usr/bin/env python

"""Run one production figure type for one stream, with dates from
plot_config.yaml.

usage:
    python -m score_plotting.core_scripts.plot_stream list
    [mpiexec] python -m score_plotting.core_scripts.plot_stream FIGURE STREAM [figure args] output_dir

    FIGURE is one of: conv, radiance, radiance_daily, soca
    STREAM is a key under 'streams:' in plot_config.yaml (e.g. 2023, overlap)
    [figure args] are passed through, e.g. --gsi_stage 2 or --sensor mws
"""

import sys

from score_plotting.core_scripts import plot_config

FIGURES = ('conv', 'radiance', 'radiance_daily', 'soca')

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
