#!/usr/bin/env python

"""Make a movie from the map frames of the scout monitoring workflow.

usage:
    python -m score_plotting.core_scripts.scout_movies [--rate 25] [--bitrate 2400k]
        [--archive-dir DIR] OUTPUT 'FRAME_GLOB' ['FRAME_GLOB' ...]

Frames matching the globs (quote them so the shell does not expand them) are
put in time order, using the YYYYMMDDHH or YYYYMMDDTHH time in each file name.
A frame found under several cylc installs or runs (e.g. a re-run cycle) is used
once, from the most recently written file. The movie is encoded with ffmpeg
($FFMPEG, default ffmpeg) into a temporary file next to OUTPUT, which then
replaces OUTPUT; the previous OUTPUT is first moved to --archive-dir. If there
are no frames or ffmpeg fails, OUTPUT is left unchanged and the exit status is 1.
The output format follows OUTPUT's extension (e.g. .mpg or .mp4).

Next to OUTPUT, a caption file (OUTPUT with the suffix .txt) gives the movie's
timeline (frames, frame rate, duration, first and last cycle) and the caption of
its first frame, the .txt that the score-monitoring mappers write beside each
frame (map projection, background, statistics and sources). The previous
caption is archived with the previous movie.
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TIME = re.compile(r'(?<!\d)(\d{8})T?(\d{2})(?!\d)')


def frame_time(path):
    """Return the frame's time as 'YYYYMMDDHH' from its file name, or '' if it has none."""
    match = TIME.search(Path(path).name)
    return ''.join(match.groups()) if match else ''


def select_frames(patterns):
    """Return (frames in time order, number of duplicate frames skipped).

    Frames with the same file name (the same map from different cylc installs or
    runs) are used once, from the most recently modified file.
    """
    newest = {}
    count = 0
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            count += 1
            name = os.path.basename(path)
            if name not in newest or os.path.getmtime(path) >= os.path.getmtime(newest[name]):
                newest[name] = path
    frames = sorted(newest.values(), key=lambda path: (frame_time(path), os.path.basename(path)))
    return frames, count - len(frames)


def _when(stamp):
    """A frame time 'YYYYMMDDHH' as 'YYYY-MM-DD HH UTC'."""
    if not stamp:
        return 'an unknown time'
    return f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[8:10]} UTC'


def movie_caption(output, frames, rate):
    """Return the movie's caption: its timeline, then the caption of its first frame."""
    lines = [f'{Path(output).name}: {len(frames)} frames, {rate} per second '
             f'({len(frames) / rate:.1f} s), one map per cycle in time order, from '
             f'{_when(frame_time(frames[0]))} to {_when(frame_time(frames[-1]))}.',
             f'First frame: {frames[0]}',
             f'Last frame: {frames[-1]}']
    frame_caption = Path(frames[0]).with_suffix('.txt')
    if frame_caption.is_file():
        lines += ['', f'Each frame ({frame_caption.name}):', frame_caption.read_text().strip()]
    return '\n'.join(lines) + '\n'


def make_movie(output, frames, rate=25, bitrate='2400k', archive_dir=None):
    """Encode frames into output with ffmpeg and write its caption (movie_caption) beside it.

    Raise RuntimeError if ffmpeg fails; then neither the movie nor its caption changes.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f'.{output.stem}.partial{output.suffix}')
    with tempfile.TemporaryDirectory(prefix='scout_movies.') as tmp:
        for i, frame in enumerate(frames):
            os.symlink(os.path.abspath(frame), os.path.join(tmp, f'img_{i:08d}.png'))
        command = [os.getenv('FFMPEG', 'ffmpeg'), '-nostdin', '-y', '-loglevel', 'error',
                   '-framerate', str(rate), '-i', os.path.join(tmp, 'img_%08d.png'),
                   '-b:v', bitrate, str(partial)]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not partial.is_file():
        partial.unlink(missing_ok=True)
        raise RuntimeError(f'ffmpeg failed ({result.returncode}): {result.stderr.strip()}')
    caption = output.with_suffix('.txt')
    if archive_dir:
        for previous in (output, caption):
            if previous.is_file():
                Path(archive_dir).mkdir(parents=True, exist_ok=True)
                os.replace(previous, Path(archive_dir) / previous.name)
    os.replace(partial, output)
    partial_caption = caption.with_name(f'.{caption.name}.partial')
    partial_caption.write_text(movie_caption(output, frames, rate))
    os.replace(partial_caption, caption)


def main(argv=None):
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('output', help='movie file, e.g. fv3pwv.mpg')
    parser.add_argument('frames', nargs='+', help='frame file glob(s), quoted')
    parser.add_argument('--rate', type=int, default=25, help='frames per second (default 25)')
    parser.add_argument('--bitrate', default='2400k', help='video bitrate (default 2400k)')
    parser.add_argument('--archive-dir', help='move the previous movie here first')
    args = parser.parse_args(argv)

    frames, duplicates = select_frames(args.frames)
    name = os.path.basename(args.output)
    if not frames:
        print(f'{name}: no frames match {" ".join(args.frames)}; movie not changed',
              file=sys.stderr)
        return 1
    try:
        make_movie(args.output, frames, args.rate, args.bitrate, args.archive_dir)
    except (OSError, RuntimeError) as error:
        print(f'{name}: {error}; movie not changed', file=sys.stderr)
        return 1
    span = f'{frame_time(frames[0]) or "?"} to {frame_time(frames[-1]) or "?"}'
    print(f'{name}: {len(frames)} frames ({span}), {duplicates} duplicates skipped')
    return 0


if __name__ == '__main__':
    sys.exit(main())
