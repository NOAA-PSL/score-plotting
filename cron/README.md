# Scheduled jobs (cron)

`cron/crontab` is the schedule. Keep it in git and install it with
`cron/install.sh`, which adds it to your crontab as a named block
(`# BEGIN score-plotting NAME` ... `# END score-plotting NAME`) and leaves every
other line alone. Each checkout (e.g. production and a beta test) can have its
own block. The jobs run the score_plotting installed in the block's micromamba
environment (`SCORE_PLOTTING_ENV`), so install the checkout into it, and
reinstall after every update (see [Updating the code](#updating-the-code)).

```sh
cron/install.sh -n                       # dry run: show the changes
cron/install.sh                          # install (block name: the checkout's directory name)
cron/install.sh --set MAILTO=you@noaa.gov --set SCORE_PLOTTING_LOG_DAYS=30
cron/install.sh --remove                 # remove this checkout's block
crontab -l                               # check
```

The previous crontab is saved to `~/.local/state/score-plotting/` first;
restore it with `crontab FILE`. Re-run `cron/install.sh` after pulling changes
to `cron/crontab`, repeating any `--set` options.

## Updating the code
The batch jobs import score_plotting from the environment, not from the
checkout, so a `git pull` changes nothing until the checkout is reinstalled:

```sh
cd /media/darr/src/score-plot                          # the checkout of the crontab block
git pull --ff-only
micromamba activate darr_score_sqlalchemy1_dev_env     # its SCORE_PLOTTING_ENV
rm -rf build && python -m pip install --no-deps .      # build/ may hold files of an earlier version
cron/submit.sh check_deployment                        # its log ends with CHECK PASSED
```

`--no-deps` leaves the environment's other packages alone. Running jobs pick
up the new copy at their next `python` step. `check_deployment` fails if the
installed copy differs from the checkout.

## After a cluster rebuild
A rebuild wipes home directories and crontabs, but not `/media/darr`: the
checkouts, micromamba environments, figures and logs stay. Every hour the
crontab saves a copy of itself (all of it, including lines outside the block)
to `$SCORE_PLOTTING_RESULTS/logs/crontab.txt`. After the cluster's setup script
has recreated your home directory:

```sh
crontab /media/darr/results/logs/crontab.txt     # or results_beta/: wherever SCORE_PLOTTING_RESULTS pointed
crontab -l                                       # check
cd /media/darr/src/score-plot && SCORE_PLOTTING_RESULTS=/media/darr/results cron/submit.sh check_deployment
```

The check's log (`check_deployment*.log` in `$SCORE_PLOTTING_RESULTS/logs/batch`)
ends with `CHECK PASSED`. On the on-prem server, update the cluster's address
in the pull scripts if it changed.

## Beta test run (side by side with production)
For a second checkout, e.g. `/media/darr/src/score-plot-beta` on a release
candidate branch, with score-monitoring cloned to
`/media/darr/src/score-monitor-beta`:

```sh
cd /media/darr/src/score-plot-beta
cron/install.sh -n --set SCORE_MONITORING_DIR=/media/darr/src/score-monitor-beta   # check
cron/install.sh    --set SCORE_MONITORING_DIR=/media/darr/src/score-monitor-beta
```

* The jobs run the score_plotting installed in the block's environment, so
  install the beta checkout into the environment its block uses (see
  [Updating the code](#updating-the-code)). Installed into the shared
  environment, it replaces production's copy for every job and manual run in
  that environment. To run both side by side, give beta its own environment
  (e.g. a clone of production's) with `--set SCORE_PLOTTING_ENV=...`;
  otherwise reinstall the production checkout after the test.
* score-monitoring is not installed: the dashboard job runs
  `$SCORE_MONITORING_DIR/scripts/obs_usage_dashboard.py` from the clone with the
  environment's python (it only needs matplotlib and numpy).
* With the default `SCORE_PLOTTING_RESULTS`, beta writes the same figures as
  production. A job is skipped while a job of the same name (from either
  checkout) is queued or running, so the two never write at the same time, but
  whichever runs last wins. To avoid running every job twice, take the old
  production lines out of the crontab during the test: `install.sh` warns about
  jobs that are also scheduled outside its block. Afterwards, restore the
  backup or remove the beta block (`cron/install.sh --remove`).
* To keep beta output apart instead, add
  `--set SCORE_PLOTTING_RESULTS=/media/darr/results_beta`.
* If the beta score-monitoring workflow is installed under another cylc name,
  point the movies at its frames with `--set SCOUT_WORK=...`.

## Settings
Settings are at the top of `cron/crontab`; change them with `cron/install.sh --set VAR=VALUE`:

| Setting | Default | Used for |
|---|---|---|
| `SCORE_PLOTTING` | set by `install.sh` | this checkout: its batch scripts; `check_deployment` compares it with the installed copy |
| `SCORE_PLOTTING_ENV` | `darr_score_sqlalchemy1_dev_env` | micromamba environment of every batch job; the score_plotting installed in it runs the jobs |
| `SCORE_PLOTTING_RESULTS` | `/media/darr/results` | figures in `figures/`, logs in `logs/`, the website figure in `staging/` and `outbox/` |
| `SCORE_PLOTTING_SBATCH_OPTIONS` | none | extra sbatch options for every job, e.g. `--mail-type=FAIL --mail-user=you@noaa.gov` |
| `SCORE_PLOTTING_LOG_DAYS` | 60 | days to keep batch job logs |
| `SCORE_MONITORING_DIR` | `/media/darr/src/score-monitoring` | obs usage dashboard script |
| `OBS_USAGE_ARCHIVE_DIR` | `/media/darr/results/obs_usage_archive` | must match the score-monitoring workflow's env file |
| `SCOUT_WORK` | production scout workflow's `work/*` | map frames for the movies |
| `SCORE_BACKUP_DEST` | `/contrib/$USER/media_darr` | where `backup_media_darr` copies `/media/darr`; must exist |
| `SCORE_BACKUP_HOME_DEST` | `/contrib/$USER/home/backups` | where `backup_homes` writes its archives; must exist |
| `SCORE_BACKUP_HOMES` | `/home/*` | home directories that `backup_homes` archives (space-separated) |
| `MAILTO` | the local user | where cron mails problems |

The batch scripts read the same variables (sbatch passes the environment to
the job), with the same defaults, so they also run unchanged by hand, and you
can make test figures elsewhere with, for example,
`SCORE_PLOTTING_RESULTS=/scratch/$USER sbatch batch_scripts/plot_gdas_ocean_diags_fit_to_obs.sbatch`.

## Jobs
cron uses the cluster's time zone, UTC (check with `date`). Mountain Time is
UTC-7 (MST) in winter and UTC-6 (MDT) in summer, so the jobs start an hour
later in Mountain Time from March to November.

| Time (UTC) | Time (MST) | Job | Output |
|---|---|---|---|
| 00:00 | 17:00 (day before) | `plot_gsi_radiance_fit_to_obs_daily_update` | radiance figures, every stream |
| 00:45 | 17:45 (day before) | `backup_homes` (new, off until reviewed) | home directory archives (see below) |
| 01:00 | 18:00 (day before) | `backup_media_darr` (new, off until reviewed) | additive backup of `/media/darr` (see below) |
| 05:30 | 22:30 (day before) | `plot_gdas_ocean_diags_fit_to_obs` | SST and sea-ice O-B and O-A figures, every stream |
| 06:05 | 23:05 (day before) | `plot_replay_file_counts` | replay file counts (log: `logs/output_count`) |
| 06:25 | 23:25 (day before) | `plot_replay_increments` | replay increments (log: `logs/output_inc`) |
| 07:15 | 00:15 | `plot_obs_usage_dashboard` (new) | obs usage dashboards (score-monitoring #39) |
| 09:00 | 02:00 | `make_scout_movies` | scout map movies |
| 11:00 | 04:00 | `plot_gsi_conv_fit_to_obs` | conventional-obs figures, every stream |
| 12:30 | 05:30 | `stage_conv_t_omb_overlap` (commented out until the cutover) | one website figure in `outbox/` (see below) |
| 22:30 | 15:30 | `plot_gsi_radiance_fit_to_obs_serial` | VIIRS and MWS radiance figures |
| hourly at :55 | hourly at :55 | copy of the crontab | `logs/crontab.txt` (see After a cluster rebuild) |

Slurm jobs are submitted with `cron/submit.sh JOB`, which:
- skips the submission while the previous run of that job is still queued or
  running, so slow jobs (e.g. the 24 h radiance jobs) do not pile up;
- submits from `$SCORE_PLOTTING_RESULTS/logs/batch`, so job logs go there
  (instead of the home directory) and are deleted after
  `SCORE_PLOTTING_LOG_DAYS`; `submit.log` there lists every submission;
- prints nothing when it submits, so cron only mails problems.

Every job, including replay file counts and increments (which used to run on
the login node), runs on a compute node through Slurm; only the hourly crontab
copy (`crontab -l`) runs on the login node.

To add a job, add a batch script and one `cron/submit.sh` line; to add a
stream or change figure dates, edit `src/score_plotting/plot_config.yaml`
(no crontab change).

## Backups
Both backup jobs are commented out in `cron/crontab` until a `--dry-run` of
each (below) has been reviewed; then uncomment them and rerun `cron/install.sh`.
Both only add to `/contrib`; they never delete anything there. They
fail if their destination does not exist (e.g. `/contrib` not mounted), so they
cannot fill a node's own disk. Files the cron user cannot read (e.g. other
users' private files) are not copied; the job log says which.

### /media/darr
`backup_media_darr` copies `/media/darr` to `$SCORE_BACKUP_DEST` (default
`/contrib/$USER/media_darr`) with rsync: new files are added and changed files
are replaced by their latest version, but files deleted from `/media/darr` stay
in the backup. It copies, in this order:
1. `share`, the most important;
2. `results`, including the files and directories its symbolic links point to
   (e.g. on other disks);
3. everything else, with symbolic links copied as links.

Left out everywhere: conda environments and package caches (`micromamba`,
`miniconda*`, `.conda`, ...), `.cache` and `__pycache__`, and `data_raw` and
`data_clean` (on other disks); and at the top: `opt` (installed software) and
`lost+found`. Owners, groups and device files are not kept (they need root).

/contrib is slow, so the first copy can take days. The job stops after 48 h;
the next day's run continues where it stopped, and later runs copy only what
changed. A lock file in the destination stops two backups (e.g. production and
beta crontabs) from running at once. rsync exit status 23 in the job log means
some files (or targets of links in `results`) could not be read; 24 (files that
vanished during the copy) counts as success. Arguments of the batch script go
to rsync (e.g. `--dry-run`, `--bwlimit=100m`). Set it up and check it with:

```sh
mkdir -p /contrib/$USER/media_darr
cd /media/darr/results/logs/batch
sbatch /media/darr/src/score-plot/batch_scripts/backup_media_darr.sbatch --dry-run    # this checkout; reports what it would copy, copies nothing
```

To restore a directory: `rsync -rlpt /contrib/$USER/media_darr/DIR/ /media/darr/DIR/`.

### Home directories
The cluster's disks are ephemeral, so `backup_homes` archives each home
directory in `$SCORE_BACKUP_HOMES` (default `/home/*`) into
`$SCORE_BACKUP_HOME_DEST/USER/` (default `/contrib/$USER/home/backups`). The
first run of each month (UTC) writes a full archive, `USER_TIME_full.tar.gz`;
later runs write only what changed since, `USER_TIME_incr.tar.gz` (GNU tar
`--listed-incremental`; `USER.YYYY-MM.snar` records what was archived). Left
out: `.cache`, conda environments (`micromamba`, `miniconda*`, `.conda`, ...),
`.local/lib`, `.npm`, `.vscode-server`, `__pycache__` and the trash. The
archives are readable only by their owner (they may hold credentials, e.g. from
`~/.ssh`). Set up with `mkdir -p /contrib/$USER/home/backups`.

To restore a home directory as it was at an archive's time, extract that
month's full archive, then its incremental archives in order, up to that time,
into an empty directory (extracting an incremental archive deletes files that
did not exist when it was made):

```sh
for a in /contrib/$USER/home/backups/USER/USER_2026-12-*.tar.gz; do
    tar -xzf "$a" --listed-incremental=/dev/null -C /path/to/restore
done
```

## Obs usage dashboard (score-monitoring #39)
The score-monitoring scout workflow's `obs_usage` task appends one record per
cycle to `$OBS_USAGE_ARCHIVE_DIR/<EXPERIMENT_NAME>/`. Every morning,
`plot_obs_usage_dashboard` draws, for each stream in `plot_config.yaml` with an
`obs_usage: {experiment: ...}` entry (now `overlap`), the monthly overview and
one page per month in `figures/obs_usage_dashboard_<stream>/`. It redraws only
pages whose records or dashboard code changed (`--changed-only`). The job fails
if a stream's experiment has no records in the archive (it leaves that stream's
old figures in place and draws the other streams), so schedule it after the
workflow has recorded the stream's first cycles. It needs
`$SCORE_MONITORING_DIR` to be on a branch with #39 (e.g. its production branch
after #43).

## Movies
`make_scout_movies` makes `fv3pwv`, `fv3nhsic`, `fv3shsic`, `fv3nhsitk`,
`fv3shsitk` and `soca_sst` `.mpg` movies from the scout workflow's map frames
with `score_plotting.core_scripts.scout_movies` (no longer score-monitoring's
`make_movie.py`). Compared with before:
- frames are in time order, and a frame recorded by several cylc installs or
  runs is used once (the newest copy);
- a movie is replaced only when the new one is made; the previous one is then
  moved to `movies/`. A failure (no frames, ffmpeg error) leaves the old movie
  in place and fails the job;
- frames are linked in a private temporary directory, not copied to a shared
  `/tmp`, so runs cannot mix frames;
- each movie gets a caption file beside it (`NAME.txt`): the timeline (frames,
  frame rate, duration, first and last cycle) and the caption of its first
  frame, which the score-monitoring mappers write next to each frame (map
  projection, background, statistics, sources). The previous caption moves to
  `movies/` with the previous movie.

To add a movie, add one `movie NAME 'FRAMES'` line to the batch script.

## Staging one figure for the website
The website's figures are pulled from the cluster by an on-prem cron job.
`stage_conv_t_omb_overlap` prepares one figure for it,
the conventional temperature O−B pressure-bin figure of the overlap stream
(scout-2-overlap minus scout-2), so that the pull can tell a complete, checked
copy from a broken one. It runs `score_plotting.core_scripts.stage_figure`
(one MPI rank, `batch` partition; see its docstring), which:
- reads the unsmoothed records of both experiments from score-db: common
  6-hourly cycles (first, last, count), the cycles each experiment is missing,
  and `data_through`, the last common cycle;
- draws only this figure, with `plot_gsi_conv_fit_to_obs.prun`, in a new
  `$SCORE_PLOTTING_RESULTS/staging/work/<job id>/` (removed after success);
- fails, publishing nothing, without a common cycle, with fewer than 95% of
  the cycles from the first to the last common cycle matched
  (`--min-matched-fraction`), if the PNG was not written by this run, does not
  open or has odd dimensions, or if `data_through` went back
  (`--allow-older`);
- publishes to `$SCORE_PLOTTING_RESULTS/outbox/conv_t_omb_overlap/` by renaming
  from a temporary directory there: `type_all_gdas_gsi_conv_asm_fit_t_data_omb.png`
  (and `.txt`, a caption, once the figure code writes one), then
  `.manifest.json` (window and verified data coverage, `data_through`,
  `rendered_at`, code revision, job ID, sha256 and size of each file; no
  database name, hosts, e-mail addresses or credentials), then `.sha256`, the
  commit marker. An interrupted publish leaves a `.sha256` that does not match,
  which the pull refuses until the next run repairs it.

A failed job sends Slurm's FAIL mail (`--mail-type=FAIL` in the script) to the
`--mail-user` in `SCORE_PLOTTING_SBATCH_OPTIONS`. The crontab line is commented
out until the cutover is approved. To run it once, e.g. from the beta
checkout:

```sh
cd /media/darr/src/score-plot-beta
SCORE_PLOTTING_RESULTS=/media/darr/results_beta cron/submit.sh stage_conv_t_omb_overlap --mail-user=you@noaa.gov
# when the job has COMPLETED:
cd /media/darr/results_beta/outbox/conv_t_omb_overlap
sha256sum -c --strict type_all_gdas_gsi_conv_asm_fit_t_data_omb.sha256
grep -E '"(data_through|rendered_at|matched_cycles)"' type_all_gdas_gsi_conv_asm_fit_t_data_omb.manifest.json
```

Until the cutover, schedule it non-live, into the beta outbox, from a checkout
of this branch (here `/media/darr/src/score-plot-staging`) with one
hand-written crontab line outside any `cron/install.sh` block (save
`crontab -l` first):

```
30 12 * * * SCORE_PLOTTING_RESULTS=/media/darr/results_beta SCORE_PLOTTING_SBATCH_OPTIONS=--mail-user=you@noaa.gov /media/darr/src/score-plot-staging/cron/submit.sh stage_conv_t_omb_overlap
```

`submit.sh` logs each submission in `/media/darr/results_beta/logs/batch/submit.log`,
and the published manifest's `slurm_job_id` names the job that drew the figure.
At the cutover, delete this line (`cron/install.sh` warns while it is there).

The on-prem pull, `onprem/score_pull.sh`, is described in
[`onprem/README.md`](../onprem/README.md).
