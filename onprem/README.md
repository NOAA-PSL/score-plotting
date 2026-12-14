# On-prem pull of a staged figure (`score_pull.sh`)

The on-prem server pulls the website's figures from the cluster. On the cluster,
the Slurm job `stage_conv_t_omb_overlap` (see `cron/README.md`, "Staging one
figure for the website") draws one figure, checks it and publishes it to an
outbox directory, e.g. `/media/darr/results/outbox/conv_t_omb_overlap/`:

| File | |
|---|---|
| `type_all_gdas_gsi_conv_asm_fit_t_data_omb.png` | the figure |
| `type_all_gdas_gsi_conv_asm_fit_t_data_omb.txt` | its caption (only once the figure code writes one) |
| `type_all_gdas_gsi_conv_asm_fit_t_data_omb.manifest.json` | what the figure shows, `data_through`, `rendered_at`, code revision |
| `type_all_gdas_gsi_conv_asm_fit_t_data_omb.sha256` | `sha256sum` of the files above; written last |

`score_pull.sh` (bash, GNU coreutils, `flock` and `scp`; no Python) copies these
files with scp into a new temporary directory under `$SCORE_STAGING_ROOT`,
checks them with `sha256sum -c --strict`, and only then publishes them to
`$SCORE_TARGET_DIR`: it keeps the published copy as `NAME.prev.*` and renames
the new files into place (figure and caption, then manifest, then `.sha256`).
It refuses a manifest whose `data_through` is earlier than the published one,
and does nothing when the target already has the same checksums. It writes
only to `$SCORE_TARGET_DIR`, `$SCORE_STAGING_ROOT` and its log, which gets one
line per run:

| Status | Meaning | Exit |
|---|---|---|
| `OK` | published; with `data_through`, `rendered_at` and the figure's sha256 | 0 |
| `UNCHANGED` | the target already has these files | 0 |
| `SKIP` | another run holds the lock, or pulls are held after `--rollback` | 0 |
| `FAIL` | nothing published (copy failed, checksum mismatch, older `data_through`, bad settings); the reason follows | 1 |
| `ROLLBACK` | `--rollback` restored the previous copy | 0 |
| `WARN` | before an `OK`: the published copy did not match its checksums (so it was not kept as `.prev`), or its manifest could not be read | |

Run `score_pull.sh -h` for all options.

## Settings
Environment variables; nothing secret is kept in the repository.

| Variable | Default | |
|---|---|---|
| `SCORE_REMOTE` | none | `user@host` of the cluster login node; empty: local mode, the outbox is a local directory |
| `SCORE_SSH_KEY` | ssh's own choice | private key for scp |
| `SCORE_REMOTE_OUTBOX` | none | the outbox directory on the cluster |
| `SCORE_TARGET_DIR` | none | existing directory to publish to: a test directory now, the live web folder after the cutover |
| `SCORE_STAGING_ROOT` | `$HOME/score_staging` | temporary copies, lock (`score_pull.lock`), hold file |
| `SCORE_PULL_LOG` | `$HOME/logs/score_pull.log` | log |

## Install (in `$HOME/score_staging`)
`user@cluster.example` and `~/.ssh/KEY` stand for the cluster login and the
key the current pull uses.

```sh
mkdir -p ~/score_staging/bin ~/score_staging/target ~/logs
ssh -i ~/.ssh/KEY user@cluster.example true    # once: accept the host key (scp runs in batch mode)
scp -i ~/.ssh/KEY user@cluster.example:/media/darr/src/score-plot-beta/onprem/score_pull.sh ~/score_staging/bin/
chmod 755 ~/score_staging/bin/score_pull.sh
sha256sum ~/score_staging/bin/score_pull.sh    # same as sha256sum of that file on the cluster
```

## Test into a non-live directory
```sh
export SCORE_REMOTE=user@cluster.example SCORE_SSH_KEY=~/.ssh/KEY
export SCORE_REMOTE_OUTBOX=/media/darr/results_beta/outbox/conv_t_omb_overlap
export SCORE_TARGET_DIR=~/score_staging/target
~/score_staging/bin/score_pull.sh; echo "exit $?"        # OK, exit 0
(cd ~/score_staging/target && sha256sum -c --strict type_all_gdas_gsi_conv_asm_fit_t_data_omb.sha256)
~/score_staging/bin/score_pull.sh; echo "exit $?"        # UNCHANGED, exit 0
~/score_staging/bin/score_pull.sh --check-stale 36       # FRESH ...
tail -n 3 ~/logs/score_pull.log
```

An interrupted transfer, then a retry, in local mode (a copy of the files
with a truncated figure; nothing on the cluster or the web site is touched):

```sh
name=type_all_gdas_gsi_conv_asm_fit_t_data_omb
mkdir -p ~/score_staging/fault ~/score_staging/target2
cp ~/score_staging/target/$name.* ~/score_staging/fault/
truncate -s 10000 ~/score_staging/fault/$name.png
SCORE_REMOTE= SCORE_REMOTE_OUTBOX=~/score_staging/fault SCORE_TARGET_DIR=~/score_staging/target2 \
    ~/score_staging/bin/score_pull.sh; echo "exit $?"    # FAIL ... checksums do not match, exit 1
ls -A ~/score_staging/target2                            # empty
cp ~/score_staging/target/$name.png ~/score_staging/fault/
SCORE_REMOTE= SCORE_REMOTE_OUTBOX=~/score_staging/fault SCORE_TARGET_DIR=~/score_staging/target2 \
    ~/score_staging/bin/score_pull.sh; echo "exit $?"    # OK, exit 0
```

(`cp ~/score_staging/target/$name.*` also copies any `$name.prev.*` files;
they are ignored.)

## Schedule
Example crontab line, commented out until the cutover is approved. Output goes
to the log, so cron sends no mail; settings are given on the line.

```
# 20 * * * * SCORE_REMOTE=user@cluster.example SCORE_SSH_KEY=$HOME/.ssh/KEY SCORE_REMOTE_OUTBOX=/media/darr/results/outbox/conv_t_omb_overlap SCORE_TARGET_DIR=/path/to/web/folder $HOME/score_staging/bin/score_pull.sh >> $HOME/logs/score_pull.log 2>&1
```

To try the line with cron's environment, run its command (without `20 * * * *`)
under `env -i HOME="$HOME" PATH=/usr/bin:/bin sh -c '...'`.

Before the cutover, install the line uncommented with the beta outbox and the
non-live folder of the test (`SCORE_REMOTE_OUTBOX=/media/darr/results_beta/outbox/conv_t_omb_overlap`,
`SCORE_TARGET_DIR=$HOME/score_staging/target`), next to the scheduled
non-live cluster run (`cron/README.md`, "Staging one figure for the website").
Both schedules work when the target's manifest has a `slurm_job_id` that the
cluster's `submit.log` lists as submitted by cron at 12:30 UTC, and the pull
log has an `OK` line from a cron run (at 20 minutes past an hour) with that
figure's sha256.

## Is the site stale?
- `score_pull.sh --check-stale 36` (with `SCORE_TARGET_DIR` set) prints
  `FRESH` or `STALE` with the published manifest's `rendered_at` and
  `data_through`, and exits 1 if stale. The cluster job runs daily, so a
  `rendered_at` more than 36 hours old means missed updates. `data_through`
  is the last cycle both experiments have; it stops moving when the
  experiments stop.
- The manifest is published next to the figure, so `rendered_at` and
  `data_through` can also be read from the site.
- The log's last `OK` line says when the target last changed; `FAIL` lines say
  why not; `SKIP ... held` means a rollback is in force.
- On the cluster, a failed job mails its owner (`--mail-type=FAIL`); a job
  that does not run at all sends nothing, which only the staleness check shows.

## Rollback
```sh
~/score_staging/bin/score_pull.sh --rollback   # with the same settings as the pulls
```
restores `NAME.prev.*` (the copy before the last publish, checked against its
own `.sha256` first; nothing is restored if it does not match) by renaming
into place in the same order, and holds further pulls, which would otherwise
publish the outbox again: they log `SKIP` until you remove
`$SCORE_STAGING_ROOT/type_all_gdas_gsi_conv_asm_fit_t_data_omb.hold`. Remove it
when the cluster outbox has a good copy again. If that copy has an earlier
`data_through` (published with `--allow-older` on the cluster), run one pull
with `--allow-older` too. Before the first publish into the live folder,
keep a copy of the current live figure: it has no `.prev` copy yet.

## Cutover (after approval)
1. Stop the current pull from copying this figure into the same folder (or
   use a folder it does not write), so the unchecked copy does not overwrite
   the checked one.
2. Back up the live figure (see Rollback).
3. On the cluster, enable `stage_conv_t_omb_overlap` in `cron/crontab` of the
   production checkout; on-prem, install the crontab line above with
   `SCORE_REMOTE_OUTBOX` under `/media/darr/results` and `SCORE_TARGET_DIR` set
   to the live folder.
4. Check the first runs: `OK` in the log, `--check-stale 36` prints `FRESH`,
   and the site serves the published files and links the figure (`URL` is the
   web address of `SCORE_TARGET_DIR`, `PAGE` the page that shows the figure):

   ```sh
   name=type_all_gdas_gsi_conv_asm_fit_t_data_omb
   curl -fsS -H 'Cache-Control: no-cache' "$URL/$name.png" | sha256sum    # the $name.png hash in $SCORE_TARGET_DIR/$name.sha256
   curl -fsS -H 'Cache-Control: no-cache' "$URL/$name.manifest.json" | grep -E '"(data_through|rendered_at)"'
   curl -fsS "$PAGE" | grep -c "$name.png"                                  # 1 or more
   ```

## What stays unverified until the cutover
There is no staging web site, so the test proves delivery into a non-live
directory only. Until the cutover, nothing shows that the web server serves
the new files: their permissions (644) and SELinux context in the live
folder, any caching between the server and readers, and the page's link to
the file name. The tests also use the beta outbox (`results_beta`), not
production's; the scheduled non-live run (see Schedule) checks both cron lines.
