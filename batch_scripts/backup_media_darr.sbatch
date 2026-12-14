#!/bin/bash
#SBATCH --job-name=backup_media_darr
#SBATCH --output=backup_media_darr%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=48:00:00
#SBATCH --partition=medmem

# Additive rsync backup of /media/darr to /contrib (see cron/README.md): copies
# new files and the latest version of changed files, and never deletes from the
# backup, so files deleted from /media/darr are kept there. Arguments are passed
# to rsync, e.g. sbatch batch_scripts/backup_media_darr.sbatch --dry-run

source=${SCORE_BACKUP_SOURCE:-/media/darr}
dest=${SCORE_BACKUP_DEST:-/contrib/$USER/media_darr}
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# a missing destination (e.g. /contrib not mounted) must not fill the node's own disk
if [[ ! -d $dest ]]; then
    echo "backup_media_darr: $dest does not exist; create it with: mkdir -p $dest" >&2
    exit 1
fi
exec 9> "$dest/.backup_media_darr.lock" || exit 1
if ! flock -n 9; then
    echo "backup_media_darr: skipped: another backup to $dest is still running"
    exit 0
fi

echo "backup_media_darr: $source/ to $dest/, started $(now)"
# -rlpt is -a without owner, group and device files (which need root), and there
# is no --delete. The micromamba package cache can be downloaded again and is
# hard-linked into the environments, so it would be copied twice.
rsync -rlpt --stats --human-readable \
    --exclude=/lost+found/ --exclude=/opt/micromamba/pkgs/ \
    "$@" "$source/" "$dest/"
status=$?
# 24: files vanished during the copy (e.g. temporary files of running jobs)
(( status == 24 )) && status=0
echo "backup_media_darr: rsync exit status $status, finished $(now)"
exit $status
