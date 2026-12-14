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
# backup, so files deleted from /media/darr are kept there. share (the most
# important) is copied first, then results, including the files its symbolic
# links point to, then the rest. Conda environments, caches, system software
# (opt) and data_raw/data_clean (other disks) are left out. Arguments are passed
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

skip=(--exclude=data_raw --exclude=data_clean --exclude=.cache/ --exclude=__pycache__/
      --exclude=.conda/ --exclude=.mamba/ --exclude=micromamba/ --exclude='miniconda*/'
      --exclude='anaconda*/' --exclude='miniforge*/' --exclude='mambaforge*/')
options=("$@")
status=0
backup() {  # backup PART RSYNC_ARGUMENT...
    local part=$1 result
    shift
    echo "backup_media_darr: $part: started $(now)"
    # -rlpt is -a without owner, group and device files (which need root); no --delete
    rsync -rlpt --stats --human-readable "${skip[@]}" "${options[@]}" "$@"
    result=$?
    # 24: files vanished during the copy (e.g. temporary files of running jobs)
    (( result == 24 )) && result=0
    (( result == 0 )) || status=$result
    echo "backup_media_darr: $part: rsync exit status $result, finished $(now)"
}
backup share "$source/share/" "$dest/share/"
backup results --copy-links "$source/results/" "$dest/results/"
backup rest --exclude=/share --exclude=/results --exclude=/opt --exclude=/lost+found \
    "$source/" "$dest/"
exit $status
