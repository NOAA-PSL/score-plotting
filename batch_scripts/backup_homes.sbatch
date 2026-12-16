#!/bin/bash
#SBATCH --job-name=backup_homes
#SBATCH --output=backup_homes%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --partition=medmem

# Archives the home directories (the cluster's disks are ephemeral) into
# $SCORE_BACKUP_HOME_DEST/USER/ (see cron/README.md). The first run of each
# month (UTC) writes a full archive, USER_TIME_full.tar.gz; later runs write
# what changed since, USER_TIME_incr.tar.gz (GNU tar --listed-incremental).
# Nothing is deleted. Conda environments, caches and installed packages are
# left out; files this user cannot read are skipped with a warning.

dest=${SCORE_BACKUP_HOME_DEST:-/contrib/$USER/home/backups}
homes=${SCORE_BACKUP_HOMES:-/home/*}
umask 077   # the archives hold private files

# a missing destination (e.g. /contrib not mounted) must not fill the node's own disk
if [[ ! -d $dest ]]; then
    echo "backup_homes: $dest does not exist; create it with: mkdir -p $dest" >&2
    exit 1
fi

skip=(--exclude=.cache --exclude=__pycache__ --exclude=.conda --exclude=.mamba
      --exclude=micromamba --exclude='miniconda*' --exclude='anaconda*' --exclude='miniforge*'
      --exclude='mambaforge*' --exclude=.local/lib --exclude=.npm --exclude=.vscode-server
      --exclude=.local/share/Trash)
status=0
for home in $homes; do
    home=${home%/}
    user=${home##*/}
    [[ -d $home && $user != lost+found ]] || continue
    time=$(date -u +%Y-%m-%dT%H%M%SZ)
    snapshot=$dest/$user/$user.${time:0:7}.snar
    kind=incr
    [[ -f $snapshot ]] || kind=full
    archive=$dest/$user/${user}_${time}_$kind.tar.gz
    if mkdir -p "$dest/$user" && { [[ $kind == full ]] || cp "$snapshot" "$archive.snar"; }; then
        tar --create --gzip --file="$archive.part" --listed-incremental="$archive.snar" \
            --ignore-failed-read "${skip[@]}" -C "${home%/*}" "$user"
        result=$?
    else
        result=2
    fi
    # tar exit status 1: files changed while being read; the archive is still usable.
    # The archive is moved into place before the snapshot, so a failure in between
    # makes the next archive bigger rather than leaving changes out.
    if (( result <= 1 )) && mv "$archive.part" "$archive" && mv "$archive.snar" "$snapshot"; then
        echo "backup_homes: $home: $archive ($(du -h "$archive" | cut -f1))"
    else
        echo "backup_homes: $home: failed (tar exit status $result)" >&2
        rm -f "$archive.part" "$archive.snar"
        status=1
    fi
done
exit $status
