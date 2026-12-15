#!/bin/bash
# Submit one of the batch scripts from cron. Run with -h for usage.

usage() {
    cat <<'EOF'
usage: cron/submit.sh JOB [SBATCH_OPTION ...]

Submit batch_scripts/JOB.sbatch with sbatch, for cron:
  - Skips the submission if a job with the same name (the script's
    --job-name) submitted from the same log directory (i.e. the same
    checkout and results) is still queued or running, so slow jobs do not
    pile up. Jobs of other checkouts or hand-written crontab lines are not
    counted.
  - Submits this checkout's batch script and passes the checkout to the job
    as SCORE_PLOTTING. The job runs the score_plotting installed in its
    environment ($SCORE_PLOTTING_ENV): install this checkout into it after
    updating it (cron/README.md).
  - Submits from $SCORE_PLOTTING_LOG_DIR (default
    $SCORE_PLOTTING_RESULTS/logs/batch), so the script's log files go
    there instead of the home directory.
  - Prints nothing when the job is submitted, so cron only mails problems.
    Every submission and skip is also appended to submit.log in that
    directory.
  - Deletes job logs (*.log) in that directory older than
    $SCORE_PLOTTING_LOG_DAYS days (default 60; 0 keeps them all).
SBATCH_OPTIONs (e.g. --partition=batch), and those in
$SCORE_PLOTTING_SBATCH_OPTIONS (e.g. --mail-type=FAIL), are passed to sbatch;
they override the script's #SBATCH lines.
EOF
}

die() {
    echo "submit.sh: $*" >&2
    exit 1
}

case ${1:-} in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac
job=$1
shift
[[ $job =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid job name: $job"

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
script=$repo/batch_scripts/$job.sbatch
[[ -f $script ]] || die "no batch script $script"
export SCORE_PLOTTING=$repo

results=${SCORE_PLOTTING_RESULTS:-/media/darr/results}
log_dir=${SCORE_PLOTTING_LOG_DIR:-$results/logs/batch}
mkdir -p "$log_dir" || die "cannot create $log_dir"

days=${SCORE_PLOTTING_LOG_DAYS:-60}
[[ $days =~ ^[0-9]+$ ]] || die "SCORE_PLOTTING_LOG_DAYS must be a number of days, not $days"
if (( days > 0 )); then
    find "$log_dir" -maxdepth 1 -type f -name '*.log' ! -name submit.log -mtime +"$days" -delete
fi

log() {
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $job: $*" >> "$log_dir/submit.log"
}

name=$(sed -n 's/^#SBATCH[[:space:]]\{1,\}--job-name=\([^[:space:]#]*\).*/\1/p' "$script" | head -n 1)
name=${name:-$job}

user=${USER:-$(id -un)}
# job IDs and working directories (%Z) of this user's jobs with this name;
# keep those submitted from this log directory
if ! jobs=$(squeue --noheader --user="$user" --name="$name" --format='%i %Z' 2>&1); then
    log "not submitted: squeue failed: $jobs"
    die "$job not submitted: squeue failed: $jobs"
fi
log_dir_real=$(cd "$log_dir" && pwd -P)
queued=$(awk -v dir="$log_dir_real" '$2 == dir {print $1}' <<< "$jobs")
if [[ -n $queued ]]; then
    queued=${queued//$'\n'/ }
    log "skipped: job $name is still queued or running ($queued)"
    echo "submit.sh: $job skipped: job $name is still queued or running ($queued)" >&2
    exit 0
fi

read -r -a options <<< "${SCORE_PLOTTING_SBATCH_OPTIONS:-}"
if ! jobid=$(cd "$log_dir" && sbatch --parsable "${options[@]}" "$@" "$script" 2>&1); then
    log "not submitted: sbatch failed: $jobid"
    die "$job not submitted: sbatch failed: $jobid"
fi
log "submitted job ${jobid%%;*} from $repo"
if [[ -t 1 ]]; then
    echo "submitted job ${jobid%%;*} ($job); log: $log_dir/submit.log"
fi
