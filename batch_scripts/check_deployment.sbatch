#!/bin/bash
#SBATCH --job-name=score_plotting_check
#SBATCH --output=check_deployment%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --time=0:30:00
#SBATCH --partition=medmem

# Check a score-plotting checkout on a compute node before scheduling it:
#     cron/submit.sh check_deployment
# Prints one PASS/FAIL/INFO line per check and a summary; makes no figures.

source "$HOME/.bash_profile"
micromamba activate "${SCORE_PLOTTING_ENV:-darr_score_sqlalchemy1_dev_env}"

failures=0
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; failures=$((failures + 1)); }
info() { echo "INFO $*"; }

if [[ -z ${SCORE_PLOTTING:-} ]]; then
    echo "FAIL SCORE_PLOTTING is not set: submit with cron/submit.sh check_deployment"
    exit 1
fi
RESULTS=${SCORE_PLOTTING_RESULTS:-/media/darr/results}

info "host $(hostname) (job ${SLURM_JOB_ID:-none}, partition ${SLURM_JOB_PARTITION:-none})"
info "checkout $SCORE_PLOTTING: $(git -C "$SCORE_PLOTTING" rev-parse --abbrev-ref HEAD) at $(git -C "$SCORE_PLOTTING" rev-parse --short HEAD)"
info "python $(command -v python) ($(python --version 2>&1))"

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    pass "running as a Slurm job"
else
    fail "not running as a Slurm job"
fi

# the jobs run the score_plotting installed in the environment: it must match
# this checkout's code, style sheets and plot_config.yaml
if installed=$(cd / && python -c 'import os, score_plotting; print(os.path.dirname(score_plotting.__file__))' 2>&1); then
    stale=$(cd "$SCORE_PLOTTING/src/score_plotting" && find . -name __pycache__ -prune -o -type f \
        \( -name '*.py' -o -name '*.yaml' -o -name '*.mplstyle' \) -print | sort | while read -r file; do
        cmp -s "$file" "$installed/$file" || echo "${file#./}"
    done)
    if [[ -z $stale ]]; then
        pass "installed score_plotting matches this checkout: $installed"
    else
        fail "installed score_plotting ($installed) differs from this checkout in $(wc -l <<< "$stale") file(s), e.g. $(head -n 3 <<< "$stale" | tr '\n' ' ')- reinstall it (cron/README.md)"
    fi
else
    fail "score_plotting is not installed in this environment: ${installed##*$'\n'}"
fi

if streams=$(python -m score_plotting.core_scripts.plot_stream list 2>&1); then
    pass "streams: $streams"
    for stream in $streams; do
        info "$stream: $(python -c "
from score_plotting.core_scripts import plot_config as c
print(' | '.join(f'{f} ' + ' to '.join(c.stream_dates('$stream', f)) for f in ('conv', 'soca')))")"
    done
else
    fail "plot_config.yaml: $streams"
fi

for dir in "$RESULTS/figures" "$RESULTS/logs"; do
    if mkdir -p "$dir" && [[ -w $dir ]]; then
        pass "writable: $dir"
    else
        fail "not writable: $dir"
    fi
done

if command -v ffmpeg > /dev/null; then
    pass "ffmpeg: $(ffmpeg -version 2>&1 | head -n 1)"
else
    fail "ffmpeg not found (needed by make_scout_movies)"
fi

frames=${SCOUT_WORK:-/media/f_input_reanal_prod_data/cylc-run/score-monitoring/cylc_scout_v2/scout_*_install*/run*/work/*}
for pattern in fv3gfs_sfc_mapper/fv3pwv_ soca_diags_mapper/sst_; do
    count=$(compgen -G "$frames/$pattern*.png" | wc -l)
    info "movie frames $frames/$pattern*.png: $count"
done

monitoring=${SCORE_MONITORING_DIR:-/media/darr/src/score-monitoring}
dashboard=$monitoring/scripts/obs_usage_dashboard.py
if [[ -f $dashboard ]] && python "$dashboard" --help > /dev/null 2>&1; then
    pass "obs usage dashboard runs: $dashboard ($(git -C "$monitoring" rev-parse --abbrev-ref HEAD 2>/dev/null) at $(git -C "$monitoring" rev-parse --short HEAD 2>/dev/null))"
else
    fail "obs usage dashboard missing or broken: $dashboard"
fi
archive=${OBS_USAGE_ARCHIVE_DIR:-$RESULTS/obs_usage_archive}
info "obs usage archive $archive: $(ls "$archive" 2>/dev/null | tr '\n' ' ')"

if python -c 'import pytest' 2> /dev/null; then
    # judge by pytest's exit status and report its summary line: libraries may
    # print warnings (e.g. LAPACK's DLALSD) after it
    if output=$(cd "$SCORE_PLOTTING" && python -m pytest -q -p no:cacheprovider -W ignore tests < /dev/null 2>&1); then
        status=0
    else
        status=$?
    fi
    summary=$(grep -E '[0-9]+ (passed|failed|errors?)|no tests ran' <<< "$output" | tail -n 1)
    if (( status == 0 )) && [[ $summary == *passed* ]]; then
        pass "tests: $summary"
    else
        fail "tests (exit $status): ${summary:-$(tail -n 1 <<< "$output")}"
    fi
else
    info "pytest not installed; tests skipped"
fi

if (( failures == 0 )); then
    echo "CHECK PASSED"
else
    echo "CHECK FAILED: $failures failure(s)"
    exit 1
fi
