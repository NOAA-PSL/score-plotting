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
export PYTHONPATH="$SCORE_PLOTTING/src${PYTHONPATH:+:$PYTHONPATH}"
RESULTS=${SCORE_PLOTTING_RESULTS:-/media/darr/results}

info "host $(hostname) (job ${SLURM_JOB_ID:-none}, partition ${SLURM_JOB_PARTITION:-none})"
info "checkout $SCORE_PLOTTING: $(git -C "$SCORE_PLOTTING" rev-parse --abbrev-ref HEAD) at $(git -C "$SCORE_PLOTTING" rev-parse --short HEAD)"
info "python $(command -v python) ($(python --version 2>&1))"

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    pass "running as a Slurm job"
else
    fail "not running as a Slurm job"
fi

module=$(python -c 'import score_plotting; print(score_plotting.__file__)' 2>&1)
if [[ $module == "$SCORE_PLOTTING/src/score_plotting/__init__.py" ]]; then
    pass "code imported from this checkout: $module"
else
    fail "code imported from $module, not $SCORE_PLOTTING/src"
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

# score-db reads SCORE_POSTGRESQL_DB_* from the environment, or else from the
# first .env file in or above its package directory (python-dotenv); connect
# the same way, read-only (importing score_db could create a database)
package=$(python -c 'import importlib.util as u, os; print(os.path.dirname(u.find_spec("score_db").origin))' 2>&1)
dotenv=$(cd "$package" 2> /dev/null && python -c 'from dotenv import find_dotenv; print(find_dotenv(usecwd=True))' 2>&1)
info "score-db settings: ${SCORE_POSTGRESQL_DB_ENDPOINT:+environment (e.g. ~/.bash_profile, wiped by a rebuild), else }${dotenv:-no .env file found above $package}"
if db=$(DOTENV=$dotenv python - 2>&1 <<'EOF'
import os
import sqlalchemy as sa
from dotenv import load_dotenv
if os.environ['DOTENV']:
    load_dotenv(os.environ['DOTENV'])
names = ['USERNAME', 'PASSWORD', 'ENDPOINT', 'PORT', 'NAME']
values = [os.getenv(f'SCORE_POSTGRESQL_DB_{name}') for name in names]
if not all(values):
    raise SystemExit('not set: ' + ' '.join(f'SCORE_POSTGRESQL_DB_{name}' for name, value in zip(names, values) if not value))
user, password, host, port, database = values
try:
    engine = sa.create_engine(f'postgresql://{user}:{password}@{host}:{port}/{database}', connect_args={'connect_timeout': 30})
    with engine.connect() as connection:
        connection.execute(sa.text('select 1'))
except Exception as error:
    raise SystemExit(f'{type(error).__name__}: {str(error).splitlines()[0]}')
print(f'{host}:{port}/{database}')
EOF
); then
    pass "score-db database reachable: $db"
else
    fail "score-db database: $db"
fi

if python -c 'import pytest' 2> /dev/null; then
    if summary=$(cd "$SCORE_PLOTTING" && python -m pytest -q -p no:cacheprovider -W ignore tests < /dev/null 2>&1 | tail -n 1) \
            && [[ $summary == *passed* && $summary != *failed* && $summary != *error* ]]; then
        pass "tests: $summary"
    else
        fail "tests: $summary"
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
