#!/bin/bash
# Install this checkout's cron/crontab as a named block of your crontab. Run with -h for usage.

set -euo pipefail

usage() {
    cat <<'EOF'
usage: cron/install.sh [-n] [--name NAME] [--set VAR=VALUE ...] [--remove]

Add cron/crontab to your crontab as a block marked
    # BEGIN score-plotting NAME ... # END score-plotting NAME
replacing that block if it is already installed. Lines outside the block
(other jobs, other checkouts' blocks) are kept. SCORE_PLOTTING is set to this
checkout, so its jobs submit this checkout's batch scripts; they run the
score_plotting installed in SCORE_PLOTTING_ENV (install this checkout there).

  --name NAME        block name (default: this checkout's directory name,
                     e.g. score-plot-beta)
  --set VAR=VALUE    change a setting of cron/crontab, e.g.
                     --set SCORE_MONITORING_DIR=/media/darr/src/score-monitor-beta
                     (repeat for several)
  --remove           remove the block instead
  -n                 dry run: show the changes, install nothing
  -h                 show this help

The previous crontab is saved to ~/.local/state/score-plotting/ first.
Settings (NAME=value lines) also apply to crontab lines after the block, so
the block goes at the end of the crontab.
EOF
}

die() { echo "install.sh: $*" >&2; exit 1; }

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
name=$(basename "$repo")
dry_run=false
remove=false
sets=()
while [[ $# -gt 0 ]]; do
    case $1 in
        -n) dry_run=true ;;
        --remove) remove=true ;;
        --name) [[ $# -ge 2 ]] || die "--name needs a value"; name=$2; shift ;;
        --name=*) name=${1#--name=} ;;
        --set) [[ $# -ge 2 ]] || die "--set needs VAR=VALUE"; sets+=("$2"); shift ;;
        --set=*) sets+=("${1#--set=}") ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid block name: $name"

begin="# BEGIN score-plotting $name"
end="# END score-plotting $name"

current=$(crontab -l 2>/dev/null || true)

# the crontab without this block
others=$(awk -v begin="$begin" -v end="$end" '
    $0 == begin {skip = 1; next}
    $0 == end {skip = 0; next}
    !skip' <<< "$current")

if $remove; then
    new=$others
else
    block=$(sed '/^[[:space:]]*$/d' "$repo/cron/crontab")
    sets=("SCORE_PLOTTING=$repo" "${sets[@]}")
    for assignment in "${sets[@]}"; do
        [[ $assignment =~ ^([A-Z_][A-Z0-9_]*)=([^$'\n']*)$ ]] \
            || die "--set needs VAR=VALUE, not: $assignment"
        var=${BASH_REMATCH[1]}
        value=${BASH_REMATCH[2]}
        if grep -q "^$var=" <<< "$block"; then
            block=$(awk -v var="$var" -v value="$value" '
                index($0, var "=") == 1 && !done {print var "=" value; done = 1; next} {print}' \
                <<< "$block")
        else
            block=$(awk -v line="$var=$value" '
                /^# ---- jobs/ && !done {print line; done = 1} {print}' <<< "$block")
        fi
    done
    commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)
    branch=$(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
    block=$(printf '%s\n# installed %s from %s (%s at %s)\n%s\n%s' \
        "$begin" "$(date -u +%Y-%m-%dT%H:%MZ)" "$repo" "$branch" "$commit" "$block" "$end")
    new=$(printf '%s\n\n%s' "$others" "$block" | sed '/./,$!d')
fi

# warn about the same batch scripts scheduled outside this block (e.g. an old
# hand-written production crontab): they would run twice
while read -r job; do
    [[ -n $job ]] || continue
    if grep -v '^[[:space:]]*#' <<< "$others" | grep -q "batch_scripts/$job.sbatch\|submit.sh $job\b"; then
        echo "install.sh: warning: $job is also scheduled outside this block" >&2
    fi
done < <($remove || grep -o 'submit\.sh [A-Za-z0-9_]*' <<< "$block" | awk '{print $2}')

if $dry_run; then
    diff <(echo "$current") <(echo "$new") || true
    echo "Dry run: crontab not changed."
    exit 0
fi

state=${XDG_STATE_HOME:-$HOME/.local/state}/score-plotting
mkdir -p "$state"
backup="$state/crontab.backup.$(date -u +%Y%m%dT%H%M%SZ)"
echo "$current" > "$backup"
echo "$new" | crontab -
if $remove; then
    echo "Removed block '$name'. Previous crontab: $backup"
else
    echo "Installed block '$name' from $repo. Previous crontab: $backup"
fi
echo "Restore it with: crontab $backup"
