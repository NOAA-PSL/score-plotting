#!/bin/bash
# Pull one staged SCORE figure from the cluster outbox, check it and publish it.
# Run with -h for usage; see onprem/README.md. Needs bash, GNU coreutils
# (sha256sum, timeout), flock and, unless in local mode, scp.

set -Eeuo pipefail
export LC_ALL=C
umask 022

usage() {
    cat <<'EOF'
usage: score_pull.sh [--name NAME] [--allow-older]   pull, check and publish
       score_pull.sh [--name NAME] --check-stale HOURS
       score_pull.sh [--name NAME] --rollback

Pulls the files of one figure that the cluster job (stage_figure) publishes to
its outbox, checks them and publishes them to $SCORE_TARGET_DIR: NAME.png,
NAME.txt (its caption, if any), NAME.manifest.json and NAME.sha256.
  - Takes a lock; if another run holds it, logs SKIP and exits 0. After
    --rollback, pulls are held (SKIP) until $SCORE_STAGING_ROOT/NAME.hold is
    removed.
  - Copies NAME.sha256 and the files it lists from the outbox (scp; cp in
    local mode) into a new temporary directory under $SCORE_STAGING_ROOT.
  - Checks them with sha256sum -c --strict: a missing, truncated or changed
    file logs FAIL and exits 1, and nothing is published.
  - Logs UNCHANGED if the target already has the same checksums.
  - Logs FAIL and exits 1 if the manifest's data_through is earlier than the
    published one (unless --allow-older).
  - Keeps the published copy as NAME.prev.*, renames the new files into place
    (figure and caption, then the manifest, then NAME.sha256) and logs OK
    with data_through and the figure's sha256.

  --check-stale HOURS  print FRESH, or STALE if the published manifest was
                       rendered more than HOURS hours ago or is missing, with
                       its rendered_at and data_through; exit 1 if stale
  --rollback           restore the NAME.prev.* copies (checked first) and hold
                       further pulls
  --allow-older        publish even if data_through is earlier
  --name NAME          base name of the files
                       (default: type_all_gdas_gsi_conv_asm_fit_t_data_omb)

Settings (environment variables):
  SCORE_REMOTE         user@host of the cluster login node; empty: local mode,
                       SCORE_REMOTE_OUTBOX is a local directory (tests)
  SCORE_SSH_KEY        ssh private key for scp (default: ssh's own choice)
  SCORE_REMOTE_OUTBOX  the figure's outbox directory, e.g.
                       /media/darr/results/outbox/conv_t_omb_overlap
  SCORE_TARGET_DIR     existing directory the figure is published to
  SCORE_STAGING_ROOT   temporary copies, lock and hold file
                       (default: $HOME/score_staging)
  SCORE_PULL_LOG       log file, one line per run: OK, UNCHANGED, SKIP, FAIL
                       or ROLLBACK, after any WARN lines
                       (default: $HOME/logs/score_pull.log)
Only SCORE_TARGET_DIR, SCORE_STAGING_ROOT and the log file are written to.
EOF
}

name=type_all_gdas_gsi_conv_asm_fit_t_data_omb
log_file=${SCORE_PULL_LOG:-$HOME/logs/score_pull.log}
work=
stage=

log() {
    local line
    line="$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"
    line=${line//$'\n'/ }
    { mkdir -p "$(dirname "$log_file")" && printf '%s\n' "$line" >> "$log_file"; } 2> /dev/null || true
    if [[ -t 2 ]]; then
        printf '%s\n' "$line" >&2
    fi
}

fail() {
    log "FAIL $name: $*"
    exit 1
}

cleanup() {
    if [[ -n $stage ]]; then
        rm -rf -- "$stage"
    fi
    if [[ -n $work ]]; then
        rm -rf -- "$work"
    fi
}
trap cleanup EXIT
trap 'fail "unexpected error at line $LINENO: $BASH_COMMAND"' ERR

mode=pull
allow_older=false
hours=
while [[ $# -gt 0 ]]; do
    case $1 in
        --name) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; name=$2; shift ;;
        --check-stale) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; mode=check; hours=$2; shift ;;
        --rollback) mode=rollback ;;
        --allow-older) allow_older=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

# the value of a top-level "KEY": "VALUE" line of a manifest (stage_figure writes
# one key per line, indented by two spaces)
field() {
    local values
    values=$(sed -n "s/^  \"$1\": \"\([^\"]*\)\",\{0,1\}\$/\1/p" "$2")
    if [[ -z $values || $values == *$'\n'* ]]; then
        return 1
    fi
    printf '%s\n' "$values"
}

is_time() {
    [[ $1 =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]]
}

epoch() {
    date -u -d "${1:0:10} ${1:11:8}" +%s
}

prev_name() {
    printf '%s\n' "$name.prev.${1#"$name".}"
}

# the sha256 that checksum file $2 gives for file $1
sha_of() {
    awk -v f="$1" '$2 == f || $2 == "*" f {print $1; exit}' "$2"
}

# the files that checksum file $1 lists, in the array 'listed': only NAME.png,
# NAME.txt and NAME.manifest.json, each once, and the figure and manifest must be
# there (so an outbox cannot publish anything else into the target)
read_list() {
    local line file pattern='^[0-9a-f]{64} [ *]([^/]+)$' list=${1##*/}
    listed=()
    while IFS= read -r line || [[ -n $line ]]; do
        if [[ ! $line =~ $pattern ]]; then
            problem="$list has a malformed line: ${line:0:100}"
            return 1
        fi
        file=${BASH_REMATCH[1]}
        case $file in
            "$name.png" | "$name.txt" | "$name.manifest.json") ;;
            *) problem="$list lists an unexpected file: ${file:0:100}"; return 1 ;;
        esac
        if [[ " ${listed[*]-} " == *" $file "* ]]; then
            problem="$list lists $file twice"
            return 1
        fi
        listed+=("$file")
    done < "$1"
    if [[ " ${listed[*]-} " != *" $name.png "* || " ${listed[*]-} " != *" $name.manifest.json "* ]]; then
        problem="$list does not list $name.png and $name.manifest.json"
        return 1
    fi
}

# sha256sum -c --strict of NAME.sha256 in directory $1; what failed is in 'problem'
verify() {
    if ! problem=$(cd "$1" && sha256sum -c --strict --quiet "$name.sha256" 2>&1); then
        problem=${problem//$'\n'/ }
        return 1
    fi
}

published_ok() {
    [[ -f $target/$name.sha256 ]] && verify "$target"
}

fetch() {
    local file=$1 error
    if [[ -n ${SCORE_REMOTE:-} ]]; then
        error=$(timeout 600 scp "${scp_options[@]}" "$SCORE_REMOTE:$SCORE_REMOTE_OUTBOX/$file" \
                "$work/$file" 2>&1) \
            || fail "cannot copy $file from $SCORE_REMOTE:$SCORE_REMOTE_OUTBOX: ${error:-timed out}"
    else
        error=$(cp "$SCORE_REMOTE_OUTBOX/$file" "$work/$file" 2>&1) \
            || fail "cannot copy $file from $SCORE_REMOTE_OUTBOX: $error"
    fi
}

# Copy the checked files of directory $1 into a temporary directory in the
# target (same file system, and the target's SELinux context), check the copies,
# then rename them into place: figure and caption, then the manifest, then
# NAME.sha256. With $2 = true, the published copy is kept as NAME.prev.* first.
install_set() {
    local from=$1 keep_previous=$2 file
    local order=("$name.png" "$name.txt" "$name.manifest.json" "$name.sha256")
    stage=$(mktemp -d "$target/.score_pull.XXXXXX")
    for file in "${order[@]}"; do
        if [[ -f $from/$file ]]; then
            cp -- "$from/$file" "$stage/$file"
            chmod 644 "$stage/$file"
        fi
    done
    verify "$stage" || fail "the copy in $target does not match its checksums: $problem"
    if $keep_previous && [[ -f $target/$name.sha256 ]]; then
        if published_ok && read_list "$target/$name.sha256"; then
            mkdir "$stage/prev"
            for file in "${listed[@]}" "$name.sha256"; do
                cp -- "$target/$file" "$stage/prev/$(prev_name "$file")"
                chmod 644 "$stage/prev/$(prev_name "$file")"
            done
            rm -f -- "$target/$name.prev."*
            mv -f -- "$stage/prev/"* "$target/"
        else
            log "WARN $name: the published copy does not match its checksums; $name.prev.* kept"
        fi
    fi
    for file in "${order[@]}"; do
        if [[ -f $stage/$file ]]; then
            mv -f -- "$stage/$file" "$target/$file"
        fi
    done
    if [[ ! -f $from/$name.txt ]]; then
        rm -f -- "$target/$name.txt"
    fi
    rm -rf -- "$stage"
    stage=
}

pull() {
    local files file through rendered sha old
    if [[ -f $root/$name.hold ]]; then
        log "SKIP $name: held since a rollback; remove $root/$name.hold to resume pulls"
        return 0
    fi
    work=$(mktemp -d "$root/pull.XXXXXX")
    fetch "$name.sha256"
    read_list "$work/$name.sha256" || fail "$problem; nothing published"
    files=("${listed[@]}")
    for file in "${files[@]}"; do
        fetch "$file"
    done
    verify "$work" || fail "checksums do not match, nothing published: $problem"
    if ! through=$(field data_through "$work/$name.manifest.json") || ! is_time "$through"; then
        fail "$name.manifest.json has no data_through; nothing published"
    fi
    if ! rendered=$(field rendered_at "$work/$name.manifest.json") || ! is_time "$rendered"; then
        fail "$name.manifest.json has no rendered_at; nothing published"
    fi
    if [[ $(field figure "$work/$name.manifest.json" || true) != "$name.png" ]]; then
        fail "$name.manifest.json does not describe $name.png; nothing published"
    fi
    sha=$(sha_of "$name.png" "$work/$name.sha256")

    if [[ -f $target/$name.sha256 && "$(< "$target/$name.sha256")" == "$(< "$work/$name.sha256")" ]] \
            && published_ok; then
        log "UNCHANGED $name: data_through=$through sha256=$sha"
        return 0
    fi
    if [[ -f $target/$name.manifest.json ]]; then
        if old=$(field data_through "$target/$name.manifest.json") && is_time "$old"; then
            if [[ $through < $old ]] && ! $allow_older; then
                fail "data_through $through is earlier than the published $old; nothing published (--allow-older publishes it)"
            fi
        else
            log "WARN $name: cannot read data_through of the published manifest"
        fi
    fi
    install_set "$work" true
    log "OK $name: data_through=$through rendered_at=$rendered sha256=$sha in $target"
}

check_stale() {
    local manifest=$target/$name.manifest.json rendered through age state=FRESH
    if [[ ! $hours =~ ^[0-9]+$ ]] || (( 10#$hours == 0 )); then
        echo "score_pull.sh: --check-stale needs a whole number of hours" >&2
        exit 2
    fi
    hours=$(( 10#$hours ))
    if [[ ! -f $manifest ]]; then
        echo "STALE $name: no published manifest in $target"
        exit 1
    fi
    if ! rendered=$(field rendered_at "$manifest") || ! is_time "$rendered"; then
        echo "STALE $name: no rendered_at in $manifest"
        exit 1
    fi
    through=$(field data_through "$manifest") || through=unknown
    age=$(( $(date -u +%s) - $(epoch "$rendered") ))
    if (( age > hours * 3600 )); then
        state=STALE
    fi
    echo "$state $name: rendered_at $rendered ($(( age / 3600 )) h ago, limit $hours h), data_through $through, in $target"
    [[ $state == FRESH ]] || exit 1
}

rollback() {
    local file through sha
    if [[ ! -f $target/$name.prev.sha256 ]]; then
        fail "rollback: no $name.prev.sha256 in $target; nothing restored"
    fi
    work=$(mktemp -d "$root/pull.XXXXXX")
    cp -- "$target/$name.prev.sha256" "$work/$name.sha256"
    read_list "$work/$name.sha256" || fail "rollback: $problem; nothing restored"
    for file in "${listed[@]}"; do
        if [[ ! -f $target/$(prev_name "$file") ]]; then
            fail "rollback: $(prev_name "$file") is missing; nothing restored"
        fi
        cp -- "$target/$(prev_name "$file")" "$work/$file"
    done
    verify "$work" || fail "rollback: the previous copy does not match its checksums, nothing restored: $problem"
    through=$(field data_through "$work/$name.manifest.json") || through=unknown
    sha=$(sha_of "$name.png" "$work/$name.sha256")
    install_set "$work" false
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) rolled back to data_through $through; remove this file to resume pulls" \
        > "$root/$name.hold"
    log "ROLLBACK $name: restored data_through=$through sha256=$sha in $target; pulls held until $root/$name.hold is removed"
}

[[ $name =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]*$ ]] || fail "invalid --name: $name"
[[ -n ${SCORE_TARGET_DIR:-} ]] || fail "SCORE_TARGET_DIR is not set"
[[ -d $SCORE_TARGET_DIR ]] || fail "SCORE_TARGET_DIR $SCORE_TARGET_DIR is not a directory"
target=$(cd "$SCORE_TARGET_DIR" && pwd -P)

if [[ $mode == check ]]; then
    check_stale
    exit 0
fi

if [[ $mode == pull ]]; then
    [[ -n ${SCORE_REMOTE_OUTBOX:-} ]] || fail "SCORE_REMOTE_OUTBOX is not set"
    if [[ -n ${SCORE_REMOTE:-} ]]; then
        [[ $SCORE_REMOTE =~ ^([A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9.-]*$ ]] \
            || fail "SCORE_REMOTE must be user@host, not $SCORE_REMOTE"
        [[ $SCORE_REMOTE_OUTBOX =~ ^[A-Za-z0-9/._~-]+$ ]] \
            || fail "SCORE_REMOTE_OUTBOX may only have letters, digits and / . _ ~ -"
        scp_options=(-q -o BatchMode=yes -o ConnectTimeout=30
                     -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
        if [[ -n ${SCORE_SSH_KEY:-} ]]; then
            [[ -r $SCORE_SSH_KEY ]] || fail "SCORE_SSH_KEY $SCORE_SSH_KEY is not readable"
            scp_options+=(-i "$SCORE_SSH_KEY" -o IdentitiesOnly=yes)
        fi
    elif [[ ! -d $SCORE_REMOTE_OUTBOX ]]; then
        fail "SCORE_REMOTE_OUTBOX $SCORE_REMOTE_OUTBOX is not a directory (SCORE_REMOTE is empty: local mode)"
    fi
fi

root=${SCORE_STAGING_ROOT:-$HOME/score_staging}
mkdir -p "$root"
root=$(cd "$root" && pwd -P)
[[ $root != "$target" ]] || fail "SCORE_STAGING_ROOT and SCORE_TARGET_DIR must differ"

exec 9>> "$root/score_pull.lock"
if ! flock -n 9; then
    log "SKIP $name: another score_pull.sh run holds $root/score_pull.lock"
    exit 0
fi
# temporary directories of a killed run
find "$root" -maxdepth 1 -type d -name 'pull.*' -mmin +60 -exec rm -rf -- {} + || true
find "$target" -maxdepth 1 -type d -name '.score_pull.*' -mmin +60 -exec rm -rf -- {} + || true

if [[ $mode == rollback ]]; then
    rollback
else
    pull
fi
