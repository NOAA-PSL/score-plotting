#!/usr/bin/env bash
# Merge the branches under review into the production branch. Run with -h for usage.

set -euo pipefail

usage() {
    cat <<'EOF'
usage: tools/sync_production.sh [-n] [-y] [-r REMOTE] SOURCE [SOURCE ...]

Merge SOURCE... into the production branch and push it. SOURCE is normally the
top branch of the review stack, followed by any other open pull request
branches (a branch on REMOTE, or a tag or commit). Merging keeps every commit
and its author, and production only moves forward: it is never rewritten.

Refuses to run if production has commits that this script did not add (the
newest production/* tag must point at production): open a pull request for
those changes instead. Tags every sync as production/<UTC timestamp>, so the
production host can roll back with: git checkout production/<timestamp>

Merge commits use your git user.name and user.email.

  -n         dry run: show what would change, push nothing
  -y         do not ask for confirmation
  -r REMOTE  git remote to use (default: origin)
  -h         show this help
EOF
}

die() { echo "sync_production: $*" >&2; exit 1; }

valid_name() { [[ $1 =~ ^[A-Za-z0-9._/][A-Za-z0-9._/-]*$ ]]; }

remote=origin
dry_run=false
assume_yes=false
while getopts ':nyr:h' opt; do
    case $opt in
        n) dry_run=true ;;
        y) assume_yes=true ;;
        r) remote=$OPTARG ;;
        h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
valid_name "$remote" || die "invalid remote name: $remote"
for name in "$@"; do
    valid_name "$name" || die "invalid source name: $name"
done

git rev-parse --git-dir >/dev/null 2>&1 || die "run this inside a clone of the repository"

echo "Fetching $remote ..."
git fetch --quiet --tags "$remote" "+refs/heads/*:refs/remotes/$remote/*"

prod=$(git rev-parse --verify --quiet "refs/remotes/$remote/production^{commit}") \
    || die "$remote has no production branch"

last_tag=$(git for-each-ref --sort=-refname --count=1 --format='%(refname:short)' \
    'refs/tags/production/')
[[ -n $last_tag ]] || die "no production/* tag found; tag the current production commit first"
if [[ $(git rev-parse "$last_tag^{commit}") != "$prod" ]]; then
    echo "production has commits that were not added by this script (since $last_tag):" >&2
    git --no-pager log --oneline "$last_tag..$prod" >&2 || true
    die "open a pull request for these changes (and include it in the sync) instead of committing to production"
fi

labels=()
shas=()
for name in "$@"; do
    if sha=$(git rev-parse --verify --quiet "refs/remotes/$remote/$name^{commit}"); then
        labels+=("$remote/$name")
    elif sha=$(git rev-parse --verify --quiet "$name^{commit}"); then
        labels+=("$name")
    else
        die "unknown branch, tag or commit: $name"
    fi
    shas+=("$sha")
done

tmp=$(mktemp -d "${TMPDIR:-/tmp}/sync_production.XXXXXX")
cleanup() {
    git worktree remove --force "$tmp" >/dev/null 2>&1 || rm -rf "$tmp"
    git worktree prune
}
trap cleanup EXIT

# merge in a throwaway worktree, so the user's own checkout is never touched
git worktree add --quiet --detach "$tmp" "$prod"
for i in "${!shas[@]}"; do
    if git -C "$tmp" merge-base --is-ancestor "${shas[$i]}" HEAD; then
        continue    # already in production
    fi
    if ! git -C "$tmp" merge --quiet --no-edit \
            -m "Merge ${labels[$i]} into production" "${shas[$i]}" >/dev/null; then
        echo "Merge conflict merging ${labels[$i]} into production:" >&2
        git -C "$tmp" diff --name-only --diff-filter=U >&2
        die "resolve the conflict in the pull request branches, then sync again"
    fi
done
new=$(git -C "$tmp" rev-parse HEAD)

if [[ $new == "$prod" ]]; then
    echo "production is already up to date ($prod, $last_tag)."
    exit 0
fi

echo
echo "Commits to add to production: $(git rev-list --count --no-merges "$prod..$new")"
git --no-pager log --no-merges --format='  %h %an | %s' "$prod..$new" | head -20
echo
echo "Changes to production files:"
git --no-pager diff --stat "$prod" "$new"
added_or_deleted=$(git --no-pager diff --name-status --diff-filter=AD "$prod" "$new")
if [[ -n $added_or_deleted ]]; then
    echo
    echo "Files added (A) or deleted (D):"
    echo "$added_or_deleted"
fi
echo

if $dry_run; then
    echo "Dry run: nothing pushed."
    exit 0
fi
if ! $assume_yes; then
    read -r -p "Push this to $remote/production? [y/N] " answer || answer=
    [[ $answer == [yY]* ]] || die "cancelled"
fi

tag="production/$(date -u +%Y%m%dT%H%M%SZ)"
n=2
base_tag=$tag
while git rev-parse --verify --quiet "refs/tags/$tag" >/dev/null; do
    tag="$base_tag-$n"
    n=$((n + 1))
done

# --atomic: the branch and the tag are updated together or not at all; a plain
# (non-force) push fails if production moved since we fetched it
git push --atomic --quiet "$remote" "$new:refs/heads/production" "$new:refs/tags/$tag"
git tag "$tag" "$new"
git update-ref "refs/remotes/$remote/production" "$new"

echo "production is now $new (tag $tag)."
echo "On the production host: git pull --ff-only (reinstall unless installed with pip install -e)."
echo "To roll back the host: git checkout $last_tag (then fix forward with a pull request)."
