"""tools/sync_production.sh against a throwaway git remote."""

import os
import pathlib
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'sync_production.sh'
FIRST_TAG = 'production/20000101T000000Z'
ENV = dict(os.environ,
           GIT_AUTHOR_NAME='test', GIT_AUTHOR_EMAIL='test@example.invalid',
           GIT_COMMITTER_NAME='test', GIT_COMMITTER_EMAIL='test@example.invalid',
           GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')


def git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, env=ENV, check=True,
                          capture_output=True, text=True).stdout.strip()


class Repo:
    """A bare 'remote' with a production branch and a clone to run the script in."""

    def __init__(self, tmp_path):
        self.remote = tmp_path / 'remote.git'
        self.clone = tmp_path / 'clone'
        git(tmp_path, 'init', '-q', '--bare', str(self.remote))
        git(tmp_path, 'init', '-q', str(self.clone))
        git(self.clone, 'remote', 'add', 'origin', str(self.remote))
        self.branch('production', None, {'a.txt': 'base\n'})
        git(self.clone, 'tag', FIRST_TAG, 'HEAD')
        git(self.clone, 'push', '-q', 'origin', f'refs/tags/{FIRST_TAG}')

    def branch(self, name, parent, files, author=None):
        """Commit files on top of parent (a remote branch) and push as branch name."""
        if parent:
            git(self.clone, 'fetch', '-q', 'origin')
            git(self.clone, 'checkout', '-q', '--detach', f'origin/{parent}')
        for path, text in files.items():
            (self.clone / path).write_text(text)
        git(self.clone, 'add', '-A')
        git(self.clone, 'commit', '-q', '-m', f'{name} change',
            *(['--author', author] if author else []))
        git(self.clone, 'push', '-q', 'origin', f'HEAD:refs/heads/{name}')

    def remote_git(self, *args):
        return git(self.clone, '--git-dir', str(self.remote), *args)

    def sync(self, *args):
        return subprocess.run(['bash', str(SCRIPT), '-y', *args], cwd=self.clone, env=ENV,
                              capture_output=True, text=True)

    def production(self):
        return self.remote_git('rev-parse', 'production')

    def production_files(self):
        return self.remote_git('ls-tree', '-r', '--name-only', 'production').split()

    def authors(self):
        return set(self.remote_git('log', '--format=%an <%ae>', 'production').splitlines())

    def is_ancestor(self, old, new):
        return subprocess.run(['git', '--git-dir', str(self.remote), 'merge-base',
                               '--is-ancestor', old, new], env=ENV).returncode == 0


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_dry_run_pushes_nothing(repo):
    repo.branch('stack-top', 'production', {'b.txt': 'b\n'})
    before = repo.production()
    result = repo.sync('-n', 'stack-top')
    assert result.returncode == 0, result.stderr
    assert 'b.txt' in result.stdout
    assert repo.production() == before


def test_sync_merges_sources_keeps_commits_and_tags(repo):
    repo.branch('stack-top', 'production', {'b.txt': 'b\n'},
                author='Jane Doe <jane@example.invalid>')
    repo.branch('other-pr', 'production', {'c.txt': 'c\n'})
    before = repo.production()
    result = repo.sync('stack-top', 'other-pr')
    assert result.returncode == 0, result.stderr
    after = repo.production()
    assert repo.is_ancestor(before, after)
    assert repo.is_ancestor(repo.remote_git('rev-parse', 'stack-top'), after)
    assert repo.is_ancestor(repo.remote_git('rev-parse', 'other-pr'), after)
    assert 'Jane Doe <jane@example.invalid>' in repo.authors()
    assert repo.production_files() == ['a.txt', 'b.txt', 'c.txt']
    tags = repo.remote_git('tag', '--points-at', after).split()
    assert len(tags) == 1 and tags[0].startswith('production/')

    again = repo.sync('stack-top', 'other-pr')
    assert again.returncode == 0, again.stderr
    assert 'already up to date' in again.stdout
    assert repo.production() == after


def test_second_sync_merges_new_review_commits(repo):
    repo.branch('stack-top', 'production', {'b.txt': 'b\n'})
    assert repo.sync('stack-top').returncode == 0
    first = repo.production()
    repo.branch('stack-top', 'stack-top', {'b.txt': 'b, after review\n'})
    result = repo.sync('stack-top')
    assert result.returncode == 0, result.stderr
    assert repo.is_ancestor(first, repo.production())
    assert repo.remote_git('show', 'production:b.txt') == 'b, after review'


def test_refuses_commits_made_directly_on_production(repo):
    repo.branch('production', 'production', {'hotfix.txt': 'x\n'})
    repo.branch('stack-top', 'production', {'b.txt': 'b\n'})
    before = repo.production()
    result = repo.sync('stack-top')
    assert result.returncode != 0
    assert 'not added by this script' in result.stderr
    assert repo.production() == before


def test_refuses_conflicting_sources_and_cleans_up(repo):
    repo.branch('stack-top', 'production', {'a.txt': 'one\n'})
    repo.branch('other-pr', 'production', {'a.txt': 'two\n'})
    before = repo.production()
    result = repo.sync('stack-top', 'other-pr')
    assert result.returncode != 0
    assert 'conflict' in result.stderr
    assert repo.production() == before
    assert len(git(repo.clone, 'worktree', 'list').splitlines()) == 1
