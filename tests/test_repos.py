"""RepoSource serialization + provision_repos (clone before the agent runs), offline."""

from __future__ import annotations

import subprocess

import pytest

from harness_run import AgentSpec, RepoSource
from harness_run.integrations.git import (
    _CREDENTIAL_FILE,
    _CREDENTIAL_HELPER,
    _auth_url,
    clone,
    provision_repos,
    reauth_repos,
    scrub_repo_tokens,
)


def test_reposource_and_spec_roundtrip():
    r = RepoSource.git("https://bitbucket.org/o/r", ref="v1", auth="BB_TOKEN", auth_user="alice")
    assert r.url == "https://bitbucket.org/o/r" and r.ref == "v1"
    assert r.auth == "BB_TOKEN" and r.auth_user == "alice"
    assert RepoSource.from_dict(r.to_dict()) == r
    spec = AgentSpec(harness="claude-code", name="a", model="m", repos=[RepoSource.git("https://x/y")])
    assert AgentSpec.from_dict(spec.to_dict()) == spec  # repos survive dict round-trip


def test_auth_url_is_host_aware():
    # Each host gets the userinfo username git expects with a token over HTTPS.
    assert _auth_url("https://github.com/o/r", "T") == "https://x-access-token:T@github.com/o/r"
    assert _auth_url("https://bitbucket.org/o/r", "T") == "https://x-token-auth:T@bitbucket.org/o/r"
    assert _auth_url("https://gitlab.com/o/r", "T") == "https://oauth2:T@gitlab.com/o/r"
    # Unknown host falls back to the GitHub scheme.
    assert _auth_url("https://git.acme.io/o/r", "T") == "https://x-access-token:T@git.acme.io/o/r"
    # An explicit user overrides the host default — the Bitbucket API-token scheme
    # (`https://<account>:<token>@bitbucket.org/...`).
    assert _auth_url("https://bitbucket.org/o/r", "T", "alice") == "https://alice:T@bitbucket.org/o/r"


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _make_src(parent, name):
    # A tiny local git repo (no network, no token).
    src = parent / name
    src.mkdir(parents=True)
    _git(src, "init", "-q")
    (src / "hello.txt").write_text("hi")
    _git(src, "add", "-A")
    _git(src, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return src


def test_provision_repos_clones_into_job_dir(tmp_path):
    src = _make_src(tmp_path, "myrepo")
    job = tmp_path / "job"
    job.mkdir()
    names = provision_repos(job, (RepoSource.git(str(src)),), secrets={})
    assert names == ["myrepo"]
    assert (job / "myrepo" / "hello.txt").read_text() == "hi"


def test_provision_repos_empty_is_noop(tmp_path):
    assert provision_repos(tmp_path, (), secrets={}) == []


def _out(repo_dir, *args, stdin=None):
    return subprocess.run(
        ["git", *args], cwd=str(repo_dir), check=True, capture_output=True, text=True,
        input=stdin,
    ).stdout.strip()


def _origin(repo_dir):
    return _out(repo_dir, "remote", "get-url", "origin")


def _fill(repo_dir, host):
    return _out(repo_dir, "credential", "fill", stdin=f"protocol=https\nhost={host}\n\n")


def test_provision_repos_keeps_token_out_of_git_config(tmp_path, monkeypatch):
    # Route the token-authenticated https URL to a local repo, so the clone runs offline.
    src = _make_src(tmp_path / "src", "spiders")
    url = "https://bitbucket.org/acme/spiders"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{src}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", _auth_url(url, "SEKRET"))

    job = tmp_path / "job"
    job.mkdir()
    repos = (RepoSource.git(url, auth="BB_TOKEN"),)
    assert provision_repos(job, repos, {"BB_TOKEN": "SEKRET"}) == ["spiders"]
    monkeypatch.delenv("GIT_CONFIG_COUNT")
    repo = job / "spiders"
    assert (repo / "hello.txt").read_text() == "hi"
    assert _origin(repo) == url
    assert "SEKRET" not in _out(repo, "remote", "-v") + _out(repo, "config", "-l")
    leaks = [
        f for f in (repo / ".git").rglob("*")
        if f.is_file() and b"SEKRET" in f.read_bytes() and f.name != _CREDENTIAL_FILE
    ]
    assert leaks == []
    # Push authenticates through the helper, from any directory of the repo.
    (repo / "sub").mkdir()
    assert "username=x-token-auth\npassword=SEKRET" in _fill(repo / "sub", "bitbucket.org")


def test_clone_failing_commit_checkout_keeps_token_out_of_origin(tmp_path, monkeypatch):
    src = _make_src(tmp_path / "src", "spiders")
    url = "https://bitbucket.org/acme/spiders"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{src}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", _auth_url(url, "SEKRET"))
    dest = tmp_path / "clone"
    with pytest.raises(RuntimeError):
        clone(url, ref="deadbeef", dest=dest, token="SEKRET")
    monkeypatch.delenv("GIT_CONFIG_COUNT")
    assert _origin(dest) == url


def test_scrub_and_reauth_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    # A global helper with other credentials, e.g. a developer's keychain, is not consulted.
    global_config = tmp_path / "gitconfig"
    global_config.write_text(
        '[credential]\n\thelper = "!f() { echo username=o; echo password=OTHER; }; f"\n'
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    # A cloned repo whose origin carries a push token, as older versions embedded it.
    job = tmp_path / "job"
    repo = job / "spiders"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    url = "https://bitbucket.org/acme/spiders"
    _git(repo, "remote", "add", "origin", _auth_url(url, "SEKRET"))
    assert "SEKRET" in _origin(repo)

    # Scrub before a checkpoint snapshot: the token is stripped from .git/config.
    assert scrub_repo_tokens(job) == 1
    assert _origin(repo) == url

    # On resume, reauth serves the token from this turn's secrets (host-aware) through the
    # credential helper, keeping origin credential-free.
    repos = (RepoSource.git(url, auth="BB_TOKEN", auth_user="alice"),)
    assert reauth_repos(job, repos, {"BB_TOKEN": "SEKRET2"}) == ["spiders"]
    assert _origin(repo) == url
    assert "username=alice\npassword=SEKRET2" in _fill(repo, "bitbucket.org")
    # Reauth is repeatable without stacking helpers.
    assert reauth_repos(job, repos, {"BB_TOKEN": "SEKRET3"}) == ["spiders"]
    helpers = _out(repo, "config", "-z", "--get-all", "credential.https://bitbucket.org.helper")
    assert helpers.split("\0") == ["", _CREDENTIAL_HELPER, ""]
    assert "password=SEKRET3" in _fill(repo, "bitbucket.org")

    # The scrub removes the credential file, and a scrubbed repo has no credentials to serve.
    assert scrub_repo_tokens(job) == 1
    assert scrub_repo_tokens(job) == 0
    assert not list((repo / ".git").glob(_CREDENTIAL_FILE))
    with pytest.raises(subprocess.CalledProcessError):
        _fill(repo, "bitbucket.org")

    # No token supplied → reauth is a no-op.
    assert reauth_repos(job, repos, {}) == []
    assert _origin(repo) == url


def test_reauth_rejects_multiline_token(tmp_path):
    repo = tmp_path / "spiders"
    repo.mkdir()
    _git(repo, "init", "-q")
    repos = (RepoSource.git("https://github.com/acme/spiders", auth="T"),)
    with pytest.raises(ValueError):
        reauth_repos(tmp_path, repos, {"T": "a\nhost=evil.example"})
