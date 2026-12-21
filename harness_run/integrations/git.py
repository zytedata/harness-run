"""Git clone + token injection (DESIGN.md §8).

Two use cases share the same primitives:

* **Skill sources** (``skills.provision``) clone public skill repos — no auth needed,
  but ``clone`` accepts an optional token for private repos.
* **Repo provisioning** (``provision_repos``) clones the target repos into the per-job cwd
  before the agent loop, authenticating with a token named by ``RepoSource.auth`` and resolved
  at runtime from the per-invocation ``secrets`` (never baked into the deployed engine —
  DESIGN.md §3.5), and configuring a commit identity so the agent can branch/commit/push.

The token is served to git by a credential helper (:func:`_install_credentials`) that reads it
from a file inside ``.git``, so the agent's ``git push`` works without handling credentials
itself, while ``origin`` stays credential-free and commands like ``git remote -v`` or
``git config -l`` never print it. The agent can still read that file: the real defense is a
*scoped* token, not hiding. Injection is **host-aware**: GitHub uses ``x-access-token``,
Bitbucket ``x-token-auth``, GitLab ``oauth2`` (default ``x-access-token``). The token is
redacted from clone errors, is not placed in the agent's environment, and is scrubbed from
``.git`` before a checkpoint snapshot (:func:`scrub_repo_tokens`) then restored on resume
(:func:`reauth_repos`). Uses stdlib ``subprocess``; no third-party import.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# Host substring -> the userinfo *username* git wants alongside a token over HTTPS. The token
# is the password. Default (unmatched host) is GitHub's scheme, the most common.
_HOST_AUTH_USER = (
    ("bitbucket.org", "x-token-auth"),
    ("gitlab", "oauth2"),
    ("github", "x-access-token"),
)
_DEFAULT_AUTH_USER = "x-access-token"

# Strips any ``user[:pass]@`` userinfo from an https URL (redaction / credential scrubbing).
_USERINFO_RE = re.compile(r"(https://)[^/@\s]+@")

# File under the repository's common git dir holding the credential, in the format of the git
# credential helper protocol. The helper that serves it is read-only: it ignores the ``store``
# and ``erase`` actions, so a failed push cannot delete the token for the rest of the run.
_CREDENTIAL_FILE = "harness-run-credential"
_CREDENTIAL_HELPER = (
    '!f() { test "$1" = get || return 0; '
    'c="$(git rev-parse --git-common-dir)/' + _CREDENTIAL_FILE + '"; '
    'test -f "$c" && cat "$c"; }; f'
)


def _host(url: str) -> str:
    return url[len("https://"):].split("/", 1)[0]


def _auth_user_for(url: str) -> str:
    host = _host(url).lower()
    for needle, user in _HOST_AUTH_USER:
        if needle in host:
            return user
    return _DEFAULT_AUTH_USER


def _auth_url(url: str, token: str, user: str | None = None) -> str:
    """Embed ``token`` into an https git ``url`` as ``https://<user>:<token>@host/...``.

    ``user`` overrides the userinfo username; when ``None`` a host-appropriate default is used
    (GitHub ``x-access-token``, Bitbucket ``x-token-auth``, GitLab ``oauth2``). Set ``user`` for
    schemes that pair the token with a real account name — e.g. a Bitbucket **API token**, which
    authenticates as ``https://<account>:<token>@bitbucket.org/...``.
    """
    if not url.startswith("https://"):
        raise ValueError(f"only https git URLs supported for token auth, got: {url}")
    user = user or _auth_user_for(url)
    return f"https://{user}:{token}@{url[len('https://'):]}"


def _credential(url: str, token: str, user: str | None) -> str:
    """Return the credential file contents for *token* on *url* (see :func:`_auth_url`)."""
    user = user or _auth_user_for(url)
    if any(c in v for v in (user, token) for c in "\r\n\0"):
        raise ValueError("git credentials must not contain newlines or NUL characters")
    return f"username={user}\npassword={token}\n"


def _install_credentials(repo_dir: Path, url: str, credential: str) -> None:
    """Point ``origin`` at the credential-free *url* and serve *credential* through a helper.

    The helper is scoped to the host of *url*, and an empty helper entry before it keeps
    helpers from the system or global config (e.g. a developer's keychain) from answering
    first.
    """
    def git(*args: str, check: bool = True) -> str:
        return subprocess.run(
            ["git", *args], cwd=str(repo_dir), check=check, capture_output=True, text=True,
        ).stdout.strip()

    cred = Path(repo_dir, git("rev-parse", "--git-common-dir"), _CREDENTIAL_FILE)
    cred.touch(mode=0o600)
    cred.write_text(credential)
    git("remote", "set-url", "origin", url)
    key = f"credential.https://{_host(url)}.helper"
    git("config", "--unset-all", key, check=False)  # exits 5 when unset
    git("config", "--add", key, "")
    git("config", "--add", key, _CREDENTIAL_HELPER)


def redact(text: str, token: str | None) -> str:
    return text.replace(token, "<TOKEN>") if token else text


def repo_name(repo_url: str) -> str:
    name = repo_url.rstrip("/").split("/")[-1]
    return name[:-4] if name.endswith(".git") else name


def _set_commit_identity(repo_dir: Path, user_name: str, user_email: str) -> None:
    for cfg_key, val in (("user.name", user_name), ("user.email", user_email)):
        subprocess.run(["git", "config", cfg_key, val], cwd=str(repo_dir), check=False)


def clone(
    url: str,
    ref: str | None = None,
    dest: Path | None = None,
    token: str | None = None,
    auth_user: str | None = None,
) -> Path:
    """Plain ``git clone`` of ``url`` (optionally at ``ref``) into ``dest``; return the dir.

    If ``dest`` is ``None`` a fresh temp directory is created under the system temp. With
    ``ref`` the clone is shallow (``--depth 1``). No token is needed for public repos; pass
    ``token`` to inject host-aware token-authenticated HTTPS for private ones (``auth_user``
    overrides the userinfo username). The token is redacted from any error message, and
    after the clone it is served by a credential helper instead of being kept in ``origin``.
    """
    dest = Path(dest) if dest is not None else Path(tempfile.mkdtemp(prefix="rat-clone-"))
    credential = _credential(url, token, auth_user) if token else None
    target = _auth_url(url, token, auth_user) if token else url
    cmd = ["git", "clone"]
    if ref:
        cmd += ["--branch", ref, "--depth", "1"]
    cmd += [target, str(dest)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and ref and _looks_like_commit(ref):
        # ``--branch`` takes a branch or tag only; a commit pin needs a full clone + checkout.
        shutil.rmtree(dest, ignore_errors=True)
        proc = subprocess.run(["git", "clone", target, str(dest)], capture_output=True, text=True)
        if proc.returncode == 0:
            proc = subprocess.run(
                ["git", "checkout", "--detach", "-q", ref], cwd=str(dest), capture_output=True, text=True,
            )
    if credential and (dest / ".git").is_dir():  # also when only the commit checkout failed
        _install_credentials(dest, url, credential)
    if proc.returncode != 0:
        raise RuntimeError("git clone failed: " + redact(proc.stderr, token)[:500])
    return dest


def _looks_like_commit(ref: str) -> bool:
    return 7 <= len(ref) <= 40 and all(c in "0123456789abcdef" for c in ref.lower())


def head_commit(repo_dir: Path) -> str:
    """The full commit id ``repo_dir``'s HEAD points at (provenance of a resolved source)."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("git rev-parse failed: " + proc.stderr[:300])
    return proc.stdout.strip()


def provision_repo(
    job_dir: Path,
    repo_url: str,
    token: str,
    *,
    auth_user: str | None = None,
    user_name: str = "Agent",
    user_email: str = "agent@example.com",
) -> Path:
    """Clone ``repo_url`` into ``job_dir/<name>`` with token auth + commit/push config.

    Returns the cloned repo directory. Raises on clone failure (token redacted from the error).
    """
    repo_dir = Path(job_dir) / repo_name(repo_url)
    clone(repo_url, dest=repo_dir, token=token, auth_user=auth_user)
    _set_commit_identity(repo_dir, user_name, user_email)
    return repo_dir


def provision_repos(
    job_dir: Path,
    repos,
    secrets: dict | None = None,
    *,
    user_name: str = "Agent",
    user_email: str = "agent@example.com",
) -> list[str]:
    """Clone each ``RepoSource`` in ``repos`` into ``job_dir`` before the agent runs.

    Each repo's ``auth`` names a per-invocation secret; when that secret is present and the URL
    is HTTPS, the clone is token-authenticated (push-ready, host-aware, with a commit identity),
    otherwise it's a plain read-only clone (fine for public repos). Honors each source's ``ref``.
    Returns the cloned directory names (under ``job_dir``).
    """
    if not repos:
        return []
    secrets = secrets or {}
    names: list[str] = []
    for repo in repos:
        dest = Path(job_dir) / repo_name(repo.url)
        token = secrets.get(repo.auth) if getattr(repo, "auth", None) else None
        use_token = token if (token and repo.url.startswith("https://")) else None
        clone(repo.url, ref=repo.ref, dest=dest, token=use_token,
              auth_user=getattr(repo, "auth_user", None))
        if use_token:  # configure a commit identity so the agent can commit + push
            _set_commit_identity(dest, user_name, user_email)
        names.append(dest.name)
    return names


def reauth_repos(job_dir: Path, repos, secrets: dict | None = None) -> list[str]:
    """Restore push credentials into restored repos (resume after a checkpoint).

    Checkpoint snapshots are credential-scrubbed (:func:`scrub_repo_tokens`), so a restored
    workspace has no token. On resume we install the token from the freshly supplied
    per-invocation ``secrets`` (host-aware) so the agent can push again. Repos without
    an ``auth`` secret, or whose dir is missing, are skipped. Returns the re-authed dir names.
    """
    if not repos:
        return []
    secrets = secrets or {}
    names: list[str] = []
    for repo in repos:
        token = secrets.get(repo.auth) if getattr(repo, "auth", None) else None
        if not (token and repo.url.startswith("https://")):
            continue
        dest = Path(job_dir) / repo_name(repo.url)
        if not (dest / ".git").is_dir():
            continue
        _install_credentials(
            dest, repo.url, _credential(repo.url, token, getattr(repo, "auth_user", None)),
        )
        names.append(dest.name)
    return names


def scrub_repo_tokens(job_dir) -> int:
    """Strip credentials from every ``.git`` dir under ``job_dir`` in place.

    Deletes the credential helper's token file and rewrites any
    ``https://<user>:<token>@host/...`` URL in ``.git/config`` to ``https://host/...``, so a
    checkpoint snapshot never captures a token. Returns the number of ``.git`` dirs changed.
    Raises on an unreadable/unwritable config: callers must not archive a workspace
    whose credential scrub could not be completed. Idempotent on success. Error text
    deliberately excludes config contents, paths and underlying exception messages.
    """
    changed = 0
    for cfg in Path(job_dir).glob("**/.git/config"):
        cred = cfg.with_name(_CREDENTIAL_FILE)
        try:
            cred.unlink()
        except FileNotFoundError:
            dirty = False
        except OSError:
            raise RuntimeError(
                "Git credential scrub failed: credential could not be removed"
            ) from None
        else:
            dirty = True
        try:
            text = cfg.read_text()
        except (OSError, UnicodeError):
            raise RuntimeError("Git credential scrub failed: config could not be read") from None
        scrubbed = _USERINFO_RE.sub(r"\1", text)
        if scrubbed != text:
            try:
                cfg.write_text(scrubbed)
                dirty = True
            except (OSError, UnicodeError):
                raise RuntimeError("Git credential scrub failed: config could not be written") from None
        changed += dirty
    return changed
