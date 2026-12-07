"""Local git helpers."""
from __future__ import annotations

import os
from pathlib import Path

from .shell import Result, run


class GitError(Exception):
    pass


def _git(path, *args, input=None, timeout=300, check=True) -> Result:
    r = run(["git", *args], cwd=str(path), input=input, timeout=timeout)
    if check and not r.ok:
        raise GitError((r.err or r.out).strip() or f"git {args[0]} failed")
    return r


def is_repo(path) -> bool:
    return (Path(path) / ".git").exists()


def init(path, branch="main") -> None:
    _git(path, "init")
    _git(path, "symbolic-ref", "HEAD", f"refs/heads/{branch}")  # works on every git version


def has_commits(path) -> bool:
    return _git(path, "rev-parse", "--verify", "HEAD", check=False).ok


def current_branch(path) -> str:
    return _git(path, "symbolic-ref", "--short", "HEAD", check=False).out.strip()


def remote_url(path) -> str:
    return _git(path, "remote", "get-url", "origin", check=False).out.strip()


def add_remote(path, url) -> None:
    _git(path, "remote", "add", "origin", url)


def set_remote(path, url) -> None:
    """Point `origin` at url (adds it when the folder has none yet)."""
    if remote_url(path):
        _git(path, "remote", "set-url", "origin", url)
    else:
        _git(path, "remote", "add", "origin", url)


def github_repo(url: str) -> str:
    """'https://github.com/me/app.git/' or 'git@github.com:me/app.git' -> 'me/app' ('' when it is not a GitHub URL)."""
    u = (url or "").strip().rstrip("/")
    for pre in ("https://github.com/", "http://github.com/", "git@github.com:", "ssh://git@github.com/", "git://github.com/"):
        if u.lower().startswith(pre):
            u = u[len(pre):]
            break
    else:
        return ""
    u = u.removesuffix(".git").rstrip("/")
    return u if u.count("/") == 1 else ""


def ensure_identity(path, login: str, uid) -> None:
    """Commits fail without user.name/email; fall back to the GitHub noreply address."""
    if not _git(path, "config", "user.name", check=False).out.strip():
        _git(path, "config", "user.name", login)
    if not _git(path, "config", "user.email", check=False).out.strip():
        _git(path, "config", "user.email", f"{uid}+{login}@users.noreply.github.com")


def status(path) -> list:
    """[(status, path)] with status in A (new), M (modified), D (deleted). Honors .gitignore."""
    r = _git(path, "status", "--porcelain=v1", "-z", "-uall")
    parts, i, out = r.out.split("\0"), 0, []
    while i < len(parts):
        e = parts[i]
        i += 1
        if len(e) < 4:
            continue
        xy, p = e[:2], e[3:]
        if "R" in xy or "C" in xy:
            old = parts[i] if i < len(parts) else ""
            i += 1
            out.append(("A", p))
            if "R" in xy and old:
                out.append(("D", old))
            continue
        s = "A" if xy == "??" else "D" if "D" in xy else "A" if "A" in xy else "M"
        out.append((s, p))
    return out


def stage(path, files) -> None:
    files = list(files)
    for i in range(0, len(files), 150):  # keep Windows command lines short
        _git(path, "add", "-A", "--", *files[i:i + 150])


def has_staged(path) -> bool:
    return _git(path, "diff", "--cached", "--quiet", check=False).code == 1


def commit(path, subject: str, body: str = "") -> str:
    msg = subject.strip() + (("\n\n" + body.strip()) if body.strip() else "") + "\n"
    _git(path, "commit", "-F", "-", input=msg)
    return _git(path, "rev-parse", "--short", "HEAD").out.strip()


def push(path, branch) -> None:
    r = _git(path, "push", "-u", "origin", branch, timeout=1200, check=False)
    if not r.ok:
        raise GitError((r.err or r.out).strip())


def exclude_file(path) -> Path:
    p = Path(path) / ".git" / "info" / "exclude"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def commit_count(path) -> int:
    """Commits already on the current branch (0 for a new repo). %countcommit% continues from here."""
    r = _git(path, "rev-list", "--count", "HEAD", check=False)
    try:
        return int(r.out.strip()) if r.ok else 0
    except ValueError:
        return 0


def tags(path) -> list:
    return [t for t in _git(path, "tag", "--list", check=False).out.split() if t]


def tag(path, name: str, message: str = "") -> None:
    """Annotated tag on HEAD (a message makes it show up nicely in releases)."""
    if message:
        _git(path, "tag", "-a", name, "-m", message)
    else:
        _git(path, "tag", name)


def push_tag(path, name: str) -> None:
    _git(path, "push", "origin", name, timeout=300)
