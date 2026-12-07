"""GitHub CLI (gh) wrapper. gh handles login, so no personal access token is needed."""
from __future__ import annotations

import json
import subprocess

from .shell import have, run


class GhError(Exception):
    pass


_cache: dict = {}


def installed() -> bool:
    return have("gh")


def _gh(args, cwd=None, timeout=120) -> str:
    r = run(["gh", *args], cwd=cwd, timeout=timeout)
    if not r.ok:
        raise GhError((r.err or r.out).strip() or f"gh {' '.join(args[:2])} failed (exit {r.code})")
    return r.out


def auth_ok() -> bool:
    return run(["gh", "auth", "status"]).ok


def login_interactive() -> bool:
    """Browser/device login handled entirely by gh."""
    code = subprocess.call(["gh", "auth", "login", "--hostname", "github.com", "--git-protocol", "https", "--web"])
    run(["gh", "auth", "setup-git"])
    _cache.clear()
    return code == 0


def setup_git() -> None:
    run(["gh", "auth", "setup-git"])


def api(path: str, method: str = "GET", fields: dict | None = None, raw: bool = False):
    args = ["api", path]
    if method != "GET":
        args += ["--method", method]
        for k, v in (fields or {}).items():
            args += ["-f", f"{k}={v}"]
    if raw:
        args += ["-H", "Accept: application/vnd.github.raw+json"]
    out = _gh(args)
    if raw:
        return out
    return json.loads(out) if out.strip() else None


def user() -> dict:
    if "user" not in _cache:
        _cache["user"] = api("user")
    return _cache["user"]


def whoami() -> str:
    return user()["login"]


def resolve(repo: str) -> str:
    """'name' -> 'me/name'; 'owner/name' stays; full URLs are trimmed."""
    repo = repo.strip().removesuffix(".git")
    for p in ("https://github.com/", "http://github.com/", "github.com/"):
        if repo.startswith(p):
            repo = repo[len(p):]
    return repo if "/" in repo else f"{whoami()}/{repo}"


# ---------- repos ----------
def repo_exists(full: str) -> bool:
    return run(["gh", "repo", "view", full, "--json", "name"]).ok


def create_repo(full: str, path: str, visibility: str, description: str = "") -> str:
    """Creates an EMPTY repo on GitHub. The caller sets `origin` itself (`gh repo create --source` fails when the
    folder already has an origin - e.g. one left over from an earlier, failed publish)."""
    args = ["repo", "create", full, f"--{visibility}"]
    if description:
        args += ["--description", description]
    _gh(args, cwd=path, timeout=120)
    return f"https://github.com/{full}"


def wait_exists(full: str, seconds: int = 12) -> bool:
    """A brand-new repo can take a moment before git can push to it."""
    import time
    for i in range(max(1, seconds // 2)):
        if repo_exists(full):
            return True
        time.sleep(2)
    return False


def list_repos(owner: str | None = None, limit: int = 100) -> list:
    args = ["repo", "list"] + ([owner] if owner else []) + [
        "--limit", str(limit), "--json",
        "name,nameWithOwner,description,isPrivate,isFork,isArchived,stargazerCount,forkCount,updatedAt,url,primaryLanguage",
    ]
    return json.loads(_gh(args) or "[]")


def repo_info(full: str) -> dict:
    d = api(f"repos/{full}")
    keys = ["full_name", "description", "private", "fork", "archived", "default_branch", "language", "license",
            "stargazers_count", "forks_count", "subscribers_count", "open_issues_count", "size", "topics",
            "homepage", "created_at", "pushed_at", "html_url", "has_issues", "has_wiki"]
    out = {k: d.get(k) for k in keys}
    if isinstance(out.get("license"), dict):
        out["license"] = out["license"].get("spdx_id")
    return out


def edit_repo(full, description=None, homepage=None, visibility=None, add_topics=None, remove_topics=None) -> str:
    args = ["repo", "edit", full]
    if description is not None:
        args += ["--description", description]
    if homepage is not None:
        args += ["--homepage", homepage]
    if visibility:
        args += ["--visibility", visibility, "--accept-visibility-change-consequences"]
    for t in add_topics or []:
        args += ["--add-topic", t]
    for t in remove_topics or []:
        args += ["--remove-topic", t]
    if len(args) == 3:
        raise GhError("nothing to change")
    _gh(args)
    return f"Updated {full}"


def rename_repo(full: str, new_name: str) -> str:
    _gh(["repo", "rename", new_name, "-R", full, "--yes"])
    return f"Renamed {full} -> {full.split('/')[0]}/{new_name}"


def archive_repo(full: str) -> str:
    _gh(["repo", "archive", full, "--yes"])
    return f"Archived {full}"


def delete_repo(full: str) -> str:
    r = run(["gh", "repo", "delete", full, "--yes"])
    if not r.ok:
        msg = (r.err or r.out).strip()
        if "delete_repo" in msg:
            msg += "\nFix: run `gh auth refresh -s delete_repo` once, then try again."
        raise GhError(msg)
    return f"Deleted {full}"


def repo_tree(full: str) -> list:
    d = api(f"repos/{full}/git/trees/HEAD?recursive=1")
    return [{"path": t["path"], "type": t["type"], "size": t.get("size")} for t in d.get("tree", [])]


def read_remote_file(full: str, path: str, ref: str = "") -> str:
    q = f"?ref={ref}" if ref else ""
    return api(f"repos/{full}/contents/{path}{q}", raw=True)


def traffic(full: str, kind: str):
    return api(f"repos/{full}/traffic/{kind}")  # kind: views | clones (needs push access)


# ---------- issues / PRs ----------
def issues(full, state="open", limit=20) -> list:
    return json.loads(_gh(["issue", "list", "-R", full, "--state", state, "--limit", str(limit), "--json",
                           "number,title,state,author,labels,createdAt,url"]) or "[]")


def issue_view(full, number) -> dict:
    return json.loads(_gh(["issue", "view", str(number), "-R", full, "--json",
                           "number,title,state,body,author,labels,comments,url,createdAt"]))


def issue_create(full, title, body="", labels=None) -> str:
    args = ["issue", "create", "-R", full, "--title", title, "--body", body or ""]
    for lb in labels or []:
        args += ["--label", lb]
    return _gh(args).strip()


def issue_comment(full, number, body) -> str:
    return _gh(["issue", "comment", str(number), "-R", full, "--body", body]).strip()


def issue_close(full, number, comment="", reason="completed") -> str:
    args = ["issue", "close", str(number), "-R", full, "--reason", reason]
    if comment:
        args += ["--comment", comment]
    _gh(args)
    return f"Closed {full}#{number}"


def issue_reopen(full, number) -> str:
    _gh(["issue", "reopen", str(number), "-R", full])
    return f"Reopened {full}#{number}"


def issue_labels(full, number, add=None, remove=None) -> str:
    args = ["issue", "edit", str(number), "-R", full]
    if add:
        args += ["--add-label", ",".join(add)]
    if remove:
        args += ["--remove-label", ",".join(remove)]
    _gh(args)
    return f"Updated labels on {full}#{number}"


def prs(full, state="open", limit=20) -> list:
    return json.loads(_gh(["pr", "list", "-R", full, "--state", state, "--limit", str(limit), "--json",
                           "number,title,state,author,url,isDraft"]) or "[]")


# ---------- commits / tags / releases ----------
def commits(full: str, limit: int = 20) -> list:
    d = api(f"repos/{full}/commits?per_page={min(int(limit), 100)}") or []
    return [{"sha": c["sha"][:7], "message": (c["commit"]["message"] or "").split("\n")[0],
             "by": ((c.get("author") or {}).get("login") or c["commit"]["author"]["name"]),
             "date": c["commit"]["author"]["date"][:10]} for c in d]


def tags_list(full: str, limit: int = 30) -> list:
    d = api(f"repos/{full}/tags?per_page={min(int(limit), 100)}") or []
    return [{"tag": t["name"], "sha": t["commit"]["sha"][:7]} for t in d]


def releases(full: str, limit: int = 20) -> list:
    return json.loads(_gh(["release", "list", "-R", full, "--limit", str(limit), "--json",
                           "tagName,name,isDraft,isPrerelease,publishedAt"]) or "[]")


def release_create(full: str, tag: str, title: str = "", notes: str = "", prerelease: bool = False, draft: bool = False) -> str:
    """Creates the tag on GitHub too when it does not exist yet."""
    args = ["release", "create", tag, "-R", full, "--title", title or tag]
    args += ["--notes", notes] if notes else ["--generate-notes"]
    if prerelease:
        args.append("--prerelease")
    if draft:
        args.append("--draft")
    return _gh(args).strip()


def release_delete(full: str, tag: str, cleanup_tag: bool = True) -> str:
    args = ["release", "delete", tag, "-R", full, "--yes"] + (["--cleanup-tag"] if cleanup_tag else [])
    _gh(args)
    return f"Deleted release {tag} in {full}"


def branches(full: str, limit: int = 30) -> list:
    d = api(f"repos/{full}/branches?per_page={min(int(limit), 100)}") or []
    return [b["name"] for b in d]


def delete_file_remote(full: str, path: str, message: str) -> str:
    """Delete one file from the default branch with a commit (gh api, no local clone needed)."""
    meta = api(f"repos/{full}/contents/{path}")
    if not isinstance(meta, dict) or "sha" not in meta:
        raise GhError(f"{path} is not a file in {full}")
    api(f"repos/{full}/contents/{path}", "DELETE", {"message": message, "sha": meta["sha"]})
    return f"Deleted {path} from {full}"


def refresh_scope(scope: str) -> bool:
    """Ask GitHub for one more permission (e.g. delete_repo). Opens the browser; needs the user."""
    return subprocess.call(["gh", "auth", "refresh", "-h", "github.com", "-s", scope]) == 0
