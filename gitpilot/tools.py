"""Tools the agent can call. Each returns a string (usually JSON)."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import gh, gitops, memory, publish as pub, shell, stats, templates, ui


@dataclass
class Tool:
    name: str
    params: str
    desc: str
    fn: Callable
    danger: Optional[Callable] = None     # args -> message when the app must ask the user first


TOOLS: dict = {}


class Ctx:  # set by the agent session
    cfg: dict = {}
    llm = None


CTX = Ctx()


def tool(name, params, desc, danger=None):
    def deco(fn):
        TOOLS[name] = Tool(name, params, desc, fn, danger)
        return fn
    return deco


def param_names(params: str) -> list:
    """['path', 'name', ...] from a params string like "path, name, description='', visibility=private|public"."""
    flat = re.sub(r"\([^)]*\)", "", params or "")
    names = [part.strip().split("=")[0].strip() for part in flat.split(",")]
    return [n for n in names if re.fullmatch(r"[A-Za-z_]\w*", n)]


def short_params(params: str, limit: int = 60) -> str:
    """Argument names only (no defaults / explanations) for the compact prompt of local models."""
    names = param_names(params)
    return ", ".join(names)[:limit]


LOCAL_CORE = ("check_setup", "list_repos", "repo_info", "repo_stats", "total_stats", "list_issues", "view_issue", "create_issue",
              "publish_folder", "delete_repo", "create_release", "list_commits", "list_local", "read_local", "local_overview", "memory_write")


def visible(local: bool) -> list:
    """Tools shown to the model. Small local models read the prompt slowly, so they get the core set only."""
    return [t for t in TOOLS.values() if not local or t.name in LOCAL_CORE]


def openai_schemas(local: bool = False) -> list:
    """Every tool as an OpenAI-style function definition. Models that call tools natively (gpt-oss, Llama, GPT ...) need these,
    otherwise some servers (Groq) reject their tool call with 'Tool choice is none, but model called a tool'.
    The argument schema is left open on purpose so the model is never rejected for sending a number instead of a string."""
    out = []
    for t in visible(local):
        desc = t.desc.split(". ")[0][:80] if local else f"{t.desc} Arguments: {t.params or 'none'}"[:600]
        out.append({"type": "function", "function": {
            "name": t.name, "description": desc,
            "parameters": {"type": "object", "properties": {n: {} for n in param_names(t.params)}, "additionalProperties": True}}})
    return out


def J(obj, limit=7000) -> str:
    s = json.dumps(obj, ensure_ascii=False, indent=1, default=str)
    return s if len(s) <= limit else s[:limit] + "\n...[truncated]"


def b(v, default=False) -> bool:
    if v is None or v == "":
        return default
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def lst(v) -> list:
    if not v:
        return []
    return v if isinstance(v, list) else [x.strip() for x in str(v).split(",") if x.strip()]


def R(repo) -> str:
    return gh.resolve(str(repo))


# ---------- setup / publish ----------
@tool("check_setup", "", "Check git, gh and login status.")
def check_setup(**_):
    out = {"git": shell.have("git"), "gh": gh.installed()}
    out["gh_logged_in"] = gh.auth_ok() if out["gh"] else False
    if out["gh_logged_in"]:
        out["github_user"] = gh.whoami()
    return J(out)


# ---- publish_folder helpers: the AI often passes an invented owner ("me", "username") or a name GitHub would rewrite ("My App"),
# and then the push goes to a repo that does not exist: "remote: Repository not found".
_FAKE_OWNERS = {"me", "my", "myself", "user", "username", "owner", "your-username", "your_username", "yourusername",
                "github-username", "github_username", "none", "null", "n/a", "default", "self", "you"}
NOT_FOUND = re.compile(r"repository not found|repo(?:sitory)? .{0,40}not found|could not read from remote|"
                       r"does not appear to be a git repository", re.I)


def _clean_owner(owner) -> str:
    o = str(owner or "").strip().strip("@/ ").strip()
    if not o or o.lower() in _FAKE_OWNERS or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", o):
        return ""
    return o


def _clean_name(name, path) -> tuple:
    """(owner given inside the name or '', repo name GitHub will keep as it is)."""
    n = re.sub(r"^https?://github\.com/", "", str(name or "").strip(), flags=re.I)
    n = re.sub(r"\.git$", "", n, flags=re.I)
    parts = [x for x in re.split(r"[\\/]", n) if x.strip()]
    owner, n = (parts[-2], parts[-1]) if len(parts) >= 2 else ("", parts[0] if parts else "")
    n = re.sub(r"[^A-Za-z0-9._-]+", "-", n).strip("-.")
    if not n:
        n = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(str(path or "")).name).strip("-.") or "project"
    return owner, n


def _setup_git_auth() -> None:
    """Make git use the gh login for pushes (a private repo without credentials answers 'Repository not found')."""
    try:
        subprocess.run(["gh", "auth", "setup-git"], capture_output=True, text=True, timeout=30)
    except Exception:
        pass


def _repo_exists(full: str) -> bool:
    try:
        return bool(gh.repo_info(full))
    except Exception:
        return False


def _publish(o, assume_yes: bool) -> str:
    try:
        return J(pub.publish(o, CTX.llm, assume_yes=assume_yes))
    except (pub.PublishError, gh.GhError, gitops.GitError) as e:
        if not NOT_FOUND.search(str(e)):
            raise
        first = e
    # Push said "Repository not found": fix git's login, check where the repo really is, and try again (GitHub can also need a
    # few seconds before a brand-new repo accepts the first push). The user already confirmed once, so no second question.
    _setup_git_auth()
    try:
        owner = o.owner or gh.whoami()
    except Exception:
        owner = o.owner or ""
    full = f"{owner}/{o.name}" if owner else o.name
    exists = _repo_exists(full)
    last = first
    for delay in (2, 6):
        time.sleep(delay)
        o2 = copy.copy(o)
        o2.use_existing = exists or _repo_exists(full)
        try:
            return J(pub.publish(o2, CTX.llm, assume_yes=True))
        except (pub.PublishError, gh.GhError, gitops.GitError) as e:
            if not NOT_FOUND.search(str(e)):
                raise
            last = e
    raise pub.PublishError(
        f"{last}\nChecked: '{full}' {'exists' if exists else 'does NOT exist'} on GitHub; ran `gh auth setup-git`. "
        "Run `gh auth status` (and `gh auth refresh -s repo` if the 'repo' permission is missing), make sure owner and name are "
        "right, then try again. Tell the user this exact error; do not retry with a different owner or name.")


@tool("publish_folder",
      "path, name, description='', visibility=private|public, license=mit|apache-2.0|gpl-3.0|bsd-3-clause|mpl-2.0|unlicense|none..., "
      "gitignore=true|false, readme=true|false, topics='' (the repo's tags, comma separated), commit_style='' (default: plain messages, no feat:/docs: prefixes; or gitmoji, lowercase, or any text), "
      "commit_mode=files|folders|single (default files = ONE COMMIT PER FILE; use folders or single only if the user asks), commit_template='' (your own message with %filename% %name% %Name% %ext% %folder% %format% %status% %countcommit%), "
      "commit_format='' (what %format% becomes), tag='' (release tag), owner='', use_existing=false, dry_run=false, manual_commits=false",
      "Turn a local folder into a GitHub repo: git init, .gitignore/LICENSE/README (optional), commits with generated messages, create repo with gh, push. "
      "dry_run=true only previews the planned commits. The app asks the user to confirm before anything is created. "
      "Leave commit_template empty to write the messages yourself: specific, no 'initialize repository' or 'meta files'. "
      "Give name as a plain repo name (no owner/, no spaces) and leave owner empty unless the user named one. "
      "manual_commits=true when the user wants to type every file's commit message themselves (the app asks them file by file in the terminal).")
def publish_folder(path="", name="", description="", visibility=None, license=None, gitignore=False, readme=False,
                   commit_style="", commit_mode="files", owner="", use_existing=False, dry_run=False,
                   commit_template="", commit_format="", tag="", manual_commits=False, topics="", **_):
    cfg = CTX.cfg
    name_owner, repo_name = _clean_name(name or Path(path).name, path)
    no_ai = not (CTX.llm is not None and getattr(CTX.llm, "available", False))
    if no_ai and not b(use_existing) and not b(dry_run) and not cfg.get("auto_confirm") and sys.stdin.isatty() \
            and not description and visibility is None and license is None and not topics:
        # no AI in this chat: ask description, visibility, tags, license, .gitignore and README one by one
        from . import cli
        rs = cli.ask_repo_settings(cfg)
        description, visibility, license, topics = rs["description"], rs["visibility"], rs["license"], rs["topics"]
        gitignore, readme = rs["gitignore"], rs["readme"]
    if b(manual_commits):
        from . import commit as _cm
        commit_style, commit_template = _cm.MANUAL, ""
    elif no_ai and not b(dry_run) and not commit_template and not commit_style and not cfg.get("commit_template") \
            and not cfg.get("auto_confirm") and sys.stdin.isatty():
        # no AI to write the messages: ask how the commits should read (type / own format) instead of silently using the default
        from . import cli
        commit_template, commit_format, commit_style = cli.ask_commit_format(cfg, CTX.llm, save=True)
    o = pub.PublishOptions(
        path=path, name=repo_name, description=description or "",
        visibility=visibility or cfg.get("default_visibility", "private"),
        license=license if license is not None else "none",
        gitignore=b(gitignore, False), readme=b(readme, False), style=commit_style or "", mode=commit_mode or "files",
        owner=_clean_owner(owner) or _clean_owner(name_owner), use_existing=b(use_existing),
        template=commit_template or cfg.get("commit_template", ""), fmt=commit_format or cfg.get("commit_format", ""),
        tag=tag or "", topics=pub.clean_topics(topics), read_content=b(cfg.get("commit_read_content"), True))
    try:
        if b(dry_run):
            return J(pub.preview(o, CTX.llm))
        return _publish(o, assume_yes=bool(cfg.get("auto_confirm")))
    except (pub.PublishError, gh.GhError, gitops.GitError) as e:
        return f"ERROR: {e}"


@tool("preview_commits", "path, commit_style='', commit_mode=folders|single|files",
      "Preview the commits (grouping + messages) GitPilot would create for a folder. Changes nothing.")
def preview_commits(path="", commit_style="", commit_mode="files", **_):
    try:
        o = pub.PublishOptions(path=path, name=Path(path).name or "x", style=commit_style, mode=commit_mode,
                               template=CTX.cfg.get("commit_template", ""), fmt=CTX.cfg.get("commit_format", ""),
                               read_content=b(CTX.cfg.get("commit_read_content"), True))
        return J(pub.preview(o, CTX.llm))
    except pub.PublishError as e:
        return f"ERROR: {e}"


# ---------- repos ----------
@tool("list_repos", "owner='' (default: me), limit=30", "List GitHub repos with stars/forks/visibility.")
def list_repos(owner="", limit=30, **_):
    rows = gh.list_repos(owner or None, int(limit))
    return J([{"repo": r["nameWithOwner"], "private": r["isPrivate"], "stars": r["stargazerCount"], "forks": r["forkCount"],
               "lang": (r.get("primaryLanguage") or {}).get("name"), "updated": r["updatedAt"][:10],
               "description": r.get("description")} for r in rows])


@tool("repo_info", "repo", "Details of one repo (description, topics, license, branch, stars...).")
def repo_info(repo="", **_):
    return J(gh.repo_info(R(repo)))


@tool("repo_stats", "repo", "Stars, forks, watchers, issues, views and clones (last 14 days AND tracked total) for one repo.")
def repo_stats(repo="", **_):
    return J(stats.refresh(R(repo)))


@tool("total_stats", "owner='', limit=100, include_forks=false",
      "Totals across ALL my repos: stars, forks, views, clones (views total = tracked by GitPilot over time; GitHub only keeps 14 days).")
def total_stats(owner="", limit=100, include_forks=False, **_):
    with ui.thinking("Collecting stats…") as _s:
        d = stats.totals(owner or None, int(limit), b(include_forks))
    return J({"totals": d["totals"], "top_repos": d["repos"][:15]})


@tool("repo_tree", "repo, limit=200", "List files in a GitHub repo.")
def repo_tree(repo="", limit=200, **_):
    t = [x for x in gh.repo_tree(R(repo)) if x["type"] == "blob"]
    return J({"files": [x["path"] for x in t[: int(limit)]], "total_files": len(t)})


@tool("read_repo_file", "repo, path, ref=''", "Read one file from a GitHub repo.")
def read_repo_file(repo="", path="", ref="", **_):
    if pub.is_sensitive(path):
        return "ERROR: refusing to read a secret-looking file"
    return gh.read_remote_file(R(repo), path, ref)[:12000]


# ---------- local code ----------
@tool("list_local", "path, depth=2, limit=200", "List files in a local folder (skips node_modules, .git, venvs).")
def list_local(path="", depth=2, limit=200, **_):
    base, out = Path(path).expanduser(), []
    if not base.is_dir():
        return "ERROR: not a folder"
    for root, dirs, files in os.walk(base):
        d = len(Path(root).relative_to(base).parts)
        dirs[:] = [x for x in dirs if x not in pub.SKIP_DIRS] if d < int(depth) else []
        for f in files:
            rel = (Path(root) / f).relative_to(base).as_posix()
            out.append(rel + (" [secret-looking, hidden]" if pub.is_sensitive(rel) else ""))
            if len(out) >= int(limit):
                return J({"files": out, "truncated": True})
    return J({"files": out})


@tool("read_local", "path, start=1, end=0 (0 = to the end)", "Read a local source file (max ~12k chars).")
def read_local(path="", start=1, end=0, **_):
    p = Path(path).expanduser()
    if pub.is_sensitive(p.name):
        return "ERROR: refusing to read a secret-looking file"
    if not p.is_file():
        return "ERROR: file not found"
    lines = p.read_text("utf-8", errors="replace").splitlines()
    s, e = max(1, int(start)), int(end) or len(lines)
    body = "\n".join(f"{i}: {l}" for i, l in enumerate(lines[s - 1:e], s))
    return body[:12000] + ("\n...[truncated]" if len(body) > 12000 else "")


@tool("local_overview", "path", "Summarize a local project: languages, line counts, biggest files, TODO count, detected stack.")
def local_overview(path="", **_):
    base = Path(path).expanduser()
    if not base.is_dir():
        return "ERROR: not a folder"
    langs, big, todos, nfiles = Counter(), [], 0, 0
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in pub.SKIP_DIRS]
        for f in files:
            p = Path(root) / f
            if pub.is_sensitive(f) or p.stat().st_size > 1_000_000:
                continue
            nfiles += 1
            ext = p.suffix.lower() or f
            try:
                txt = p.read_text("utf-8")
            except Exception:
                continue
            n = txt.count("\n") + 1
            langs[ext] += n
            big.append((n, p.relative_to(base).as_posix()))
            todos += txt.count("TODO") + txt.count("FIXME")
    return J({"files": nfiles, "lines_by_extension": dict(langs.most_common(12)), "biggest_files": sorted(big, reverse=True)[:8],
              "todo_fixme": todos, "stack": templates.detect_stack(base), "is_git_repo": gitops.is_repo(base)})


# ---------- issues / PRs ----------
@tool("list_issues", "repo, state=open|closed|all, limit=20", "List issues.")
def list_issues(repo="", state="open", limit=20, **_):
    return J([{"n": i["number"], "title": i["title"], "state": i["state"], "by": (i.get("author") or {}).get("login"),
               "labels": [x["name"] for x in i.get("labels", [])], "created": i["createdAt"][:10]}
              for i in gh.issues(R(repo), state, int(limit))])


@tool("view_issue", "repo, number", "Read one issue with its comments.")
def view_issue(repo="", number=0, **_):
    d = gh.issue_view(R(repo), number)
    d["comments"] = [{"by": (c.get("author") or {}).get("login"), "body": c.get("body", "")[:800]} for c in d.get("comments", [])[:15]]
    d["body"] = (d.get("body") or "")[:3000]
    return J(d)


@tool("create_issue", "repo, title, body='', labels=[]", "Open a new issue.")
def create_issue(repo="", title="", body="", labels=None, **_):
    return gh.issue_create(R(repo), title, body, lst(labels))


@tool("comment_issue", "repo, number, body", "Comment on an issue or PR.")
def comment_issue(repo="", number=0, body="", **_):
    return gh.issue_comment(R(repo), number, body)


@tool("close_issue", "repo, number, comment='', reason=completed|not planned", "Close an issue.")
def close_issue(repo="", number=0, comment="", reason="completed", **_):
    return gh.issue_close(R(repo), number, comment, reason)


@tool("reopen_issue", "repo, number", "Reopen an issue.")
def reopen_issue(repo="", number=0, **_):
    return gh.issue_reopen(R(repo), number)


@tool("label_issue", "repo, number, add=[], remove=[]", "Add/remove labels on an issue.")
def label_issue(repo="", number=0, add=None, remove=None, **_):
    return gh.issue_labels(R(repo), number, lst(add), lst(remove))


@tool("list_prs", "repo, state=open|closed|merged|all, limit=20", "List pull requests.")
def list_prs(repo="", state="open", limit=20, **_):
    return J([{"n": p["number"], "title": p["title"], "state": p["state"], "draft": p.get("isDraft"),
               "by": (p.get("author") or {}).get("login")} for p in gh.prs(R(repo), state, int(limit))])


# ---------- manage repo ----------
@tool("edit_repo", "repo, description=None, homepage=None, visibility=None, add_topics=[], remove_topics=[]",
      "Edit repo settings. Changing visibility asks the user to confirm.",
      danger=lambda a: f"Change visibility of {a.get('repo')} to {a.get('visibility')}" if a.get("visibility") else None)
def edit_repo(repo="", description=None, homepage=None, visibility=None, add_topics=None, remove_topics=None, **_):
    return gh.edit_repo(R(repo), description, homepage, visibility, lst(add_topics), lst(remove_topics))


@tool("rename_repo", "repo, new_name", "Rename a repo.", danger=lambda a: f"Rename {a.get('repo')} to {a.get('new_name')}")
def rename_repo(repo="", new_name="", **_):
    return gh.rename_repo(R(repo), new_name)


@tool("archive_repo", "repo", "Archive a repo (read-only).", danger=lambda a: f"ARCHIVE {a.get('repo')}")
def archive_repo(repo="", **_):
    return gh.archive_repo(R(repo))


@tool("delete_repo", "repo", "PERMANENTLY delete a repo. The user must type the repo name to confirm.",
      danger=lambda a: f"PERMANENTLY DELETE {a.get('repo')}")
def delete_repo(repo="", **_):
    full = R(repo)
    typed = ui.ask(f"Type the repo name '{full.split('/')[-1]}' to confirm deletion")
    if typed.strip() != full.split("/")[-1]:
        return "Cancelled: name did not match."
    try:
        return gh.delete_repo(full)
    except gh.GhError as e:
        if "delete_repo" not in str(e):
            raise
    # GitHub needs one extra permission for deleting; ask once, in the browser, then try again
    if not ui.confirm("GitHub needs the 'delete_repo' permission once. Open the browser to allow it?", default=True):
        return "Cancelled: delete_repo permission not granted."
    if not gh.refresh_scope("delete_repo"):
        return "ERROR: could not get the delete_repo permission. Run `gh auth refresh -h github.com -s delete_repo` yourself."
    return gh.delete_repo(full)


# ---------- commits / tags / releases ----------
@tool("list_commits", "repo, limit=20", "Recent commits of a GitHub repo (sha, message, author, date).")
def list_commits(repo="", limit=20, **_):
    return J(gh.commits(R(repo), int(limit)))


@tool("list_tags", "repo, limit=30", "Tags of a GitHub repo.")
def list_tags(repo="", limit=30, **_):
    return J(gh.tags_list(R(repo), int(limit)))


@tool("list_releases", "repo, limit=20", "Releases of a GitHub repo.")
def list_releases(repo="", limit=20, **_):
    return J(gh.releases(R(repo), int(limit)))


@tool("create_release", "repo, tag, title='', notes='' (empty = auto notes), prerelease=false, draft=false",
      "Create a release (this also creates the tag on the latest commit when it does not exist). Use it to add a tag to a repo.",
      danger=lambda a: f"Create release/tag {a.get('tag')} on {a.get('repo')}")
def create_release(repo="", tag="", title="", notes="", prerelease=False, draft=False, **_):
    if not str(tag).strip():
        return "ERROR: tag is required, e.g. v1.0.0"
    return gh.release_create(R(repo), str(tag).strip(), title, notes, b(prerelease), b(draft))


@tool("delete_release", "repo, tag", "Delete a release and its tag.",
      danger=lambda a: f"DELETE release and tag {a.get('tag')} of {a.get('repo')}")
def delete_release(repo="", tag="", **_):
    return gh.release_delete(R(repo), str(tag))


@tool("list_branches", "repo", "Branch names of a GitHub repo.")
def list_branches(repo="", **_):
    return J(gh.branches(R(repo)))


@tool("delete_repo_file", "repo, path, message=''", "Delete ONE file from a GitHub repo (makes a commit).",
      danger=lambda a: f"DELETE file {a.get('path')} from {a.get('repo')}")
def delete_repo_file(repo="", path="", message="", **_):
    if not path:
        return "ERROR: path is required"
    return gh.delete_file_remote(R(repo), path, message or f"chore: remove {Path(path).name}")


# ---------- memory ----------
@tool("memory_list", "", "List your memory files.")
def memory_list(**_):
    return J(memory.list_memories())


@tool("memory_read", "name", "Read one memory file.")
def memory_read(name="", **_):
    return memory.read(name)


@tool("memory_write", "name, content, description='', append=false",
      "Save durable knowledge as a .md memory file (user preferences, repo notes, decisions). Never store secrets.")
def memory_write(name="", content="", description="", append=False, **_):
    return memory.write(name, content, description, b(append))


# ---------- wrong tool names ----------
# names models often invent -> the real tool. Used so a near-miss still works instead of failing.
ALIASES = {
    "create_repo": "publish_folder", "create_repository": "publish_folder", "new_repo": "publish_folder", "publish": "publish_folder",
    "publish_repo": "publish_folder", "publish_project": "publish_folder", "upload_folder": "publish_folder", "push_folder": "publish_folder",
    "git_push": "publish_folder", "push": "publish_folder", "upload": "publish_folder", "init_repo": "publish_folder",
    "git_commit": "publish_folder", "commit": "publish_folder", "commit_and_push": "publish_folder",
    "preview": "preview_commits", "dry_run": "preview_commits", "plan_commits": "preview_commits",
    "get_repos": "list_repos", "my_repos": "list_repos", "repos": "list_repos", "list_repositories": "list_repos",
    "get_repo": "repo_info", "repo_details": "repo_info", "repository_info": "repo_info", "get_repo_info": "repo_info",
    "get_stats": "total_stats", "my_stats": "total_stats", "stats": "total_stats", "all_stats": "total_stats",
    "get_repo_stats": "repo_stats", "traffic": "repo_stats", "views": "repo_stats",
    "get_issues": "list_issues", "issues": "list_issues", "open_issue": "create_issue", "new_issue": "create_issue",
    "get_issue": "view_issue", "read_issue": "view_issue", "add_comment": "comment_issue", "reply_issue": "comment_issue",
    "get_prs": "list_prs", "pull_requests": "list_prs", "list_pull_requests": "list_prs",
    "update_repo": "edit_repo", "set_visibility": "edit_repo", "add_topics": "edit_repo", "change_visibility": "edit_repo",
    "remove_repo": "delete_repo", "delete_repository": "delete_repo", "destroy_repo": "delete_repo",
    "create_tag": "create_release", "add_tag": "create_release", "tag": "create_release", "tag_repo": "create_release",
    "release": "create_release", "new_release": "create_release", "get_commits": "list_commits", "commits": "list_commits",
    "git_log": "list_commits", "get_tags": "list_tags", "tags": "list_tags", "get_releases": "list_releases", "releases": "list_releases",
    "delete_file": "delete_repo_file", "remove_file": "delete_repo_file", "get_branches": "list_branches", "branches": "list_branches", "whoami": "check_setup", "auth_status": "check_setup", "login_status": "check_setup", "status": "check_setup",
    "remember": "memory_write", "save_memory": "memory_write", "write_memory": "memory_write", "memory_save": "memory_write",
    "read_memory": "memory_read", "list_memory": "memory_list", "list_memories": "memory_list",
    "list_files": "list_local", "ls": "list_local", "list_directory": "list_local", "list_dir": "list_local",
    "project_overview": "local_overview", "analyze_project": "local_overview", "analyze_folder": "local_overview",
    "read_file": "read_local", "cat": "read_local", "open_file": "read_local", "get_file": "read_local",
    "get_tree": "repo_tree", "list_repo_files": "repo_tree",
}
# argument names models often use -> the real one (applied only when the real one is missing)
ARG_ALIASES = {
    "path": ("folder", "directory", "folder_path", "local_path", "dir", "project_path", "file_path", "filepath"),
    "name": ("repo_name", "repository_name", "repository", "project_name", "title"),
    "repo": ("repository", "repo_name", "full_name", "name"),
    "description": ("desc", "summary"),
    "visibility": ("private",),
    "commit_style": ("style", "commit_message_style"),
    "commit_template": ("template", "commit_format_template", "message_template"),
    "tag": ("tag_name", "version"),
}


def resolve(name: str, args: dict) -> tuple:
    """(real tool name or None, fixed args). Fixes made-up tool names with the alias table, then a close-spelling match."""
    import difflib

    key = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    if name in TOOLS:
        real = name
    elif key in TOOLS:
        real = key
    elif key in ALIASES:
        real = ALIASES[key]
    else:
        close = difflib.get_close_matches(key, list(TOOLS), n=1, cutoff=0.75)
        real = close[0] if close else None
    if isinstance(args, dict) and args.get("repo"):         # the same wish, but for a GitHub repo instead of a local folder
        real = {"list_local": "repo_tree", "read_local": "read_repo_file"}.get(real, real)
    if real is None:
        return None, args
    if isinstance(args, dict):
        args = dict(args)
        for good, others in ARG_ALIASES.items():
            if good in param_names(TOOLS[real].params) and good not in args:
                for o in others:
                    if o in args:
                        v = args.pop(o)
                        if good == "visibility" and isinstance(v, bool):
                            v = "private" if v else "public"
                        args[good] = v
                        break
    return real, args


def names_line(local: bool = False) -> str:
    """'check_setup, list_repos, ...' - every tool name the model may use."""
    return ", ".join(t.name for t in visible(local))


CHEAT_SHEET = (
    "Which tool for what: publish a local folder / create a repo and push -> publish_folder (preview_commits only previews) | "
    "my repos -> list_repos | one repo -> repo_info, repo_stats | totals -> total_stats | files of a GitHub repo -> repo_tree, "
    "read_repo_file | local files -> list_local, read_local, local_overview | issues -> list_issues, view_issue, create_issue, "
    "comment_issue, close_issue, reopen_issue, label_issue | pull requests -> list_prs (read-only) | repo settings -> edit_repo, "
    "rename_repo, archive_repo, delete_repo (permanent) | commits/tags/releases -> list_commits, list_tags, list_releases, create_release (also adds a tag), "
    "delete_release, list_branches, delete_repo_file | memory -> memory_list, memory_read, memory_write | login/setup check -> check_setup."
)
NO_TOOL_FOR = ("There is NO tool to edit or write local files, run shell commands, make a single commit or push, or create/merge "
               "pull requests. If the user asks for one of those, say so in plain words instead of calling a made-up tool.")
