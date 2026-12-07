"""Plain-language shortcuts.

"tell me my popular repo", "my stats", "issues in me/app", "publish C:\\code\\app as app" ... are obvious requests. They are
recognised here and run the right GitHub command DIRECTLY: instant, no waiting for a slow local model, and it works even when the
model is too small to use tools by itself (or when no AI is configured at all). Anything else goes to the AI as usual.

route(text)   -> {"tool", "args", "view", ...} or None          (pure, no side effects)
execute(r)    -> (markdown text, ok)                              (runs it)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import gh, shell, stats

LICENSES = r"mit|apache-2\.0|apache2|apache|gpl-3\.0|gpl3|gpl|agpl-3\.0|lgpl-3\.0|bsd-3-clause|bsd-2-clause|bsd|mpl-2\.0|mpl|unlicense|isc|cc0"
STOP = {"my", "the", "a", "an", "all", "this", "that", "me", "it", "repo", "repos", "repository", "repositories", "github", "stats",
        "issues", "issue", "info", "of", "in", "for", "on"}
SLUG = re.compile(r"(?<![\w./\\:-])([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100})(?![\w/\\])")
WINPATH = re.compile(r"[A-Za-z]:[\\/]")


def _repo(text: str) -> str:
    """'owner/name' or a bare repo name found in the text ('' if none)."""
    if not WINPATH.search(text):
        m = SLUG.search(text)
        if m:
            return m.group(1)
    m = re.search(r"\b(?:repo(?:sitory)?|project)\s+(?:called\s+|named\s+)?[\"']?([A-Za-z0-9._-]+)", text, re.I)
    if m and m.group(1).lower() not in STOP:
        return m.group(1)
    m = re.search(r"\b(?:in|of|for|on|about)\s+(?:the\s+|my\s+)?[\"']?([A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9._-]+)?)[\"']?\s*(?:repo(?:sitory)?)?\s*[?.!]*$", text, re.I)
    if m and m.group(1).lower() not in STOP:
        return m.group(1)
    return ""


def _publish(text: str):
    m = re.match(r"(?is)^\s*(?:please\s+|can you\s+|could you\s+)?(?:publish|upload|push)\s+(?:the\s+)?(?:folder\s+)?(.+?)\s*[.!]?$", text)
    if not m:
        return None
    rest = m.group(1).strip()
    q = re.match(r"[\"']([^\"']+)[\"']", rest)
    path = q.group(1) if q else re.split(r"\s+(?:as|named|called|with|and|private|public|to github)\b|,", rest, maxsplit=1, flags=re.I)[0].strip()
    if not (WINPATH.match(path) or path.startswith(("/", "~", "./", ".\\", "../", "..\\")) or "/" in path or "\\" in path):
        return None                     # no clear folder path: let the AI ask what is meant
    args = {"path": path, "name": Path(path.rstrip("/\\")).name or "project"}
    n = re.search(r"\b(?:as|named|called|name)\s+[\"']?([A-Za-z0-9._-]+)", rest, re.I)
    if n:
        args["name"] = n.group(1)
    if re.search(r"\bpublic\b", rest, re.I):
        args["visibility"] = "public"
    elif re.search(r"\bprivate\b", rest, re.I):
        args["visibility"] = "private"
    lic = re.search(rf"\b(?:licen[sc]e\s+)?({LICENSES})\b(?:\s+licen[sc]e)?", rest, re.I)
    if lic:
        args["license"] = lic.group(1).lower()
    st = re.search(r"\b(gitmoji|lowercase|simple)\b", rest, re.I)
    if st:
        args["commit_style"] = st.group(1).lower()
    return {"tool": "publish_folder", "args": args, "view": "publish"}


def route(text: str):
    t = (text or "").strip()
    if not t or t.startswith("/") or len(t) > 400:
        return None
    low = t.lower()
    p = _publish(t)
    if p:
        return p
    if re.match(r"(?i)^\s*(?:please\s+|can you\s+|could you\s+)?(?:publish|upload|push)\b", t):
        return None                     # "publish my project" without a folder path: the AI asks which folder
    if re.search(r"\b(create|delete|remove|rename|archive|close|reopen|comment|label|edit|change|make|write|fix|add|new)\b", low):
        return None                     # changes need the AI (and the app asks before anything risky)
    has_repo_word = bool(re.search(r"\brepos?\b|\brepositor(?:y|ies)\b|\bprojects?\b", low))
    slug = _repo(t)

    if re.search(r"\b(doctor|check (?:my )?(?:setup|login)|login status|logged in|log in status|who am i|whoami)\b", low):
        return {"tool": "check_setup", "args": {}, "view": "setup"}
    if re.search(r"\bissues?\b", low) and slug:
        return {"tool": "list_issues", "args": {"repo": slug}, "view": "issues"}
    if re.search(r"\b(popular|most starred|most stars|top|best|famous|biggest|trending)\b", low) and has_repo_word and not slug:
        return {"tool": "list_repos", "args": {"limit": 100}, "view": "popular"}
    if re.search(r"\b(stats|statistics|views|clones|traffic|how many (?:stars|forks|views|clones)|total (?:stars|forks))\b", low):
        if slug:
            return {"tool": "repo_stats", "args": {"repo": slug}, "view": "repo_stats"}
        return {"tool": "total_stats", "args": {}, "view": "total_stats"}
    if slug and re.search(r"\b(info|information|details|describe|about|license|topics|branch)\b", low):
        return {"tool": "repo_info", "args": {"repo": slug}, "view": "repo_info"}
    if has_repo_word and not slug and re.search(r"\b(list|show|display|see|get|what|which|all|my|give)\b", low):
        return {"tool": "list_repos", "args": {"limit": 30}, "view": "repos"}
    return None


# ---------------------------------------------------------------------------------------------------------------- output
def _cell(v, n=60) -> str:
    s = str(v if v is not None else "").replace("|", "/").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _table(headers: list, rows: list) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _bullets(d: dict) -> str:
    return "\n".join(f"- **{k}:** {_cell(v, 120)}" for k, v in d.items() if v not in (None, "", []))


def _repo_rows(rows: list) -> list:
    return [(r["nameWithOwner"], r["stargazerCount"], r["forkCount"], "private" if r["isPrivate"] else "public",
             (r.get("primaryLanguage") or {}).get("name", ""), str(r.get("updatedAt", ""))[:10]) for r in rows]


def _need_gh():
    if not gh.installed():
        return "GitHub CLI (gh) is not installed. Windows: winget install GitHub.cli - then run /login."
    if not gh.auth_ok():
        return "GitHub CLI is not logged in. Run /login (it opens your browser, no token needed)."
    return ""


def execute(r: dict):
    """Run a routed request. Returns (markdown, ok). Never raises for expected problems (gh missing, not logged in, no repo)."""
    view, args = r["view"], r["args"]
    try:
        if view == "setup":
            d = {"git": "installed" if shell.have("git") else "NOT installed (https://git-scm.com)",
                 "GitHub CLI (gh)": "installed" if gh.installed() else "NOT installed (https://cli.github.com)"}
            if gh.installed():
                logged = gh.auth_ok()
                d["GitHub login"] = f"logged in as {gh.whoami()}" if logged else "NOT logged in - run /login"
            return _bullets(d), True
        if view == "publish":
            from . import tools
            raw = tools.publish_folder(**args)
            if raw.startswith("ERROR"):
                return raw, False
            d = json.loads(raw) if raw.strip().startswith("{") else {}
            if d.get("status") == "published":
                return (f"Published **{d.get('repo')}** → {d.get('url')}\n\n"
                        + _table(["SHA", "Files", "Message"], [(c["sha"], c["files"], c["subject"]) for c in d.get("commits", [])])), True
            return "Cancelled - nothing was published.", True
        problem = _need_gh()
        if problem:
            return problem, False
        if view in ("repos", "popular"):
            rows = gh.list_repos(None, int(args.get("limit", 30)))
            if not rows:
                return "You have no repositories yet.", True
            if view == "popular":
                rows = sorted(rows, key=lambda x: str(x.get("updatedAt", "")), reverse=True)            # newest first ...
                rows.sort(key=lambda x: (x["stargazerCount"], x["forkCount"]), reverse=True)          # ... then most stars (stable)
                top = rows[:5]
                head = ("Your most popular repos (by stars):" if top[0]["stargazerCount"] else
                        "None of your repos has stars yet - here are the most forked / newest ones:")
                return head + "\n\n" + _table(["Repo", "Stars", "Forks", "Visibility", "Language", "Updated"], _repo_rows(top)), True
            return f"You have {len(rows)} repos:\n\n" + _table(["Repo", "Stars", "Forks", "Visibility", "Language", "Updated"], _repo_rows(rows)), True
        if view == "total_stats":
            d = stats.totals(None, 100, False)
            t = d["totals"]
            body = _bullets({"Repos": t["repos"], "Stars": t["stars"], "Forks": t["forks"], "Views (14 days)": t["views_14d"],
                             "Views (tracked total)": t["views_total"], "Clones (14 days)": t["clones_14d"]})
            rows = [(x["repo"], x["stars"], x["forks"], x["views_14d"], x["views_total"], x["clones_14d"]) for x in d["repos"][:10]]
            return (body + "\n\n" + _table(["Repo", "Stars", "Forks", "Views 14d", "Views total", "Clones 14d"], rows)
                    + "\n\nGitHub only keeps 14 days of traffic; GitPilot saves every refresh, so the total grows over time."), True
        if view == "repo_stats":
            x = stats.refresh(gh.resolve(args["repo"]))
            return _bullets({"Repo": x["repo"], "Stars": x["stars"], "Forks": x["forks"], "Watchers": x["watchers"],
                             "Open issues": x["open_issues"], "Views (14 days)": x["views_14d"], "Views (tracked total)": x["views_total"],
                             "Clones (14 days)": x["clones_14d"], "Traffic data": x["traffic"]}), True
        if view == "issues":
            full = gh.resolve(args["repo"])
            rows = gh.issues(full, "open", 30)
            if not rows:
                return f"No open issues in {full}.", True
            return f"{len(rows)} open issues in {full}:\n\n" + _table(
                ["#", "Title", "By", "Labels"], [(i["number"], i["title"], (i.get("author") or {}).get("login", ""),
                                                  ", ".join(x["name"] for x in i.get("labels", []))) for i in rows]), True
        if view == "repo_info":
            return _bullets(gh.repo_info(gh.resolve(args["repo"]))), True
    except (gh.GhError, KeyError, ValueError) as e:
        return f"{type(e).__name__}: {e}" if not isinstance(e, gh.GhError) else str(e), False
    return "Nothing to do.", False
