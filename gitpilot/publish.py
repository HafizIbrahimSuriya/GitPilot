"""The publish pipeline: folder -> git repo -> commits (AI messages) -> GitHub repo -> push."""
from __future__ import annotations

import fnmatch
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import commit as commit_mod
from . import gh, gitops, shell, templates, ui

MAX_BYTES = 95 * 1024 * 1024          # GitHub rejects files over 100 MB
NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
SKIP_DIRS = templates.SKIP
SENSITIVE = ["id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
             "*.jks", ".env", ".env.*", "credentials.json", "secrets.json", "secrets.yml", "secrets.yaml",
             ".npmrc", ".pypirc", ".netrc", "*.kdbx"]
SENSITIVE_OK = [".env.example", ".env.sample", ".env.template", "*.pub"]


class PublishError(Exception):
    pass


def clean_topics(raw) -> list:
    """'Python, CLI tool' or a list -> ['python', 'cli-tool'] (GitHub topics: lowercase letters, digits, hyphens; max 50 chars, 20 topics)."""
    items = re.split(r"[,\n]+", raw) if isinstance(raw, str) else list(raw or [])
    out = []
    for t in items:
        t = re.sub(r"[^a-z0-9-]+", "-", str(t).strip().lower()).strip("-")[:50]
        if t and t not in out:
            out.append(t)
    return out[:20]


@dataclass
class PublishOptions:
    path: str
    name: str
    description: str = ""
    visibility: str = "private"
    license: str = "none"
    gitignore: bool = False
    readme: bool = False
    style: str = ""
    mode: str = "files"            # files (one commit per file, the default) | folders | single
    owner: str = ""
    use_existing: bool = False
    use_ai: bool = True
    branch: str = "main"
    template: str = ""             # your own message with %placeholders% (no AI needed)
    body_template: str = ""        # optional description with the same %placeholders%
    fmt: str = ""                  # what %format% becomes (Draft, Fix, Update ...)
    tag: str = ""                  # release tag - tags the last commit and pushes the tag
    read_content: bool = True      # the AI may peek at the first lines of text files (never secret-looking ones)
    only: list = None              # publish just these files (relative paths) instead of everything
    manual: bool = False           # the user types the commit message of every file (file name shown, one by one)
    topics: list = None            # GitHub topics (the repo's tags), not release tags
    set_visibility: bool = False   # existing repo: switch it to `visibility` after the push


def is_sensitive(rel: str) -> bool:
    base = os.path.basename(rel).lower()
    if any(fnmatch.fnmatch(base, p) for p in SENSITIVE_OK):
        return False
    return any(fnmatch.fnmatch(base, p) for p in SENSITIVE)


def scan_folder(path: Path, limit: int = 50000):
    files, sensitive, big = [], [], []
    for root, dirs, fs in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in fs:
            p = Path(root) / f
            rel = p.relative_to(path).as_posix()
            if is_sensitive(rel):
                sensitive.append(rel)
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > MAX_BYTES:
                big.append(rel)
                continue
            files.append(rel)
            if len(files) > limit:
                return files, sensitive, big
    return files, sensitive, big


def find_junk_dirs(path: Path, max_depth: int = 4) -> list:
    """Names of dependency/cache folders (node_modules, venv, ...) that must never be committed."""
    found = set()
    for root, dirs, _ in os.walk(path):
        depth = len(Path(root).relative_to(path).parts)
        for d in list(dirs):
            if d in SKIP_DIRS:
                dirs.remove(d)
                if d != ".git":
                    found.add(d)
        if depth >= max_depth:
            dirs[:] = []
    return sorted(found)


def in_junk_dir(rel: str) -> bool:
    return any(part in SKIP_DIRS for part in rel.split("/")[:-1])


def validate(o: PublishOptions) -> PublishOptions:
    p = Path(o.path).expanduser().resolve()
    if not p.is_dir():
        raise PublishError(f"Folder not found: {o.path}")
    if not NAME_RE.match(o.name or ""):
        raise PublishError("Repo name may only contain letters, numbers, '.', '_' and '-'.")
    o.visibility = (o.visibility or "private").lower()
    if o.visibility not in ("public", "private"):
        raise PublishError("visibility must be 'public' or 'private'")
    try:
        o.license = templates.normalize_license(o.license)
    except ValueError as e:
        raise PublishError(str(e))
    o.mode = o.mode if o.mode in ("single", "folders", "files") else "files"
    if (o.style or "").strip().lower() == commit_mod.MANUAL:
        o.manual, o.style = True, ""
    if o.manual:
        o.mode, o.template, o.body_template, o.use_ai = "files", "", "", False     # you write them, so no AI / saved format
    o.topics = clean_topics(o.topics)
    o.path = str(p)
    return o


def check_prereqs() -> None:
    if not shell.have("git"):
        raise PublishError("git is not installed. Run `python GitPilot.py doctor` for install help.")
    if not gh.installed():
        raise PublishError("GitHub CLI (gh) is not installed. Run `python GitPilot.py doctor` for install help.")
    if not gh.auth_ok():
        raise PublishError("GitHub CLI is not logged in. Run `python GitPilot.py login` (no token needed - it opens your browser).")


def _add_rules(path: Path, rules: list, use_gitignore: bool) -> None:
    """Keep secrets / junk out of the repo. With .gitignore off, rules go to .git/info/exclude (local only)."""
    if not rules:
        return
    target = path / ".gitignore" if use_gitignore else gitops.exclude_file(path)
    existing = target.read_text("utf-8", errors="replace").splitlines() if target.exists() else []
    new = [r for r in rules if r not in existing]
    if new:
        with open(target, "a", encoding="utf-8") as f:
            f.write(("\n" if existing and existing[-1] != "" else "") + "# added by GitPilot\n" + "\n".join(new) + "\n")


def _make_readme(o: PublishOptions, files: list, stacks: list, llm) -> str:
    lic = templates.LICENSES.get(o.license, "")
    if llm is not None and getattr(llm, "available", False) and o.use_ai:
        try:
            names = "\n".join(sorted(files)[:120])
            prompt = (f"Write a clear, honest README.md for a GitHub project.\nName: {o.name}\n"
                      f"Description: {o.description or '(none given)'}\nDetected stack: {', '.join(stacks) or 'unknown'}\n"
                      f"License: {lic or 'none'}\nFile list (you only know names, do not invent features):\n{names}\n\n"
                      "Sections: title, short description, project structure, how to install/run (only if clearly "
                      "implied by the files), license. No badges, no emojis, no marketing fluff. Output only Markdown.")
            return templates.strip_fence(llm.chat([{"role": "user", "content": prompt}], max_tokens=1500)) + "\n"
        except Exception as e:
            ui.warn(f"AI README failed ({str(e)[:60]}); using the built-in template.")
    return templates.readme_fallback(o.name, o.description, files, lic, stacks)


def _only(changes: list, o: PublishOptions) -> list:
    if not o.only:
        return changes
    want = {x.replace("\\", "/").removeprefix("./") for x in o.only}
    return [c for c in changes if c[1] in want]


def _plan_kw(o: PublishOptions, path: Path) -> dict:
    """Extra arguments for commit.plan_commits: the user's template, the %countcommit% start and the content peek."""
    start = gitops.commit_count(path) if gitops.is_repo(path) and gitops.has_commits(path) else 0
    return dict(template=o.template, body_template=o.body_template, fmt=o.fmt, start_count=start,
                root=path if (o.read_content and o.use_ai) else None, project=o.name)


def _manual_groups(changes: list, o: PublishOptions, first: bool, start: int, ask=None) -> list:
    """One commit per file. Every file name is shown and the user types the message (or presses Enter for the suggestion).

    In the message: %filename% %name% %Name% %ext% %folder% %format% %status% %countcommit% work like in your own format.
    Enter = suggestion | - = leave this file out | . = suggestions for all remaining files
    After the first message with a placeholder you may reuse it for all remaining files."""
    Group = commit_mod.Group
    groups = [Group(p, [(s, p)]) for s, p in changes]
    for i, g in enumerate(groups):
        commit_mod.finalize(g)
        commit_mod.heuristic(g, "simple", False)            # a per-file suggestion, never "initial commit" for every file
    if ask is None:
        if not sys.stdin.isatty():
            raise PublishError("Manual commit messages need a terminal (you type one message per file).")
        ask = ui.ask
    ui.section("Manual commits")
    fmt, reuse, accept_rest, out = o.fmt, "", False, []
    total = len(groups)
    for i, g in enumerate(groups):
        suggestion = g.subject
        number = start + len(out) + 1
        if accept_rest:
            out.append(g)
            continue
        if reuse:
            text = reuse
        else:
            st = {"A": "new", "M": "changed", "D": "deleted"}.get(g.files[0][0], "changed")
            text = ask(f"[{i + 1}/{total}] {g.paths[0]} ({st}) - commit message", suggestion).strip()
        if text == "-":
            ui.dim(f"   left out: {g.paths[0]}")
            continue
        if text == ".":
            accept_rest = True
            out.append(g)
            continue
        tokens = {x.lower() for x in commit_mod.template_tokens(text)}
        if "format" in tokens and not fmt:
            fmt = ask("Commit type for %format%", "").strip()
        vals = commit_mod._template_values(g, fmt, number)
        g.subject = re.sub(r"\s+", " ", commit_mod.render_template(text, vals)).strip() or suggestion
        g.body = ""
        out.append(g)
        if not reuse and tokens & commit_mod._KNOWN_TOKENS and i < total - 1 and ask(
                f"Use \"{text}\" for all {total - i - 1} remaining files too? (y/n)", "n").strip().lower().startswith("y"):
            reuse = text
    return out


def _is_not_found(msg: str) -> bool:
    return bool(re.search(r"repository not found|not found|could not read from remote|does not appear to be a git repository",
                          msg or "", re.I))


def _manual_groups_preview(changes: list, first: bool) -> list:
    groups = [commit_mod.Group(p, [(s, p)]) for s, p in changes]
    for i, g in enumerate(groups):
        commit_mod.finalize(g)
        commit_mod.heuristic(g, "simple", False)
        g.subject = "(you type this)"
    return groups


def preview(o: PublishOptions, llm=None) -> dict:
    """Read-only look at what would be committed (approximate when the folder is not a git repo yet)."""
    o = validate(o)
    path = Path(o.path)
    if gitops.is_repo(path):
        changes = gitops.status(path)
        changes = [c for c in changes if not is_sensitive(c[1]) and not in_junk_dir(c[1])]
        _, sensitive, big = scan_folder(path)
    else:
        files, sensitive, big = scan_folder(path)
        changes = [("A", f) for f in files]
    changes = _only(changes, o)
    if o.manual:
        groups = _manual_groups_preview(sorted(changes, key=lambda c: c[1]), not gitops.is_repo(path) or not gitops.has_commits(path))
    else:
        groups = commit_mod.plan_commits(sorted(changes, key=lambda c: c[1]), o.style, o.mode,
                                         llm if o.use_ai else None, not gitops.is_repo(path) or not gitops.has_commits(path),
                                         warn=ui.warn, **_plan_kw(o, path))
    return {"files": len(changes), "excluded_sensitive": sensitive, "excluded_large": big,
            "commits": [{"group": g.label, "files": len(g.files), "subject": g.subject, "body": g.body} for g in groups]}


def publish(o: PublishOptions, llm=None, assume_yes: bool = False) -> dict:
    o = validate(o)
    check_prereqs()
    path = Path(o.path)
    login = gh.whoami()
    owner = o.owner or login
    full = f"{owner}/{o.name}"
    repo_local = gitops.is_repo(path)
    origin = gitops.remote_url(path) if repo_local else ""
    origin_repo = gitops.github_repo(origin)
    origin_ok = bool(origin_repo) and origin_repo.lower() == full.lower()     # origin already points at the target
    remote_exists = gh.repo_exists(full)
    if remote_exists and not (o.use_existing or origin):
        raise PublishError(f"{full} already exists on GitHub. Choose another name, or allow pushing into it (use_existing).")

    files, sensitive, big = scan_folder(path)
    if not files and not (repo_local and gitops.has_commits(path)):
        raise PublishError("The folder has no publishable files.")

    ui.kv("Publish plan", [
        ("Folder", o.path), ("Repo", full + (" (exists on GitHub)" if remote_exists else " (will be created)")),
        ("Visibility", o.visibility), ("License", templates.LICENSES.get(o.license, "none")),
        (".gitignore", "on" if o.gitignore else "off"), ("README", "on" if o.readme else "off"),
        ("Commit style", "manual: you type the message of every file" if o.manual else
         (f"your format: {o.template}" + (f"  (%format% = {o.fmt})" if o.fmt else "")) if o.template
         else (o.style or "plain")),
        ("Commit mode", {"single": "one commit", "folders": "one commit per folder", "files": "one commit per file"}[
            "files" if (o.manual or (o.template and commit_mod.uses_per_file(o.template, o.body_template))) else o.mode]),
        ("Topics", ", ".join(o.topics) if o.topics else "none"),
        ("Release tag", o.tag or "none"),
        ("AI messages", "no (you type them)" if o.manual else "no (your format)" if o.template else
         (("yes (file names" + (" + a peek at text files)" if o.read_content else " only)")) if (llm and llm.available and o.use_ai)
          else "no (built-in style)")),
        ("Files", f"{len(files)} to publish" + (f", {len(sensitive)} secret-looking skipped" if sensitive else "")
         + (f", {len(big)} over 95 MB skipped" if big else "")),
    ])
    if origin and not origin_ok:
        ui.warn(f"This folder's git remote points to {origin_repo or origin}, not {full}. It will be switched to {full}.")
    for s in sensitive[:8]:
        ui.warn(f"Skipping secret-looking file: {s}")
    for b in big[:5]:
        ui.warn(f"Skipping file over 95 MB: {b}")
    if not assume_yes and not ui.confirm("Go ahead?", default=True):
        return {"status": "cancelled"}

    # 1. git repo + identity
    if not repo_local:
        ui.step("Initializing git repository")
        gitops.init(path, o.branch)
    gitops.ensure_identity(path, login, gh.user().get("id", 0))
    gh.setup_git()

    # 2. keep secrets / junk out
    rules = ["/" + s for s in sensitive] + ["/" + b for b in big]
    rules += [d + "/" for d in find_junk_dirs(path)]
    # 3. .gitignore / LICENSE / README (only if missing - never overwrite the user's own files)
    stacks = templates.detect_stack(path)
    if o.gitignore and not (path / ".gitignore").exists():
        text, stacks = templates.build_gitignore(path)
        (path / ".gitignore").write_text(text, "utf-8")
        ui.step(f"Created .gitignore ({', '.join(stacks) or 'general'})")
    _add_rules(path, rules, o.gitignore)
    if o.license and not any((path / n).exists() for n in ("LICENSE", "LICENSE.md", "LICENSE.txt")):
        try:
            (path / "LICENSE").write_text(templates.license_text(o.license, login), "utf-8")
            ui.step(f"Created LICENSE ({templates.LICENSES[o.license]})")
        except Exception as e:
            ui.warn(f"Could not create LICENSE: {str(e)[:80]}")
    if o.readme and not any((path / n).exists() for n in ("README.md", "README", "README.rst", "README.txt")):
        with ui.thinking("Writing README…"):
            (path / "README.md").write_text(_make_readme(o, files, stacks, llm), "utf-8")
        ui.step("Created README.md")

    # 4. commits
    changes = _only([c for c in gitops.status(path) if not is_sensitive(c[1]) and not in_junk_dir(c[1])], o)
    first = not gitops.has_commits(path)
    commits = []
    if changes:
        if o.manual:
            start = gitops.commit_count(path) if gitops.has_commits(path) else 0
            groups = _manual_groups(sorted(changes, key=lambda c: c[1]), o, first, start)
        else:
            with ui.thinking("Writing commit messages…"):
                groups = commit_mod.plan_commits(changes, o.style, o.mode, llm if o.use_ai else None, first, warn=ui.warn,
                                                 **_plan_kw(o, path))
        for g in groups:
            gitops.stage(path, g.paths)
            if not gitops.has_staged(path):
                continue
            g.sha = gitops.commit(path, g.subject, g.body)
            commits.append({"sha": g.sha, "subject": g.subject, "files": len(g.files)})
            ui.ok(f"{g.sha}  {g.subject}")
    elif first:
        raise PublishError("Nothing to commit.")
    else:
        ui.info("Nothing new to commit.")

    # 5. GitHub repo + push. `origin` is always made to point at `full` (a leftover origin from an earlier, failed publish
    # used to win, and the push then went to a repo that does not exist: "Repository not found").
    branch = gitops.current_branch(path) or o.branch
    url = f"https://github.com/{full}.git"
    if not remote_exists:
        ui.step(f"Creating {o.visibility} repo {full}")
        try:
            gh.create_repo(full, str(path), o.visibility, o.description)
        except gh.GhError as e:
            if not re.search(r"already exists|name already|already taken", str(e), re.I):
                raise
            ui.info(f"{full} already exists on GitHub - using it.")
        gh.wait_exists(full)
    if not origin_ok:
        if origin:
            ui.step(f"Switching git remote to {full}")
        gitops.set_remote(path, url)
    ui.step("Pushing…")
    last = ""
    for attempt in range(3):
        try:
            gitops.push(path, branch)
            last = ""
            break
        except gitops.GitError as e:
            last = str(e)
            if attempt < 2 and _is_not_found(last):
                gh.setup_git()                      # git must use the gh login; also gives a new repo a moment
                time.sleep(2 + 3 * attempt)
                continue
            break
    if last:
        raise PublishError(f"Push failed: {last}\nRemote: {url}\nYour commits are safe locally in {path}.")
    if remote_exists and (o.description.strip() or o.set_visibility):
        try:
            gh.edit_repo(full, description=o.description.strip() or None, visibility=o.visibility if o.set_visibility else None)
            ui.ok("Repo settings updated" + (f" (now {o.visibility})" if o.set_visibility else ""))
        except Exception as e:
            ui.warn(f"Published, but the description/visibility change failed: {str(e)[:120]}")
    if o.topics:
        try:
            gh.edit_repo(full, add_topics=o.topics)
            ui.ok("Topics: " + ", ".join(o.topics))
        except Exception as e:
            ui.warn(f"Published, but the topics failed: {str(e)[:120]}")
    tagged = ""
    if o.tag.strip():
        tagged = o.tag.strip()
        try:
            if tagged not in gitops.tags(path):
                gitops.tag(path, tagged, f"Release {tagged}")
            gitops.push_tag(path, tagged)
            ui.ok(f"Tag {tagged} pushed")
        except gitops.GitError as e:
            ui.warn(f"Published, but the tag {tagged} failed: {str(e)[:120]}")
            tagged = ""
    url = f"https://github.com/{full}"
    ui.ok(f"Published → {url}")
    return {"status": "published", "url": url, "repo": full, "branch": branch, "commits": commits,
            "tag": tagged, "topics": o.topics, "skipped_sensitive": sensitive, "skipped_large": big}
