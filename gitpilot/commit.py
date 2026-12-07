"""Commit planning: group changed files, then write a message for each group.

Three ways to get a message:
  1. a custom TEMPLATE the user wrote (no AI needed):  "%filename% to %format% File"  ->  "example.txt to Draft File"
  2. an AI (follows any style the user describes). It sees the file names, the change status and - unless switched off with
     "commit_read_content": false in config.json - the first few lines of each text file, so the message can say what the change
     really is. Secret-looking files are never read.
  3. the built-in styles (plain = the default, e.g. "Add example.txt"; also gitmoji, lowercase, and Conventional Commits only when asked for)
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

META = {".gitignore", "license", "license.md", "license.txt", "readme", "readme.md", "readme.rst", "readme.txt"}
BUILD = {"setup.py", "pyproject.toml", "package.json", "package-lock.json", "requirements.txt", "cargo.toml",
         "cargo.lock", "go.mod", "go.sum", "pom.xml", "build.gradle", "makefile", "cmakelists.txt", "dockerfile",
         "docker-compose.yml", "yarn.lock", "pnpm-lock.yaml", "manifest.in", ".dockerignore", ".editorconfig",
         "tsconfig.json", "install.sh", "install.bat"}
EMOJI = {"feat": "✨", "fix": "🐛", "docs": "📝", "test": "✅", "build": "📦", "ci": "👷", "chore": "🔧",
         "style": "💄", "refactor": "♻️", "init": "🎉"}
KNOWN_STYLES = {"conventional", "gitmoji", "simple", "lowercase"}
MANUAL = "@manual"        # style marker: the user types the message of every file himself (see publish._manual_groups)
STYLE_ALIASES = {"": "simple", "default": "simple", "plain": "simple", "cc": "conventional", "conventional commits": "conventional",
                 "emoji": "gitmoji"}


@dataclass
class Group:
    label: str
    files: list                      # [(status, path)]
    kind: str = "chore"
    verb: str = "update"
    scope: str = ""
    subject: str = ""
    body: str = ""
    sha: str = ""
    paths: list = field(default_factory=list)

    def __post_init__(self):
        self.paths = [p for _, p in self.files]


def norm_style(s: str) -> str:
    k = (s or "").strip().lower()
    k = STYLE_ALIASES.get(k, k)
    return k if k in KNOWN_STYLES else "custom"


def classify(path: str) -> str:
    low, base = path.lower(), os.path.basename(path).lower()
    parts = low.split("/")
    if base in META:
        return "docs" if "readme" in base else "chore"
    if low.startswith(".github/") or base in {".gitlab-ci.yml", "jenkinsfile"}:
        return "ci"
    if any(p in {"tests", "test", "__tests__", "spec"} for p in parts[:-1]) or base.startswith("test_") \
            or re.search(r"(\.test\.|\.spec\.|_test\.)", base):
        return "test"
    if base in BUILD:
        return "build"
    if os.path.splitext(base)[1] in {".md", ".rst", ".txt", ".adoc"} or parts[0] in {"docs", "doc"}:
        return "docs"
    if os.path.splitext(base)[1] in {".css", ".scss", ".less"}:
        return "style"
    return "feat"


def group_changes(changes: list, mode: str = "files", max_groups: int = 14) -> list:
    if not changes:
        return []
    if mode == "files" and len(changes) > MAX_PER_FILE:
        mode = "folders"
    if mode == "single":
        return [Group("all files", changes)]
    if mode == "files":
        return [Group(p, [(s, p)]) for s, p in changes]
    meta, root, dirs = [], [], {}
    for s, p in changes:
        if os.path.basename(p).lower() in META:
            meta.append((s, p))
        elif "/" not in p:
            root.append((s, p))
        else:
            dirs.setdefault(p.split("/")[0], []).append((s, p))
    groups = []
    if meta:
        groups.append(Group("meta", meta))
    if root:
        groups.append(Group("root files", root))
    names = sorted(dirs)
    if len(groups) + len(names) > max_groups:           # merge the smallest folders into one commit
        keep = sorted(names, key=lambda n: -len(dirs[n]))[: max(1, max_groups - len(groups) - 1)]
        rest = [x for n in names if n not in keep for x in dirs[n]]
        names = sorted(keep)
        dirs = {n: dirs[n] for n in names}
        if rest:
            dirs["other folders"] = rest
            names.append("other folders")
    groups += [Group(n + "/" if n != "other folders" else n, dirs[n]) for n in names]
    return groups


def finalize(g: Group) -> None:
    kinds = Counter(classify(p) for p in g.paths)
    top, top_n = kinds.most_common(1)[0]
    g.kind = top if top_n * 2 > len(g.paths) else "chore"       # a mixed group is "chore", not whatever type won a tie
    stats = {s for s, _ in g.files}
    g.verb = "add" if stats == {"A"} else "remove" if stats == {"D"} else "update"
    if g.kind == "feat" and g.verb == "update":
        g.kind = "chore"
    g.scope = g.label.rstrip("/").lower().lstrip(".").replace(" ", "-") if g.label.endswith("/") else ""
    if g.scope in {g.kind, g.kind + "s", "github"} or (g.kind == "docs" and g.scope == "doc"):
        g.scope = ""                                   # "docs(docs):" / "ci(github):" add no information


# ---------------------------------------------------------------------------------------------------------- templates
# The user writes the commit message once, with placeholders; GitPilot fills them in for every file (no AI needed).
PLACEHOLDERS = [
    ("%filename%", "file name with extension", "example.txt"),
    ("%name%", "file name without extension", "example"),
    ("%Name%", "name, tidy and capitalised", "Example"),
    ("%ext%", "extension without the dot", "txt"),
    ("%folder%", "folder of the file ('root' when it is in the top folder)", "src"),
    ("%format%", "the commit type you typed (Draft, Fix, Update ...)", "Draft"),
    ("%status%", "Add / Update / Remove", "Add"),
    ("%countcommit%", "commit number, counts up with every commit", "12"),
]
_KNOWN_TOKENS = {"filename", "name", "ext", "folder", "format", "status", "countcommit"}
_PER_FILE_TOKENS = {"filename", "name", "ext", "folder"}
_TOKEN = re.compile(r"%([A-Za-z_]+)%")
MAX_PER_FILE = 300                 # up to this many changed files every file gets its own commit (more: grouped by folder)
MAX_TEMPLATE_FILES = 500           # one commit per file is fine up to this many files


def template_tokens(tpl: str) -> set:
    return {m.group(1) for m in _TOKEN.finditer(tpl or "")}


def unknown_tokens(*templates: str) -> list:
    """Placeholders that GitPilot does not know (a typo like %filenam%), so the user can be told."""
    bad = set()
    for t in templates:
        bad |= {x for x in template_tokens(t) if x.lower() not in _KNOWN_TOKENS}
    return sorted("%" + x + "%" for x in bad)


def uses_per_file(*templates: str) -> bool:
    """True when a template names the file, so it needs one commit per file."""
    return any(x.lower() in _PER_FILE_TOKENS for t in templates for x in template_tokens(t))


def pretty_name(filename: str) -> str:
    """'example_file-v2.txt' -> 'Example File V2' (no extension, words split on _ - . and spaces, each capitalised)."""
    stem = os.path.splitext(os.path.basename(filename))[0] or filename
    words = [w for w in re.split(r"[_\-.\s]+", stem) if w]
    return " ".join(w[:1].upper() + w[1:] for w in words) or stem


def _template_values(g: "Group", fmt: str, number: int) -> dict:
    if len(g.paths) == 1:
        base = os.path.basename(g.paths[0])
        folder = os.path.dirname(g.paths[0]).split("/")[-1] or "root"
        stem, ext = os.path.splitext(base)
        filename, name, nice, ext = base, stem or base, pretty_name(base), ext.lstrip(".")
    else:                                                  # a group of files (folder / single-commit mode)
        label = g.label.rstrip("/")
        count = f"{len(g.paths)} files"
        filename, name, nice, ext, folder = (count, label if g.label.endswith("/") else count,
                                             pretty_name(label) if g.label.endswith("/") else count, "", label or "root")
    return {"filename": filename, "name": name, "Name": nice, "ext": ext, "folder": folder,
            "format": fmt or g.kind.capitalize(), "status": g.verb.capitalize(), "countcommit": str(number)}


def render_template(tpl: str, values: dict) -> str:
    def sub(m):
        k = m.group(1)
        if k in values:
            return values[k]
        return values.get(k.lower(), m.group(0))           # %FILENAME% works too; unknown ones stay as typed
    return _TOKEN.sub(sub, tpl or "")


def apply_template(groups: list, tpl: str, body_tpl: str = "", fmt: str = "", start: int = 0) -> None:
    """Write the user's template into every group. %countcommit% = start + 1, start + 2 ... in commit order."""
    for i, g in enumerate(groups):
        vals = _template_values(g, fmt, start + i + 1)
        subject = re.sub(r"\s+", " ", render_template(tpl, vals)).strip()
        if subject:
            g.subject = subject
        g.body = render_template(body_tpl, vals).strip() if body_tpl else ""


def _names(paths, limit):
    base = [os.path.basename(p) for p in paths]
    if limit == 0:
        return f"{len(base)} files"
    s = ", ".join(base[:limit])
    return s + (f" and {len(base) - limit} more" if len(base) > limit else "")


# what a group of files "is", by extension (singular, plural) - used instead of listing file names
_LABELS = [
    ({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp"}, ("image", "images")),
    ({".py"}, ("Python module", "Python modules")),
    ({".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx"}, ("script", "scripts")),
    ({".rs", ".go", ".java", ".c", ".cpp", ".h", ".cs", ".kt", ".swift", ".rb", ".php"}, ("source file", "source files")),
    ({".md", ".rst", ".txt", ".adoc"}, ("doc", "docs")),
    ({".json", ".yml", ".yaml", ".toml", ".ini", ".cfg"}, ("config file", "config files")),
    ({".html", ".htm"}, ("page", "pages")),
    ({".css", ".scss", ".less"}, ("stylesheet", "stylesheets")),
    ({".bat", ".sh", ".ps1", ".cmd"}, ("launcher script", "launcher scripts")),
    ({".mp3", ".wav", ".ogg", ".mp4", ".webm", ".mov"}, ("media file", "media files")),
]


def _label(path: str) -> tuple:
    ext = os.path.splitext(path)[1].lower()
    for exts, names in _LABELS:
        if ext in exts:
            return names
    return ("file", "files")


def _count(n: int, names: tuple) -> str:
    return f"{n} {names[0] if n == 1 else names[1]}"


def _phrase(g: "Group") -> str:
    """'13 images', '22 Python modules', '2 docs, 2 scripts and 2 config files' - what the group contains, not its file names."""
    if g.kind == "test":
        return _count(len(g.paths), ("test file", "test files"))
    counts = Counter(_label(p) for p in g.paths)
    parts = [_count(n, names) for names, n in counts.most_common(3)]
    rest = len(g.paths) - sum(n for _, n in counts.most_common(3))
    if rest > 0:
        parts.append(_count(rest, ("other file", "other files")))
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


WEIRD_SUBJECT = re.compile(r"\band \d+ more\b|(?:\w[\w-]*\.\w{1,5}\s*,\s*){2,}", re.I)
# empty phrases an AI likes to write: "initialize repository with meta files", "update files", "various changes" ...
GENERIC_SUBJECT = re.compile(
    r"\binitiali[sz]e (?:the )?repo(?:sitory)?\b|\bmeta files?\b|\b(?:update|add|change|modify|upload) (?:some |the |all |multiple |several )?"
    r"(?:files?|changes?|stuff|things)\s*$|\bvarious (?:changes|files|updates)\b|\bmisc(?:ellaneous)?\b|\bminor (?:changes|updates)\b", re.I)


def weird(subject: str) -> bool:
    """A subject that lists file names ('add a.py, b.py and 12 more') or says nothing ('update files') is not a real message."""
    s = subject or ""
    return bool(WEIRD_SUBJECT.search(s) or GENERIC_SUBJECT.search(s))


# ---------------------------------------------------------------------------------------- what the AI gets to see
_SIGNATURE = re.compile(r"^\s*(?:def |class |async def |function |export |public |private |fn |func |#{1,3} |const \w+ ?= ?|<h[1-3]|@tool)")
_SECRETISH = re.compile(r"(?i)(api[_-]?key|secret|token|passw(?:or)?d|authorization|bearer|private[_-]?key)\s*[:=]|[A-Za-z0-9_\-+/]{36,}")


def peek(root, status: str, rel: str, limit: int = 360) -> str:
    """A few lines from the top of a text file (plus its def/class/heading lines), so the AI can say what a change really is.
    Returns '' for deleted, binary, big or unreadable files. Lines that look like keys or tokens are dropped."""
    if status == "D" or root is None:
        return ""
    p = Path(root) / rel
    try:
        if not p.is_file() or p.stat().st_size > 300_000:
            return ""
        raw = p.read_bytes()[:6000]
    except OSError:
        return ""
    if b"\0" in raw:
        return ""
    lines = [ln.strip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip() and not _SECRETISH.search(ln)]
    chosen = lines[:3] + [ln for ln in lines[3:] if _SIGNATURE.match(ln)][:6]
    out = " | ".join(ln[:70] for ln in chosen)
    return out[:limit]


def heuristic(g: Group, style: str, first: bool) -> None:
    kind, verb = g.kind, g.verb
    if first and len(g.paths) > 2:                  # a 1-2 file first commit is better described by its files
        g.subject = {"gitmoji": f"{EMOJI['init']} Initial commit", "simple": "Initial commit",
                     "lowercase": "initial commit"}.get(style, "chore: initial commit")
    else:
        # 1-2 files (or the meta files): the names are short and useful. More than that: say WHAT is in the group, never "a, b, c and 19 more".
        few = len(g.paths) <= 2 or (g.label == "meta" and len(g.paths) <= 4)
        what = ", ".join(os.path.basename(p) for p in g.paths).replace(", ", " and ", 1) if len(g.paths) == 2 else \
            ", ".join(os.path.basename(p) for p in g.paths) if few else _phrase(g)
        where = f" in {g.label.rstrip('/')}" if (not few and g.label.endswith("/") and style != "conventional") else ""
        for scoped in (True, False):
            if style == "gitmoji":
                subj = f"{EMOJI.get(kind, '🔧')} {verb.capitalize()} {what}{where}"
            elif style == "simple":
                subj = f"{verb.capitalize()} {what}{where}"
            elif style == "lowercase":
                subj = f"{verb} {what}{where}"
            else:
                subj = f"{kind}{'(' + g.scope + ')' if g.scope and scoped else ''}: {verb} {what}"
            if len(subj) <= 72:
                break
        g.subject = subj[:72].rstrip()
    if style in ("conventional", "gitmoji", "custom") and len(g.paths) > 3:
        g.body = "\n".join(f"- {p}" for p in g.paths[:20]) + (f"\n- ...and {len(g.paths) - 20} more" if len(g.paths) > 20 else "")


CC_TYPES = {"feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci", "chore", "revert"}
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]")
AI_MENTION = re.compile(r"\bas an ai\b|\bai[- ]generated\b|\bgenerated (?:by|with) (?:an? )?(?:ai|claude|chatgpt)\b|co-authored-by", re.I)
CC_RE = re.compile(r"^([A-Za-z]+)(\([^)]*\))?(!)?\s*:\s*(.+)$")


def _shorten(s: str, limit: int = 72) -> str:
    """Cut at a word boundary, never in the middle of a word."""
    s = s.strip()
    if len(s) <= limit:
        return s
    cut = s[:limit]
    if s[limit] != " " and " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,;:-(")


def _clean(s: str) -> str:
    s = (s or "").strip().splitlines()[0] if (s or "").strip() else ""
    s = re.sub(r"\s+", " ", s.strip().strip("`\"'").strip()).rstrip(".")
    return _shorten(s)


def _decap(s: str) -> str:
    """'Add logo' -> 'add logo', but keep 'README' / 'API' as they are."""
    return s[:1].lower() + s[1:] if len(s) > 1 and s[0].isupper() and s[1].islower() else s


def _tidy(subject: str, style: str) -> str:
    """Make an AI subject follow the chosen style exactly. Returns '' when it cannot be made clean (the built-in message is used)."""
    s = _clean(subject)
    if not s or AI_MENTION.search(s):
        return ""
    if style != "gitmoji":
        s = EMOJI_RE.sub("", s).strip() if style in KNOWN_STYLES else s
    if style == "conventional":
        m = CC_RE.match(s)
        if not m or m.group(1).lower() not in CC_TYPES:
            return ""
        s = f"{m.group(1).lower()}{(m.group(2) or '').lower()}{m.group(3) or ''}: {_decap(m.group(4).strip())}"
    elif style == "lowercase":
        s = s.lower()
    elif style == "simple":
        s = s[:1].upper() + s[1:]
        if CC_RE.match(s) and CC_RE.match(s).group(1).lower() in CC_TYPES:      # a "feat: ..." prefix is not "simple"
            s = CC_RE.match(s).group(4).strip()
            s = s[:1].upper() + s[1:]
    elif style == "gitmoji":
        if not EMOJI_RE.match(s[:1]):
            return ""
    return _shorten(s.rstrip("."))


def _clean_body(b: str, subject: str) -> str:
    """Plain text only: no code fences, no markdown headings, no AI mentions, nothing that just repeats the subject."""
    lines = []
    for ln in (b or "").splitlines():
        ln = re.sub(r"^\s*#+\s*", "", ln.rstrip())
        if ln.strip().startswith("```") or AI_MENTION.search(ln):
            continue
        lines.append(ln)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()[:1500]
    return "" if out.lower().rstrip(".") == subject.lower().rstrip(".") else out


def _chunks(groups: list, budget: int = 4500, root=None) -> list:
    """Split the groups into batches that each stay small. Providers such as Groq only allow ~8000 tokens per minute, and one
    request for 14 folders can be bigger than that - it could then never succeed, however long GitPilot waits."""
    out, cur, size = [], [], 0
    for i, g in enumerate(groups):
        n = len(json.dumps(_payload(i, g, root), ensure_ascii=False))
        if cur and size + n > budget:
            out.append(cur)
            cur, size = [], 0
        cur.append((i, g))
        size += n
    if cur:
        out.append(cur)
    return out


def _payload(i: int, g: Group, root=None) -> dict:
    """What the AI sees for one group. With a root folder each of the first files also carries a short 'peek' of its content."""
    files, budget = [], 1400 if root is not None else 0
    for n, (st, p) in enumerate(g.files[:25]):
        entry = [st, p[:120]]
        if budget > 0 and n < 8:
            t = peek(root, st, p, limit=min(300, budget))
            if t:
                entry.append(t)
                budget -= len(t)
        files.append(entry)
    return {"id": i, "label": g.label, "files": files, "more_files": max(0, len(g.files) - 25)}


def _ai_messages(llm, items: list, style_text: str, first: bool, root=None, project: str = "") -> dict:
    """items = [(group id, Group)]. Returns {group id: {"subject":..., "body":...}}."""
    payload = [_payload(i, g, root) for i, g in items]
    sees = ("file names, change status (A=added, M=modified, D=deleted) and, for most files, a short 'peek' = the first lines of the "
            "file" if root is not None else "file names and change status (A=added, M=modified, D=deleted) only")
    system = (f"You are a careful senior engineer who writes git commit messages. You see {sees}. "
              "Use them to say what the change really is; never invent behaviour you cannot see. "
              "Reply with JSON only, no prose, no code fences.")
    rules = [f"Commit style requested by the user: {style_text}"]
    if project:
        rules.append(f"Project: {project}")
    rules += [
        'Return exactly: {"commits":[{"id":0,"subject":"...","body":"..."}]} - one entry per group id.',
        "subject: ONE line, max 72 chars, imperative mood, no trailing period (unless the style says otherwise). It must be specific "
        "to THIS group: what was added or changed and what it is for, e.g. \"Add repo menu for upload and delete\" or "
        "\"Add README with install steps\". Two different groups must never get the same subject.",
        "NEVER start a subject with a type prefix such as feat:, fix:, docs:, chore:, style:, refactor:, test:, build: or ci: "
        "(unless the requested style explicitly asks for Conventional Commits).",
        "body: when a group has 2 or more files write 1-4 short lines, each starting with \"- \", each saying what one file or part "
        "does or why it changed (use the peeks to be accurate). Plain text, no markdown headings. A single small file may have \"\".",
        "Never write empty phrases such as \"update files\", \"initialize repository with meta files\", \"add misc files\", "
        "\"various changes\", \"minor updates\".",
        "NEVER list file names in the subject, NEVER write \"and N more\" (one single file name is fine when the group is one file).",
        "Never mention AI, Claude, or tools in a message.",
    ]
    if first and any(i == 0 for i, _ in items):
        rules.append("Group 0 is the FIRST commit of a brand-new repository.")
    user = "\n".join(rules) + "\n\nGroups:\n" + json.dumps(payload, ensure_ascii=False)
    raw = llm.chat([{"role": "user", "content": user}], system=system, max_tokens=min(2500, 300 + 230 * len(items)))
    a, b = raw.find("{"), raw.rfind("}")
    data = json.loads(raw[a:b + 1])
    return {int(c["id"]): c for c in data["commits"] if isinstance(c, dict) and "id" in c}


def plan_commits(changes: list, style: str = "", mode: str = "files", llm=None, first: bool = False,
                 warn=lambda m: None, template: str = "", body_template: str = "", fmt: str = "", start_count: int = 0,
                 root=None, project: str = "") -> list:
    """Group the changed files and write a message for each group.
    template / body_template: the user's own message with %placeholders% (see PLACEHOLDERS) - wins over style and AI.
    fmt: what %format% becomes. start_count: commits already in the repo (the first new commit is number start_count + 1).
    root: folder of the files; when given, the AI also sees a short peek of each text file (pass None to send file names only)."""
    template = (template or "").strip()
    if template:
        for t in unknown_tokens(template, body_template):
            warn(f"Unknown placeholder {t} in your commit format - it is left as typed.")
        per_file = uses_per_file(template, body_template)
        if per_file and mode != "files":
            mode = "files"                                  # %filename% needs a commit for every single file
        if mode == "files" and len(changes) > MAX_TEMPLATE_FILES:
            warn(f"{len(changes)} files is a lot for one commit each; committing per folder instead "
                 f"(%filename% becomes the folder name).")
            mode = "folders"
    groups = group_changes(changes, mode)
    if template and mode == "files" and len(changes) > MAX_PER_FILE:      # group_changes folds big file lists; a template asked for per-file
        groups = [Group(p, [(s, p)]) for s, p in changes]
    for g in groups:
        finalize(g)
    st = norm_style(style)
    heur_style = st if st != "custom" else "simple"
    for i, g in enumerate(groups):
        heuristic(g, heur_style, first and i == 0)
    if template:
        apply_template(groups, template, body_template, fmt, start_count)
        return groups
    if llm is not None and getattr(llm, "available", False):
        style_text = style.strip() if st == "custom" else {
            "conventional": "Conventional Commits (type(scope): summary)", "gitmoji": "Gitmoji (emoji + short summary)",
            "simple": "Simple capitalized sentence, no prefix", "lowercase": "all lowercase, no prefix"}[st]
        left, seen = 0, set()
        try:
            # small batches; a rate limit is waited out inside llm.chat and the same batch is sent again, so no batch is lost
            for batch in _chunks(groups, 6500 if root is not None else 4500, root):
                pending = batch
                for _attempt in range(2):                 # one more try for groups the AI answered badly
                    if not pending:
                        break
                    msgs = _ai_messages(llm, pending, style_text, first, root, project)
                    still = []
                    for i, g in pending:
                        m = msgs.get(i) or {}
                        subj = _tidy(m.get("subject", ""), st) if not weird(_clean(m.get("subject", ""))) else ""
                        if subj and subj.lower() in seen:
                            subj = ""                         # two commits with the same message tell the reader nothing
                        if subj:
                            seen.add(subj.lower())
                            body = _clean_body(m.get("body") or "", subj)
                            g.subject, g.body = subj, body or (g.body if len(g.paths) >= 3 else "")
                        else:
                            still.append((i, g))
                    pending = still
                left += len(pending)
        except Exception as e:
            warn(f"AI commit messages failed ({str(e)[:120]}); using built-in style for the rest.")
        else:
            if left:
                warn(f"The AI could not write a clean message for {left} commit(s); used the built-in style for those.")
    elif st == "custom":
        warn("A custom commit style needs an AI (run `python GitPilot.py setup`) - or write a template like "
             "\"%filename% to %format% File\". Using plain messages instead.")
    return groups
