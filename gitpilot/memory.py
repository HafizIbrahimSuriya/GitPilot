"""The agent's own memory: plain .md files in ~/.gitpilot/memory plus an auto-built MEMORY.md index."""
from __future__ import annotations

import re

from . import config

SECRET_RE = re.compile(r"(ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}"
                       r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abp]-[A-Za-z0-9-]{10,})")


def _safe(name: str) -> str:
    n = re.sub(r"[^a-z0-9_-]+", "-", (name or "").lower().strip().removesuffix(".md")).strip("-")[:60]
    if not n or n == "memory":
        raise ValueError("invalid memory name")
    return n


def _desc(text: str) -> str:
    m = re.search(r"^description:\s*(.+)$", text, re.M)
    if m:
        return m.group(1).strip()
    for line in text.splitlines():
        line = line.strip().lstrip("#- ").strip()
        if line and line != "---":
            return line[:100]
    return ""


def list_memories() -> list:
    config.ensure_dirs()
    out = []
    for p in sorted(config.MEMORY_DIR.glob("*.md")):
        if p.name != "MEMORY.md":
            out.append((p.stem, _desc(p.read_text("utf-8", errors="replace"))))
    return out


def rebuild_index() -> None:
    lines = ["# GitPilot memory index", ""] + [f"- [{n}]({n}.md) - {d}" for n, d in list_memories()]
    try:
        (config.MEMORY_DIR / "MEMORY.md").write_text("\n".join(lines) + "\n", "utf-8")
    except OSError:
        pass        # read-only folder: the AI just works without the index file


def read(name: str) -> str:
    p = config.MEMORY_DIR / f"{_safe(name)}.md"
    if not p.exists():
        raise FileNotFoundError(f"no memory named '{name}'")
    return p.read_text("utf-8", errors="replace")


def write(name: str, content: str, description: str = "", append: bool = False) -> str:
    if SECRET_RE.search(content or ""):
        raise ValueError("refusing to store something that looks like a token or private key")
    config.ensure_dirs()
    n = _safe(name)
    p = config.MEMORY_DIR / f"{n}.md"
    if append and p.exists():
        old = p.read_text("utf-8", errors="replace")
        text = old.rstrip() + "\n" + content.strip() + "\n"
    else:
        desc = (description or content.strip().splitlines()[0] if content.strip() else n)[:100].replace("\n", " ")
        text = f"---\ndescription: {desc}\n---\n\n{content.strip()}\n"
    p.write_text(text, "utf-8")
    rebuild_index()
    return f"saved memory '{n}'"


def index_text(limit: int = 3000) -> str:
    p = config.MEMORY_DIR / "MEMORY.md"
    if not p.exists():
        return "(empty - no memories yet)"
    t = p.read_text("utf-8", errors="replace").strip()
    return t[:limit]


def context_text(limit: int = 4000) -> str:
    """Index + the text of the memory files (newest first) that fits in `limit` chars, for the system prompt."""
    config.ensure_dirs()
    files = sorted((q for q in config.MEMORY_DIR.glob("*.md") if q.name != "MEMORY.md"),
                   key=lambda q: q.stat().st_mtime, reverse=True)
    if not files:
        return "(empty - no memories yet)"
    out, used = [], 0
    for q in files:
        body = q.read_text("utf-8", errors="replace").strip()
        body = re.sub(r"^---\n.*?\n---\s*", "", body, flags=re.S).strip()
        chunk = f"### {q.stem}\n{body}"
        if used + len(chunk) > limit:
            out.append(f"### {q.stem}\n(too long to show - use memory_read)")
            continue
        out.append(chunk)
        used += len(chunk)
    return "\n\n".join(out)
