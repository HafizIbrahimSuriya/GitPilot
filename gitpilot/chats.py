"""Chats are saved after every message: ~/.gitpilot/chats/<id>.json (+ a readable .md transcript)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import config


def merge_roles(messages: list) -> list:
    """Make a message list every chat API accepts: no empty messages, only 'user' / 'assistant' roles, the first message is
    from the user, and two messages in a row from the same side are joined into one (local chat templates and some cloud APIs
    reject 'user, user' - which is exactly what a failed turn followed by a new question would create)."""
    out: list = []
    for m in messages:
        text = str(m.get("content") or "")
        if not text.strip():
            continue
        role = "assistant" if m.get("role") == "assistant" else "user"
        if out and out[-1]["role"] == role:
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n\n" + text}
        else:
            out.append({"role": role, "content": text})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


@dataclass
class Chat:
    id: str
    title: str = "New chat"
    created: float = field(default_factory=time.time)
    messages: list = field(default_factory=list)       # {role, content, ts, kind}

    def add(self, role: str, content: str, kind: str = "text") -> None:
        self.messages.append({"role": role, "content": content, "ts": time.time(), "kind": kind})
        if self.title == "New chat" and role == "user" and kind == "text":
            self.title = re.sub(r"\s+", " ", content).strip()[:60] or "New chat"
        self.save()

    def llm_messages(self, keep: int = 40) -> list:
        return merge_roles([{"role": m["role"], "content": m["content"]} for m in self.messages[-keep:]])

    def save(self) -> None:
        config.ensure_dirs()
        j = config.CHATS_DIR / f"{self.id}.json"
        tmp = j.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(j)
        (config.CHATS_DIR / f"{self.id}.md").write_text(self.transcript(), "utf-8")

    def transcript(self) -> str:
        out = [f"# {self.title}", "", f"_Started {time.strftime('%Y-%m-%d %H:%M', time.localtime(self.created))}_", ""]
        for m in self.messages:
            if m["kind"] == "tool_result":
                out += ["<details><summary>tool result</summary>", "", "```text", m["content"][:1500], "```", "</details>", ""]
            else:
                who = "You" if m["role"] == "user" else "GitPilot"
                out += [f"**{who}:**", "", m["content"], ""]
        return "\n".join(out)


def new() -> Chat:
    return Chat(id=time.strftime("%Y%m%d-%H%M%S"))


def list_chats() -> list:
    config.ensure_dirs()
    rows = []
    for p in config.CHATS_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text("utf-8"))
            rows.append((p.stat().st_mtime, d["id"], d.get("title", ""), len(d.get("messages", []))))
        except Exception:
            continue
    return [r[1:] for r in sorted(rows, reverse=True)]


def load(ref: str):
    """ref = list index (1 = newest) or id prefix."""
    rows = list_chats()
    cid = None
    if ref.isdigit() and 1 <= int(ref) <= len(rows):
        cid = rows[int(ref) - 1][0]
    else:
        cid = next((r[0] for r in rows if r[0].startswith(ref)), None)
    if not cid:
        return None
    d = json.loads((config.CHATS_DIR / f"{cid}.json").read_text("utf-8"))
    known = ("id", "title", "created", "messages")        # old chat files may carry fields that no longer exist
    return Chat(**{k: v for k, v in d.items() if k in known})


def delete(ref: str) -> str:
    """Delete one saved chat (list index, 1 = newest, or id prefix). Returns the deleted chat's title, '' if not found."""
    rows = list_chats()
    cid = None
    if ref.isdigit() and 1 <= int(ref) <= len(rows):
        cid = rows[int(ref) - 1][0]
        title = rows[int(ref) - 1][1]
    else:
        hit = next((r for r in rows if ref and r[0].startswith(ref)), None)
        cid, title = (hit[0], hit[1]) if hit else (None, "")
    if not cid:
        return ""
    for ext in (".json", ".md"):
        try:
            (config.CHATS_DIR / f"{cid}{ext}").unlink()
        except OSError:
            pass
    return title or cid


def delete_all() -> int:
    """Delete every saved chat. Returns how many were removed."""
    n = 0
    for r in list_chats():
        if delete(r[0]):
            n += 1
    return n
