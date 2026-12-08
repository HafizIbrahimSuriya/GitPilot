"""Terminal UI helpers built on rich - GitHub dark theme using ONLY dark blue, red, grey and white.

Only characters that exist in the Windows console fonts are used (» ► ■ █ ─ ═ ║ ╔ ╗ ╚ ╝), so nothing shows up as "?".
"""
from __future__ import annotations

from contextlib import contextmanager

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# The whole UI uses just these four colours (DARK is only the thin grey rule lines).
BLUE, WHITE, GREY, DARK = "#2f6fd6", "#ffffff", "#8c8c8c", "#3a3a3a"   # BLUE = dark blue accent
RED = "#e5484d"

console = Console(
    theme=Theme({"accent": f"bold {BLUE}", "blue": BLUE, "ok": WHITE, "warn": RED,
                 "err": f"bold {RED}", "dim": GREY, "rule": DARK,
                 # rich's own defaults are magenta / cyan / green - keep prompts and markdown inside the four colours
                 "prompt": WHITE, "prompt.choices": BLUE, "prompt.default": GREY,
                 "prompt.invalid": RED, "prompt.invalid.choice": RED,
                 "markdown.code": f"bold {WHITE}", "markdown.code_block": WHITE, "markdown.link": BLUE,
                 "markdown.link_url": BLUE, "markdown.item.bullet": BLUE, "markdown.item.number": BLUE,
                 "markdown.h1": f"bold {WHITE}", "markdown.h2": f"bold {WHITE}", "markdown.h3": f"bold {WHITE}",
                 "markdown.h4": f"bold {WHITE}", "markdown.block_quote": GREY, "markdown.hr": GREY,
                 "markdown.strong": f"bold {WHITE}", "markdown.em": "italic"}),
    highlight=False,
)

# HOAX-style block font (same box-drawing letters as the Hoax launcher)
_FONT = {
    "G": [" ██████╗ ", "██╔════╝ ", "██║  ███╗", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    "I": ["██╗", "██║", "██║", "██║", "██║", "╚═╝"],
    "T": ["████████╗", "╚══██╔══╝", "   ██║   ", "   ██║   ", "   ██║   ", "   ╚═╝   "],
    "P": ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔═══╝ ", "██║     ", "╚═╝     "],
    "L": ["██╗     ", "██║     ", "██║     ", "██║     ", "███████╗", "╚══════╝"],
    "O": [" ██████╗ ", "██╔═══██╗", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
}

# one colour per row, top to bottom (GIT = dark blue, PILOT = full white)
_GIT_COLORS = ["#2563c9", "#205bbb", "#1b53ad", "#174b9f", "#124391", "#0e3b83"]
_PILOT_COLORS = ["#ffffff"] * 6


def _logo_lines() -> list:
    lines = []
    for r in range(6):
        t = Text("   ")
        t.append("".join(_FONT[c][r] for c in "GIT"), style=f"bold {_GIT_COLORS[r]}")
        t.append("  ")
        t.append("".join(_FONT[c][r] for c in "PILOT"), style=f"bold {_PILOT_COLORS[r]}")
        lines.append(t)
    return lines


def banner(version: str, line: str = "") -> None:
    console.print()
    for t in _logo_lines():
        console.print(t)
    console.print()
    t = Text("   ")
    t.append("A I   C O P I L O T   F O R   G I T H U B", style=f"bold {WHITE}")
    t.append(f"      v{version}", style=GREY)
    console.print(t)
    console.print(Text("   Type a request, or /help for commands.", style=GREY))
    if line:
        console.print(Text(f"   {line}", style=GREY))
    console.print()


def section(title: str) -> None:
    """Hoax-style section: BLUE TITLE and a thin grey line under it."""
    console.print()
    console.print(Text(f"  {title.upper()}", style=f"bold {BLUE}"))
    console.print(Text("  " + "─" * min(console.width - 4, 64), style=DARK))


def info(msg): console.print(f"[blue]  ■[/] {escape(str(msg))}")
def ok(msg): console.print(f"[ok]  ■[/] {escape(str(msg))}")
def warn(msg): console.print(f"[warn]  ■[/] {escape(str(msg))}")
def err(msg): console.print(f"[err]  ■[/] {escape(str(msg))}")
def step(msg): console.print(f"[blue]  ►[/] {escape(str(msg))}")
def dim(msg): console.print(Text(f" {msg}", style="dim"))


def assistant(text: str) -> None:
    console.print()
    console.print(Text(" Pilot", style=f"bold {WHITE}"))
    console.print(Markdown(text), width=min(console.width, 100))
    console.print()


def _short(v, n=48):
    s = str(v).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def tool_call(name: str, args: dict) -> None:
    summary = ", ".join(f"{k}={_short(v)}" for k, v in (args or {}).items())
    console.print(Text(" ► ", style=BLUE) + Text(name, style=f"bold {WHITE}") + Text(f" {summary}", style=GREY))


def tool_result(text: str) -> None:
    first = (text or "").strip().splitlines()[0] if (text or "").strip() else "(empty)"
    console.print(Text("   " + _short(first, 110), style=GREY))


@contextmanager
def thinking(msg: str = ""):
    """No loading animation any more - kept so the existing `with ui.thinking(...)` calls still work."""
    yield None


def confirm(msg: str, default: bool = False, hint: bool = True) -> bool:
    """hint=False hides the "(n)" default marker next to the options."""
    return Confirm.ask(f"[blue] »[/] {escape(msg)}", default=default, show_default=hint, console=console)


def ask(msg: str, default: str = "", password: bool = False, hint: bool = True) -> str:
    return Prompt.ask(f"[blue] »[/] {escape(msg)}", default=default, show_default=bool(default) and hint,
                      password=password, console=console)


def choose(msg: str, options: list, default: str = "", hint: bool = True) -> str:
    """hint=False hides the "(private)" default marker next to the options (Enter still picks the default)."""
    return Prompt.ask(f"[blue] »[/] {escape(msg)}", choices=options, default=default or options[0],
                      show_default=hint, console=console)


def menu(items: list, current: int = 0) -> None:
    """Numbered list: 1  name  note."""
    for i, it in enumerate(items, 1):
        name, note = (it, "") if isinstance(it, str) else it
        mark = "[ok]■[/]" if i - 1 == current else " "
        console.print(f" [blue]{i:>2}[/] {mark} {escape(str(name))}" + (f"  [dim]{escape(str(note))}[/]" if note else ""))


def table(title: str, cols: list, rows: list) -> None:
    section(title)
    t = Table(box=None, header_style=f"bold {WHITE}", pad_edge=False, padding=(0, 2, 0, 1))
    for c in cols:
        t.add_column(c, overflow="fold", style=WHITE)
    for r in rows:
        t.add_row(*[escape(str(x)) for x in r])
    console.print(t)


def kv(title: str, pairs: list) -> None:
    section(title)
    t = Table.grid(padding=(0, 2))
    t.add_column(style=f"bold {BLUE}")
    t.add_column(style=WHITE)
    for k, v in pairs:
        t.add_row(" " + escape(str(k)), escape(str(v)))
    console.print(t)


def ask_key(msg: str, saved: str = "") -> str:
    """Ask for an API key with a VISIBLE prompt, so pasting works in cmd (Ctrl+V does not paste into hidden prompts).
    Returns the cleaned key, or `saved` when the user just pressed Enter."""
    from . import config

    raw = console.input(f"[blue] »[/] {escape(msg)}: ")
    if "\x16" in raw:
        warn("Ctrl+V does not paste in this window. Right-click the window to paste.")
    key = config.clean_key(raw)
    if not key:
        if saved:
            dim("Kept the saved key.")
        return saved
    ok(f"Key received: {len(key)} characters, {key[:4]}…{key[-3:]}")
    return key
