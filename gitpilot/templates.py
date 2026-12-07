"""Stack detection, .gitignore, LICENSE and README fallbacks."""
from __future__ import annotations

import os
import re
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import quote

from . import gh

SKIP = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".tox", ".gradle"}

MARKERS = {
    "Python": {"requirements.txt", "setup.py", "pyproject.toml", "Pipfile"},
    "Node": {"package.json"},
    "Rust": {"Cargo.toml"},
    "Go": {"go.mod"},
    "Java": {"pom.xml", "build.gradle", "build.gradle.kts"},
    "C++": {"CMakeLists.txt"},
    "Ruby": {"Gemfile"},
    "Composer": {"composer.json"},
    "Dart": {"pubspec.yaml"},
}
EXTS = {".py": "Python", ".js": "Node", ".ts": "Node", ".rs": "Rust", ".go": "Go", ".java": "Java",
        ".cs": "VisualStudio", ".csproj": "VisualStudio", ".sln": "VisualStudio", ".cpp": "C++", ".cc": "C++",
        ".rb": "Ruby", ".php": "Composer", ".dart": "Dart"}

COMMON = """# --- OS / editor ---
.DS_Store
Thumbs.db
desktop.ini
.idea/
.vscode/
*.swp

# --- secrets (never commit these) ---
.env
.env.*
!.env.example
*.pem
*.key
"""

BUILTIN = {
    "Python": "__pycache__/\n*.py[cod]\n.venv/\nvenv/\n*.egg-info/\ndist/\nbuild/\n.pytest_cache/\n.mypy_cache/\n",
    "Node": "node_modules/\nnpm-debug.log*\ndist/\n.next/\ncoverage/\n",
    "Rust": "target/\n",
    "Go": "*.exe\n*.test\n*.out\nvendor/\n",
    "Java": "*.class\n*.jar\ntarget/\nbuild/\n.gradle/\n",
}


def detect_stack(path, max_depth=3, max_files=5000) -> list:
    base, found, seen = Path(path), [], 0
    for root, dirs, files in os.walk(base):
        depth = len(Path(root).relative_to(base).parts)
        dirs[:] = [d for d in dirs if d not in SKIP] if depth < max_depth else []
        for f in files:
            seen += 1
            if seen > max_files:
                break
            for stack, names in MARKERS.items():
                if f in names:
                    found.append(stack)
            ext = os.path.splitext(f)[1].lower()
            if ext in EXTS:
                found.append(EXTS[ext])
        if seen > max_files:
            break
    return [s for s, _ in Counter(found).most_common(4)]


def build_gitignore(path) -> tuple:
    stacks, parts = detect_stack(path), []
    for s in stacks:
        text = ""
        try:
            text = gh.api(f"gitignore/templates/{quote(s)}").get("source", "")
        except Exception:
            pass
        text = text or BUILTIN.get(s, "")
        if text:
            parts.append(f"# --- {s} ---\n{text.strip()}\n")
    parts.append(COMMON)
    return "\n".join(parts), stacks


# ---------- licenses ----------
LICENSES = {
    "mit": "MIT License", "apache-2.0": "Apache License 2.0", "gpl-3.0": "GNU GPL v3.0",
    "agpl-3.0": "GNU AGPL v3.0", "lgpl-3.0": "GNU LGPL v3.0", "bsd-2-clause": "BSD 2-Clause License",
    "bsd-3-clause": "BSD 3-Clause License", "mpl-2.0": "Mozilla Public License 2.0",
    "unlicense": "The Unlicense", "isc": "ISC License", "cc0-1.0": "CC0 1.0 Universal",
    "bsl-1.0": "Boost Software License 1.0",
}
ALIASES = {"apache": "apache-2.0", "apache2": "apache-2.0", "gpl": "gpl-3.0", "gpl3": "gpl-3.0",
           "agpl": "agpl-3.0", "lgpl": "lgpl-3.0", "bsd": "bsd-3-clause", "mpl": "mpl-2.0", "cc0": "cc0-1.0",
           "boost": "bsl-1.0", "none": "", "no": "", "off": "", "": ""}

MIT_TEXT = """MIT License

Copyright (c) {year} {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def normalize_license(s: str) -> str:
    k = (s or "").strip().lower()
    k = ALIASES.get(k, k)
    if k and k not in LICENSES:
        raise ValueError(f"Unknown license '{s}'. Choose one of: {', '.join(LICENSES)} or 'none'.")
    return k


def license_text(key: str, holder: str) -> str:
    year = str(date.today().year)
    try:
        body = gh.api(f"licenses/{key}")["body"]
        for tag in ("[year]", "[yyyy]", "<year>"):
            body = body.replace(tag, year)
        for tag in ("[fullname]", "[name of copyright owner]", "<name of author>"):
            body = body.replace(tag, holder)
        return body
    except Exception:
        if key == "mit":
            return MIT_TEXT.format(year=year, holder=holder)
        raise


# ---------- README ----------
def _top_level(files, limit=40):
    seen = {}
    for f in files:
        head = f.split("/")[0]
        seen[head + ("/" if "/" in f else "")] = 1
    return sorted(seen, key=lambda x: (not x.endswith("/"), x.lower()))[:limit]


def readme_fallback(name, description, files, license_name, stacks) -> str:
    lines = [f"# {name}", ""]
    if description:
        lines += [description, ""]
    if stacks:
        lines += [f"**Built with:** {', '.join(stacks)}", ""]
    if files:
        lines += ["## Project structure", "", "```text", *_top_level(files), "```", ""]
    if license_name:
        lines += ["## License", "", f"Released under the {license_name}. See [LICENSE](LICENSE).", ""]
    return "\n".join(lines)


def strip_fence(text: str) -> str:
    m = re.match(r"^\s*```(?:markdown|md)?\s*\n(.*)\n```\s*$", text, re.S)
    return m.group(1) if m else text
