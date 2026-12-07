"""Tiny subprocess wrapper (never prompts, never hangs, never raises)."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def ok(self) -> bool:
        return self.code == 0


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def run(args, cwd=None, input=None, timeout=180) -> Result:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1")
    try:
        p = subprocess.run(
            list(args), cwd=cwd, input=input, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, env=env,
        )
    except FileNotFoundError:
        return Result(127, "", f"{args[0]} not found")
    except subprocess.TimeoutExpired:
        return Result(124, "", f"timed out after {timeout}s: {' '.join(map(str, args[:3]))}")
    return Result(p.returncode, p.stdout or "", p.stderr or "")
