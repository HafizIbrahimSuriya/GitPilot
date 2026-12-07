"""Installs GitPilot's Python libraries (rich, prompt_toolkit, requests). Standard library only - it has to run
BEFORE those libraries exist. Used by `python setup.py` and automatically by `python GitPilot.py` on first run.

Order of attempts: pip -> pip --user -> a private virtual environment in ~/.gitpilot/venv.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
MODULES = ("rich", "prompt_toolkit", "requests")


def double_clicked() -> bool:
    """True when this process owns its own console window, i.e. it was started by double-click
    (the window would vanish on exit). False when launched from an existing terminal."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        buf = (ctypes.c_uint * 4)()
        return ctypes.windll.kernel32.GetConsoleProcessList(buf, 4) <= 2
    except Exception:
        return False


def pause(message: str = "\nPress Enter to close this window...") -> None:
    """Keep a double-click window open so the user can read what happened."""
    try:
        input(message)
    except (EOFError, KeyboardInterrupt, OSError):
        pass


def have_packages(py: str = "") -> bool:
    """True when all libraries import (in this Python, or in the Python at path `py`)."""
    if py and os.path.abspath(py) != os.path.abspath(sys.executable):
        code = "import " + ", ".join(MODULES)
        return subprocess.call([py, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    importlib.invalidate_caches()
    try:
        for m in MODULES:
            importlib.import_module(m)
        return True
    except ImportError:
        return False


def _run(cmd, show=True):
    """Run a command, return (exit code, last lines of output)."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           encoding="utf-8", errors="replace")
    except OSError as e:
        return 127, str(e)
    lines = (p.stdout or "").strip().splitlines()
    errs = [l for l in lines if "error" in l.lower() and "retrying" not in l.lower()]
    return p.returncode, "\n".join((errs or lines)[-5:])


def _ensure_pip(py: str) -> bool:
    if _run([py, "-m", "pip", "--version"])[0] == 0:
        return True
    print("  pip is missing - installing it (ensurepip)...")
    return _run([py, "-m", "ensurepip", "--upgrade"])[0] == 0 and _run([py, "-m", "pip", "--version"])[0] == 0


def _venv_python() -> str:
    home = os.environ.get("GITPILOT_HOME") or os.path.join(os.path.expanduser("~"), ".gitpilot")
    venv = os.path.join(home, "venv")
    exe = os.path.join(venv, "Scripts", "python.exe") if os.name == "nt" else os.path.join(venv, "bin", "python")
    return exe


def log_path() -> str:
    home = os.environ.get("GITPILOT_HOME") or os.path.join(os.path.expanduser("~"), ".gitpilot")
    return os.path.join(home, "crash.log")


def log_crash(exc: BaseException) -> str:
    """Write a crash report to ~/.gitpilot/crash.log (standard library only, so it works even when imports fail)."""
    import platform
    import traceback

    path = log_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"GitPilot · Python {platform.python_version()} ({sys.executable}) · {platform.platform()}\n\n")
            f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    except OSError:
        pass
    return path


def selftest(py: str = "") -> tuple:
    """Start GitPilot's code in a fresh process (imports everything, runs --version). Returns (ok, output)."""
    py = py or sys.executable
    code = ("import sys; sys.path.insert(0, %r); import gitpilot.cli as c; c.main(['--version'])" % ROOT)
    return (lambda r: (r[0] == 0, r[1]))(_run([py, "-c", code]))


def install(say=print, upgrade: bool = False) -> str:
    """Install the libraries. Returns the path of the Python that can run GitPilot ('' if everything failed).
    That is sys.executable normally, or the private venv's Python when the system one is locked.
    upgrade=True re-installs even when the libraries import (used to repair a broken/old install)."""
    if not upgrade and have_packages():
        return sys.executable
    if not os.path.isfile(REQUIREMENTS):
        say(f"  requirements.txt not found next to GitPilot.py ({REQUIREMENTS}).")
        return ""
    say("Installing GitPilot's libraries: rich, prompt_toolkit, requests ...")
    py, last = sys.executable, ""
    if not _ensure_pip(py):
        say("  Could not get pip. On Debian/Ubuntu run: sudo apt install python3-pip python3-venv")
    else:
        for label, extra in (("pip", []), ("pip --user", ["--user"])):
            say(f"  trying {label} ...")
            code, last = _run([py, "-m", "pip", "install", "--disable-pip-version-check", "--prefer-binary", "-r", REQUIREMENTS]
                              + (["--upgrade"] if upgrade else []) + extra)
            if code == 0:
                if extra:   # --user site may not be on sys.path yet in this run
                    import site
                    sys.path.append(site.getusersitepackages())
                if have_packages():
                    say("  done.")
                    return py
    # system Python refuses (PEP 668) or has no write access -> private venv
    venv_py = _venv_python()
    if os.path.isfile(venv_py) and not _ensure_pip(venv_py):      # half-broken venv from an earlier attempt: rebuild it
        import shutil
        shutil.rmtree(os.path.dirname(os.path.dirname(venv_py)), ignore_errors=True)
    if not os.path.isfile(venv_py):
        say("  system Python is locked - creating a private environment at " + os.path.dirname(os.path.dirname(venv_py)))
        code, out = _run([py, "-m", "venv", os.path.dirname(os.path.dirname(venv_py))])
        if code != 0:
            say("  could not create it: " + out + "\n  (Debian/Ubuntu: sudo apt install python3-venv)")
    if os.path.isfile(venv_py):
        code, last = _run([venv_py, "-m", "pip", "install", "--disable-pip-version-check", "--prefer-binary", "-r", REQUIREMENTS]
                          + (["--upgrade"] if upgrade else []))
        if code == 0 and have_packages(venv_py):
            say("  done (private environment).")
            return venv_py
    say("\nCould not install the libraries automatically. Last output:\n" + (last or "(none)"))
    say("\nCheck your internet connection (or proxy / antivirus / school or work network), then run:\n  " + f'"{sys.executable}" -m pip install -r "{REQUIREMENTS}"')
    return ""


def run_again(python: str) -> None:
    """Re-run this same command with `python` (used when the libraries live in the private venv)."""
    args = [python, os.path.join(ROOT, "GitPilot.py")] + sys.argv[1:]
    if os.name == "nt":                 # os.execv mangles paths with spaces on Windows
        sys.exit(subprocess.call(args))
    os.execv(python, args)
