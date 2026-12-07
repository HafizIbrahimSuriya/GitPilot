#!/usr/bin/env python3
"""GitPilot - AI copilot for GitHub in your terminal.

First time:  python setup.py          (downloads the Python libraries)
Run it:      python GitPilot.py       (chat)
             python GitPilot.py doctor     (check everything)
             python GitPilot.py publish    (folder -> GitHub repo)
             python GitPilot.py --help
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _fail(exc: BaseException) -> None:
    """Never show a bare traceback: save it to crash.log and print one clear message."""
    from gitpilot import bootstrap

    log = bootstrap.log_crash(exc)
    print(f"\nGitPilot could not start: {type(exc).__name__}: {exc}")
    print(f"Details saved to: {log}")
    print("Try the repair:  python setup.py --repair")
    sys.exit(1)


def start() -> None:
    from gitpilot import bootstrap

    # 1. libraries: download them on the first run (same as `python setup.py`)
    if not bootstrap.have_packages():
        py = bootstrap.install()
        if not py:
            sys.exit(1)
        if py != sys.executable:        # libraries live in the private venv -> run again with it
            bootstrap.run_again(py)
            return

    # 2. import the app. A broken / too-old library shows up HERE, so repair it once automatically.
    try:
        from gitpilot.cli import run
    except Exception as e:
        if os.environ.get("GITPILOT_REPAIRED"):
            _fail(e)
        print(f"A library looks broken or outdated ({type(e).__name__}: {e}). Repairing it once ...")
        py = bootstrap.install(upgrade=True)
        if not py:
            _fail(e)
        os.environ["GITPILOT_REPAIRED"] = "1"
        bootstrap.run_again(py)         # fresh process so the new libraries load
        return
    run()


def _main() -> None:
    if sys.version_info < (3, 9):
        sys.exit("GitPilot needs Python 3.9 or newer (https://python.org).")
    try:
        start()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        _fail(e)


if __name__ == "__main__":
    # Double-click on Windows: the console closes the instant the program ends, hiding every message.
    # So when it was double-clicked and ends with an error, wait for Enter before closing.
    code = 0
    try:
        _main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if isinstance(e.code, str):
            print(e.code)
    except BaseException as e:      # last resort: never lose the message
        code = 1
        print(f"GitPilot error: {type(e).__name__}: {e}")
    if code not in (0, 130):
        try:
            from gitpilot import bootstrap
            if bootstrap.double_clicked():
                bootstrap.pause()
        except Exception:
            pass
    sys.exit(code)
