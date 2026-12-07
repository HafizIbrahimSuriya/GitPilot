#!/usr/bin/env python3
"""GitPilot installer: downloads the Python libraries listed in requirements.txt, tests GitPilot,
and checks that git and the GitHub CLI (gh) are installed.

    python setup.py            install the libraries (rich, prompt_toolkit, requests)
    python setup.py --repair   force a fresh download of the libraries

Uses only the standard library, so it runs before anything is installed. Double-clicking works too.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main() -> int:
    if sys.version_info < (3, 9):
        print("GitPilot needs Python 3.9 or newer (https://python.org).")
        return 1
    from gitpilot import bootstrap

    repair = "--repair" in sys.argv[1:]
    print("== GitPilot setup ==")
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    print(f"Reading libraries from: {bootstrap.REQUIREMENTS}\n")

    py = bootstrap.install(upgrade=repair)
    if not py:
        return 1

    print("\nTesting GitPilot ...")
    ok, out = bootstrap.selftest(py)
    if not ok:
        print("  Test failed:\n" + out)
        print("  Try:  python setup.py --repair")
        return 1
    print("  OK")

    print("\nChecking tools:")
    for tool, url in (("git", "https://git-scm.com"), ("gh", "https://cli.github.com")):
        found = shutil.which(tool)
        print(f"  {tool}: {'found' if found else 'NOT FOUND - install it from ' + url}")

    launcher = "python GitPilot.py" if py == sys.executable else f'"{py}" GitPilot.py'
    print("\nAll set. Next steps:")
    print(f"  {launcher} login     (log in to GitHub)")
    print(f"  {launcher} setup     (choose your AI)")
    print(f"  {launcher}           (open the chat)")
    print("Or just double-click GitPilot.py / GitPilot.bat.")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        code = 130
    except Exception as e:
        print(f"Setup error: {type(e).__name__}: {e}")
        code = 1
    # Double-clicked on Windows? keep the window open so the result can be read.
    try:
        from gitpilot import bootstrap
        if bootstrap.double_clicked():
            bootstrap.pause()
    except Exception:
        pass
    sys.exit(code)
