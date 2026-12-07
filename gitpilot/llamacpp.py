"""Local models through llama.cpp.

Two ways to use it (chosen in `python GitPilot.py setup`):
  * managed  - put llama.cpp in llama-cpp/ and a model in model/<name>/main.gguf; it starts `llama-server` for you, waits until the model is
               loaded, and stops it when GitPilot exits.
  * external - you already run `llama-server` yourself; GitPilot just connects to its URL.
"""
from __future__ import annotations

import atexit
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from . import config

_proc = None          # the llama-server process we started (managed mode)
_log = None           # its open log file
_key = ""            # API key of the server we started (random, per run)
_ready_url = ""       # base URL we already verified this session

EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


class LlamaError(Exception):
    pass


def _scan_llama_dir() -> str:
    """llama-server anywhere inside the llama-cpp/ folder (release zips unpack into a sub-folder)."""
    root = config.LLAMA_DIR
    if not root.is_dir():
        return ""
    hits = []
    for dirpath, dirs, files in os.walk(root):
        if len(Path(dirpath).relative_to(root).parts) > 4:
            dirs[:] = []
            continue
        if EXE in files:
            hits.append(Path(dirpath) / EXE)
    return str(sorted(hits, key=lambda p: len(p.parts))[0]) if hits else ""


def find_server(cfg: dict) -> str:
    """Path to llama-server: llama-cpp/ folder, else the configured path, else PATH, else common folders."""
    configured = (cfg.get("llamacpp_bin") or "").strip().strip('"')
    if configured:
        p = Path(configured).expanduser()
        if p.is_dir():
            for sub in (p / EXE, p / "build" / "bin" / EXE, p / "bin" / EXE):
                if sub.is_file():
                    return str(sub)
        elif p.is_file():
            return str(p)
    found = _scan_llama_dir() or shutil.which("llama-server")
    if found:
        return found
    home = Path.home()
    for r in (home / "llama.cpp", Path.cwd() / "llama.cpp"):
        for c in (r / EXE, r / "build" / "bin" / EXE, r / "build" / "bin" / "Release" / EXE):
            if c.is_file():
                return str(c)
    return ""


def find_models() -> list:
    """All .gguf files inside the model/ folder (e.g. model/llama3.B/main.gguf). Vision projectors are skipped."""
    root = config.MODEL_DIR
    if not root.is_dir():
        return []
    out = [p for p in root.rglob("*.gguf") if "mmproj" not in p.name.lower()]
    return sorted(out, key=lambda p: str(p).lower())


def model_label(path) -> str:
    """'llama3.B/main.gguf' - the path relative to the model/ folder when possible."""
    p = Path(path)
    try:
        return p.relative_to(config.MODEL_DIR).as_posix()
    except ValueError:
        return p.name


def managed(cfg: dict) -> bool:
    return cfg.get("provider") == "llamacpp" and bool((cfg.get("llamacpp_model") or "").strip())


def normalize_url(raw: str) -> str:
    """Turn whatever the user pasted into a base URL ending in /v1.
    '8080', 'localhost:8080', 'http://host:8080/', '.../v1/chat/completions' -> 'http://.../v1'."""
    u = (raw or "").strip().strip('"').strip("'")
    if not u:
        return ""
    if u.isdigit():
        u = f"127.0.0.1:{u}"
    if "://" not in u:
        u = "http://" + u
    u = u.rstrip("/")
    for tail in ("/chat/completions", "/completions", "/v1/models", "/models", "/health"):
        if u.endswith(tail):
            u = u[: -len(tail)].rstrip("/")
    if not u.endswith("/v1"):
        u += "/v1"
    return u


def is_local(url: str) -> bool:
    """True for this PC and for private-network addresses (192.168.x.x, 10.x.x.x, *.local): no proxy, long timeouts."""
    host = (urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return True
    try:
        import ipaddress
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


def log_tail(lines: int = 6) -> str:
    """The last lines of llama-server.log (what the local server printed), or '' when there is no log."""
    try:
        return "\n".join((config.HOME / "llama-server.log").read_text("utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def base_url(cfg: dict) -> str:
    return normalize_url(cfg.get("base_url") or "") or (cfg.get("base_url") or f"http://127.0.0.1:{int(cfg.get('llamacpp_port', 8080))}/v1").rstrip("/")


def _root(url: str) -> str:
    return url[:-3] if url.endswith("/v1") else url


def healthy(url: str, timeout: float = 2.0, key: str = "") -> int:
    """HTTP status of /health (200 ready, 503 still loading) or 0 if nothing is listening.
    Some tunnels / proxies have no /health, so a reachable /v1/models also counts as ready."""
    import requests

    headers = {"authorization": f"Bearer {key}"} if key else {}
    try:
        with requests.Session() as sess:
            sess.trust_env = not is_local(url)      # never send localhost traffic through a system / VPN proxy
            code = sess.get(_root(url) + "/health", timeout=timeout, headers=headers).status_code
            if code == 404 or code in (401, 403):
                code = 200 if sess.get(url + "/models", timeout=timeout, headers=headers).status_code == 200 else code
            return code
    except requests.RequestException:
        return 0


def stop() -> None:
    global _ready_url
    stop_process_only()
    _ready_url = ""


def ensure_running(cfg: dict, on_status=None, timeout: int = 300) -> str:
    """Make sure the local server answers. Starts it in managed mode. Returns the base URL."""
    global _ready_url
    url = base_url(cfg)
    if _ready_url == url and (_proc is None or _proc.poll() is None):
        return url
    say = on_status or (lambda m: None)
    if healthy(url, 8.0 if not is_local(url) else 2.0, cfg.get("api_key") or "") == 200:
        _ready_url = url
        return url
    if not managed(cfg):
        if not (cfg.get("base_url") or "").strip():
            raise LlamaError("llama.cpp is not set up yet (no model file was chosen). Run /setup and pick 4 (llama.cpp) again - or pick "
                             "3 (Ollama) / 1-2 (cloud API key) if you do not want to download llama.cpp.")
        raise LlamaError(f"Cannot reach the llama-server link {url}. Check the link is correct and the server is running.\n"
                         f"Nothing is listening at {url}. Start llama-server there, or run `python GitPilot.py setup` "
                         "and let GitPilot start it from a .gguf file.")
    model = Path(cfg["llamacpp_model"]).expanduser()
    if not model.is_file():
        raise LlamaError(f"Model file not found: {model}. Run `python GitPilot.py setup`.")
    binary = find_server(cfg)
    if not binary:
        raise LlamaError(f"llama-server was not found - the llama-cpp folder ({config.LLAMA_DIR}) is empty. Download a llama.cpp "
                         "release from https://github.com/ggml-org/llama.cpp/releases and unzip it into that folder (or run "
                         "/setup and paste the path to llama-server). No download wanted? Use /setup and pick Ollama (3) "
                         "or a cloud API key (1-2).")
    if _proc is None or _proc.poll() is not None:
        port = urlparse(url).port or int(cfg.get("llamacpp_port", 8080))
        base_cmd = [binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                    "-c", str(int(cfg.get("llamacpp_ctx", 8192))), "-ngl", str(int(cfg.get("llamacpp_gpu_layers", 0)))]
        extra = (cfg.get("llamacpp_args") or "").split()
        # Security (llama.cpp PR 25655): only this PC may talk to the server (API key + CORS limited to localhost). Old
        # llama-server builds do not know --cors-origins, so the start is retried without the newer flags if they are refused.
        key = managed_key()
        tries = [["-np", "1", "--jinja", "--api-key", key, "--cors-origins", "localhost"], ["-np", "1", "--jinja", "--api-key", key],
                 ["-np", "1", "--api-key", key], []]          # --jinja = the model's own chat template, needed for tool calling
        say(f"Starting llama.cpp with {model_label(model)}…")
        for n, opt in enumerate(tries):
            _launch(binary, base_cmd + opt + extra)
            outcome = _wait_ready(url, timeout)
            if outcome == "ready":
                _ready_url = url
                return url
            if outcome == "exited" and n < len(tries) - 1 and re.search(r"invalid argument|unknown argument|unrecognized|"
                                                                          r"error: invalid|usage:", log_tail(30), re.I):
                continue            # an older llama-server that does not know one of the flags: try with fewer
            if outcome == "exited":
                raise LlamaError(f"llama-server exited (code {_proc.returncode}). Last log lines:\n{log_tail(6)}")
            stop()
            raise LlamaError(f"llama-server did not become ready within {timeout}s (see {config.HOME / 'llama-server.log'}).")
    if _wait_ready(url, timeout) == "ready":
        _ready_url = url
        return url
    raise LlamaError(f"llama-server exited (code {_proc.returncode}). Last log lines:\n{log_tail(6)}")


def managed_key() -> str:
    """Random API key for the server GitPilot starts itself (made once per run, never saved or shown)."""
    global _key
    if not _key:
        _key = secrets.token_urlsafe(18)
    return _key


def _launch(binary: str, cmd: list) -> None:
    global _proc, _log
    stop_process_only()
    config.ensure_dirs()
    _log = open(config.HOME / "llama-server.log", "w", encoding="utf-8", errors="replace")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    bindir = str(Path(binary).resolve().parent)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = bindir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = bindir + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
    try:
        _proc = subprocess.Popen(cmd, stdout=_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 cwd=bindir, env=env, creationflags=flags)
    except OSError as e:
        raise LlamaError(f"Could not start llama-server: {e}")
    atexit.register(stop)


def stop_process_only() -> None:
    """Stop a half-started server and close its log, without forgetting the API key."""
    global _proc, _log
    if _proc and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            _proc.kill()
    if _log:
        try:
            _log.close()
        except OSError:
            pass
    _proc, _log = None, None


def _wait_ready(url: str, timeout: int) -> str:
    """'ready' once /health answers 200, 'exited' if the process died, 'timeout' otherwise."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _proc is None or _proc.poll() is not None:
            return "exited"
        if healthy(url) == 200:
            return "ready"
        time.sleep(0.5)
    return "timeout"
