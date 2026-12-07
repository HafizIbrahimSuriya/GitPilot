"""Paths and settings.

Folders you fill sit NEXT TO GitPilot.py:
  llama-cpp/    put llama.cpp here (llama-server)
  model/        put models here (model/llama3.B/main.gguf)
  memory/       the AI saves its memory here (.md files)
  personality.md   describe the personality you want the AI to have
Config (the API key inside is encrypted), saved providers, chats and stats live in ~/.gitpilot (override with GITPILOT_HOME).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent.parent            # the folder that holds GitPilot.py
HOME = Path(os.environ.get("GITPILOT_HOME") or (Path.home() / ".gitpilot"))
# When GITPILOT_HOME is set everything moves there (handy for tests); otherwise the folders are beside GitPilot.py.
USER_DIR = Path(os.environ["GITPILOT_HOME"]) if os.environ.get("GITPILOT_HOME") else APP_DIR
MEMORY_DIR = USER_DIR / "memory"
LLAMA_DIR = USER_DIR / "llama-cpp"
MODEL_DIR = USER_DIR / "model"
PERSONALITY_FILE = USER_DIR / "personality.md"
CHATS_DIR = HOME / "chats"
STATS_DIR = HOME / "stats"
CONFIG_FILE = HOME / "config.json"
HISTORY_FILE = HOME / "history"

# provider: none | anthropic | openai (any OpenAI-compatible API) | ollama | llamacpp
DEFAULTS = {
    "provider": "none",
    "model": "",
    "base_url": "",
    "api_key": "",
    "max_tokens": 2048,
    "temperature": 0.2,
    "auto_confirm": False,       # skip the publish confirmation prompt
    "default_license": "mit",
    "default_visibility": "private",
    "commit_template": "",       # your own commit message, e.g. "%filename% to %format% File"  (empty = built-in style or AI)
    "commit_format": "",         # what %format% becomes, e.g. "Draft"
    "commit_read_content": True, # the AI may peek at the first lines of text files to write better commits (never secrets)
    "max_agent_steps": 12,
    "max_continues": 5,          # a reply cut off by the token limit is continued automatically this many times
    # llama.cpp (local GGUF). llamacpp_model set = GitPilot starts llama-server for you.
    "llamacpp_model": "",        # path to a .gguf file (found in model/ by `setup`)
    "llamacpp_bin": "",          # path to llama-server; empty = look in llama-cpp/ then PATH
    "llamacpp_ctx": 8192,
    "llamacpp_gpu_layers": 0,    # -ngl; raise it to use your GPU
    "llamacpp_port": 8080,
    "llamacpp_args": "",         # extra llama-server flags
}

LOCAL_PROVIDERS = {"ollama", "llamacpp"}

PERSONALITY_TEMPLATE = """<!--
  GitPilot personality. Write below, in plain words, how you want the AI to talk and behave.
  Anything inside these arrows is ignored. Save the file - it applies on the next message.
  Examples:
    You are Pilot: friendly, short answers, a little funny. Always reply in English.
    Be a strict senior engineer. No emojis. Explain risks before doing anything.
-->

"""

LLAMA_README = (
    "Optional - only needed for local GGUF models (the folder ships empty).\n"
    "Put llama.cpp here: download a release zip from https://github.com/ggml-org/llama.cpp/releases\n"
    "and unzip it into this folder (any sub-folder is fine). GitPilot finds llama-server by itself.\n"
    "Don't want to download it? Use Ollama or a cloud API key instead:  python GitPilot.py setup\n"
)
MODEL_README = (
    "Put your models here, one folder per model:\n\n"
    "  model/llama3.B/main.gguf\n  model/qwen2.5/main.gguf\n\n"
    "Any .gguf file in any sub-folder is found. Then run:  python GitPilot.py setup   and pick 4 (llama.cpp)\n"
)


def _write_once(path: Path, text: str) -> None:
    try:
        if not path.exists():
            path.write_text(text, "utf-8")
    except OSError:
        pass


def ensure_dirs() -> None:
    for d in (HOME, CHATS_DIR, STATS_DIR, MEMORY_DIR, LLAMA_DIR, MODEL_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    _write_once(LLAMA_DIR / "README.txt", LLAMA_README)
    _write_once(MODEL_DIR / "README.txt", MODEL_README)
    _write_once(PERSONALITY_FILE, PERSONALITY_TEMPLATE)


def personality_text() -> str:
    """personality.md without its <!-- comments -->; '' when the user has written nothing."""
    try:
        raw = PERSONALITY_FILE.read_text("utf-8", errors="replace")
    except OSError:
        return ""
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S).strip()[:4000]


def load() -> dict:
    """Read config.json. The API key is stored encrypted ("api_key_enc"); it is decrypted here, in memory only.
    An old config with a plain "api_key" still works and gets encrypted the next time it is saved."""
    from . import vault

    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text("utf-8")))
        except Exception:
            pass
    token = cfg.pop("api_key_enc", "")
    cfg.pop("api_key_hash", None)
    if token:
        try:
            cfg["api_key"] = vault.decrypt(token)
        except vault.VaultError:
            cfg["api_key"] = ""          # unreadable: the user is asked for the key again instead of crashing
    return cfg


def save(cfg: dict) -> None:
    """Write config.json with the API key encrypted, plus its SHA-256 hash (a fingerprint, not a way back to the key)."""
    from . import vault

    ensure_dirs()
    out = {k: v for k, v in cfg.items() if k != "api_key"}
    if cfg.get("api_key"):
        out["api_key_enc"] = vault.encrypt(cfg["api_key"])
        out["api_key_hash"] = vault.fingerprint(cfg["api_key"])
    CONFIG_FILE.write_text(json.dumps(out, indent=2), "utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except OSError:
        pass


# Environment variable that holds the key for each well-known OpenAI-compatible host. A key from the environment is only
# ever used for ITS OWN host - an OPENAI_API_KEY must never be sent to Groq, OpenRouter, a local server, ...
HOST_ENV_KEYS = {
    "api.openai.com": "OPENAI_API_KEY",
    "api.groq.com": "GROQ_API_KEY",
    "openrouter.ai": "OPENROUTER_API_KEY",
    "api.together.xyz": "TOGETHER_API_KEY",
    "api.mistral.ai": "MISTRAL_API_KEY",
    "api.deepseek.com": "DEEPSEEK_API_KEY",
    "api.x.ai": "XAI_API_KEY",
    "api.fireworks.ai": "FIREWORKS_API_KEY",
    "generativelanguage.googleapis.com": "GEMINI_API_KEY",
}


def env_key_name(cfg: dict) -> str:
    """Name of the environment variable GitPilot would read the key from ('' when there is none for this setup)."""
    prov = cfg.get("provider", "")
    if prov == "anthropic":
        return "ANTHROPIC_API_KEY"
    if prov == "openai":
        host = (urlparse(cfg.get("base_url") or "https://api.openai.com/v1").hostname or "").lower()
        for h, env in HOST_ENV_KEYS.items():
            if host == h or host.endswith("." + h):
                return env
    return ""


def clean_key(k: str) -> str:
    """Remove spaces, quotes and invisible/control characters (a Ctrl+V in the password prompt adds one) from a key."""
    return re.sub(r"[^\x21-\x7e]", "", str(k or "")).strip("\"'")


def clean_url(u: str) -> str:
    """Remove spaces and invisible/control characters from a pasted URL."""
    return re.sub(r"[^\x21-\x7e]", "", str(u or ""))


def api_key(cfg: dict) -> str:
    if cfg.get("api_key"):
        return clean_key(cfg["api_key"])
    env = env_key_name(cfg)
    return clean_key(os.environ.get(env, "")) if env else ""
